"""MCP server: image generation over Forge, frictionless + deterministic + a good shared-GPU citizen.

Design contract:
  * Returns a viewable PREVIEW inline + a short-lived LINK to the full-res PNG (never base64 — it floods
    context), so the CALLING client saves it where it wants. The server owns no character DB, no anchors.
  * Reproducibility by default: the resolved seed + every param used come back in the result (which IS the
    sidecar the client writes next to the PNG). seed=-1 -> the real seed is echoed so a keeper gets locked.
  * NEVER silently rewrites the prompt. The exact positive/negative actually sent are returned.
  * NSFW is hard-blocked server-side, unconditionally (see presets.py) — not a matter of caller judgment.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import secrets
import time
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent, ToolAnnotations
from PIL import Image

from .config import (DEFAULT_SHOT,
                     ALLOWED_WH, MAX_PIXELS, SHOTS, Settings)
from .forge import ForgeClient, ForgeError, ForgeOOM
from .presets import apply_style, expand_negative, positive_is_blocked
from .recipes import default_recipe, is_dit, is_ungated

INSTRUCTIONS = """\
Local image generation (Forge / Forge Neo / A1111) on a GPU box that may ALSO be running an LLM — so image
gen shares the GPU and is kept on a VRAM-safe envelope (fixed ~1 MP aspect buckets, no hires-fix). Tools:
generate_image (txt2img), edit_image (img2img), list_models. A bare "generate X" just works on the default
model; list_models shows the other models, each with its prompt_style (write the prompt that way) and the
recipe (steps/cfg/sampler) used when you don't pass them. Everything is overridable.

Each ok result has a small inline PREVIEW image, for you to judge the result (whether the user also sees it
depends on the client), and a text block with the exact params used. With include_full=True (default) it also
has `full_res_url`: a short-lived link to the full-res PNG, meant for SAVING the file. It expires after a few
minutes, so it is not suitable for embedding in a reply. A client with a shell can save it with the result's
`download` command; `params` is the recipe to keep beside the file. The full-res is a link, not base64, so it
never floods context. include_full=False returns preview + params only. The resolved `seed` is always returned:
reuse it to reproduce an image ("same seed, change only age/colour = same soul, different vessel").

edit_image (img2img) is a HOLISTIC transform — it re-derives the whole frame, so use it for variants that
should re-settle (wardrobe, pose, lighting, hair) at denoise ~0.3-0.45 (keep subject) to ~0.5-0.65 (restyle).
It is NOT a single-feature scalpel (fixing just the eyes also moves skin/age) — do surgical fixes in a PSD.
The init image goes BY REFERENCE, not as base64 in context: a client with a shell uploads the file out-of-band
(`curl -H "Authorization: Bearer $FORGE_MCP_TOKEN" --data-binary @keeper.png <server>/upload` -> {"ref": ...})
and passes edit_image(init_image_ref=<ref>). A recent result's `full_res_url` also works as a ref, so you can
iterate on a render with no round-trip. Refs expire with the full-res TTL; re-upload if one lapses.

Prompts are sent VERBATIM (attention weights like `(grey eyes:1.3)` pass through). The server never rewrites
them. NSFW is blocked server-side regardless of prompt or profile.

Every result's text block has a `status`: "ok" (image returned), "refused" (a POLICY decision — SFW block
or an out-of-envelope resolution; `reason`/`matched`/`advice` say how to adjust — rephrase, don't retry
unchanged), or "error" (a genuine FAULT — `kind` like "gpu_oom"/"forge" + `detail`; infra, not policy, so a
prompt change won't help). These are three distinct outcomes — branch on `status`, never on the prose.
"""

# All four hints explicit on every tool (some directories reject tools that leave any unset).
# Generators: write a NEW file only (never overwrite/delete -> not destructive); not idempotent (seed=-1 is a
# fresh image each call, and even a locked seed mints a new link). Closed world: talks only to its own Forge.
# The human-readable `title` goes in both places the spec has carried it (Tool.title, and annotations.title for
# older clients) — Anthropic's directory requires a title on every tool.
def _gen_hints(title: str) -> ToolAnnotations:
    return ToolAnnotations(title=title, readOnlyHint=False, destructiveHint=False, idempotentHint=False,
                           openWorldHint=False)


def _read_hints(title: str) -> ToolAnnotations:
    return ToolAnnotations(title=title, readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                           openWorldHint=False)


def _resolve_wh(shot: str | None, width: int | None, height: int | None) -> tuple[int, int]:
    if width and height:
        wh = (int(width), int(height))
        if wh not in ALLOWED_WH or wh[0] * wh[1] > MAX_PIXELS:
            raise ValueError(
                f"resolution {wh[0]}x{wh[1]} is outside the VRAM-safe buckets "
                f"{sorted(ALLOWED_WH)} — pick one, or use shot=portrait|establishing|square."
            )
        return wh
    return SHOTS.get(shot or DEFAULT_SHOT, SHOTS[DEFAULT_SHOT])


def _preview_jpeg(png_b64: str, max_px: int, quality: int) -> str:
    img = Image.open(io.BytesIO(base64.b64decode(png_b64))).convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:n].rstrip("-")) or "image"


def _text(payload: dict[str, Any]) -> list[Any]:
    return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))]


def _refused(reason: str, **extra: Any) -> list[Any]:
    """A POLICY refusal — a normal, successful response (not an error). The caller should adjust the
    request (rephrase / pick a valid shot), not retry unchanged or treat it as a fault."""
    return _text({"status": "refused", "reason": reason, **extra})


def _error(kind: str, detail: str) -> list[Any]:
    """A genuine FAULT (Forge down, OOM, bad response) — infra, not policy. The caller may retry later
    or surface it; it is NOT something a prompt change fixes."""
    return _text({"status": "error", "kind": kind, "detail": detail})


IMG_NAME_RE = re.compile(r"[A-Za-z0-9_-]+\.png")  # capability-token filenames only (no path traversal)
UPLOAD_MAX_PIXELS = 4096 * 4096  # an init image is resized to the bucket anyway; this just stops decompression bombs


def _purge_expired(settings: Settings) -> None:
    """Delete served full-res files older than the TTL (lazy GC on each save)."""
    now = time.time()
    try:
        for fn in os.listdir(settings.out_dir):
            p = os.path.join(settings.out_dir, fn)
            if fn.endswith(".png") and now - os.path.getmtime(p) > settings.img_ttl:
                try:
                    os.remove(p)
                except OSError:
                    pass
    except OSError:
        pass


def _save_fullres(settings: Settings, png_b64: str) -> str:
    """Write the full-res PNG under an unguessable capability name; return that filename (served at /img/<name>)."""
    os.makedirs(settings.out_dir, exist_ok=True)
    _purge_expired(settings)
    name = f"{secrets.token_urlsafe(12)}.png"
    with open(os.path.join(settings.out_dir, name), "wb") as f:
        f.write(base64.b64decode(png_b64))
    return name


def _store_upload(settings: Settings, data: bytes) -> str:
    """Validate an uploaded init image and store it under a capability name (same dir + TTL as full-res).
    Re-encoded as PNG through Pillow, so only a real decodable image ever lands on disk. ValueError if not."""
    if len(data) > settings.upload_max_bytes:
        raise ValueError(f"upload too large ({len(data)} bytes; max {settings.upload_max_bytes})")
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > UPLOAD_MAX_PIXELS:
            raise ValueError(f"image too large ({img.width}x{img.height}; max {UPLOAD_MAX_PIXELS} pixels)")
        img.load()
    except ValueError:
        raise
    except Exception as e:  # Pillow raises a zoo of types for garbage / truncated input
        raise ValueError(f"not a decodable image: {e}") from e
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return _save_fullres(settings, base64.b64encode(buf.getvalue()).decode())


def _resolve_init_ref(settings: Settings, ref: str) -> str:
    """Turn an init_image_ref (an /upload ref, or a recent full_res_url / its name) into base64 for Forge.
    ValueError when it is malformed, missing, or expired — a caller-fixable input, not a fault."""
    name = ref.strip().rsplit("/", 1)[-1]  # accept the bare name or the whole http://host/img/<name> URL
    if not IMG_NAME_RE.fullmatch(name):  # capability tokens only — blocks path traversal
        raise ValueError(f"malformed init_image_ref {ref!r}")
    path = os.path.join(settings.out_dir, name)
    if not os.path.isfile(path) or time.time() - os.path.getmtime(path) > settings.img_ttl:
        raise ValueError(f"init_image_ref {name!r} not found or expired (refs live ~{settings.img_ttl // 60} min)")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_server(settings: Settings) -> MCPServer:
    mcp = MCPServer(name="forge", instructions=INSTRUCTIONS)
    forge = ForgeClient(settings)

    def _recipe(model: str, steps: int | None, cfg: float | None, sampler: str | None, scheduler: str | None,
                modules: list[str] | None) -> dict[str, Any]:
        """Caller values win; anything left out falls back to the model's recipe (recipes.py). All echoed back."""
        r = default_recipe(model)
        return {"steps": r.steps if steps is None else steps, "cfg": r.cfg if cfg is None else cfg,
                "sampler": sampler or r.sampler, "scheduler": scheduler or r.scheduler,
                "modules": list(r.modules) if modules is None else list(modules), "prompt_style": r.prompt_style}

    def _gate(model: str, cfg: float) -> list[Any] | None:
        """Refuse "ungated" requests (the NSFW negative floor can't apply) unless the OPERATOR enabled them."""
        if not is_ungated(model, cfg) or settings.allows_ungated(model):
            return None
        why = ("is a modern DiT (runs at CFG ~1, where the negative prompt is ignored)" if is_dit(model)
               else f"at cfg={cfg} ignores the negative prompt (CFG ≤1)")
        return _refused(f"model {model!r} {why}, so the server's NSFW negative floor can't be enforced; this "
                        "deployment hasn't enabled such models", kind="policy",
                        advice=("pick a model from list_models `available`" if is_dit(model)
                                else "use cfg > 1, or omit cfg to get the model's recipe default"))

    async def _run(endpoint: str, payload: dict[str, Any], model: str, resolved: dict[str, Any],
                   include_full: bool, subject: str) -> list[Any]:
        mod_paths = await forge.resolve_modules(resolved["modules"])
        resp = await forge.generate(endpoint, payload, model, mod_paths)
        images = resp.get("images") or []
        if not images:
            raise ForgeError("Forge returned no image.")
        png_b64 = images[0]
        info = {}
        try:
            info = json.loads(resp.get("info") or "{}")
        except (ValueError, TypeError):
            pass
        seed = info.get("seed", resolved.get("seed"))
        params = {**resolved, "model": model, "seed": seed}  # the sidecar content
        fname = f"{_slug(subject)}-{seed}.png"
        out: dict[str, Any] = {
            "status": "ok",
            "source": "forge",
            "params": params,
            "suggested_filename": fname,
        }
        if include_full:
            # Full-res is served as a short-lived LINK, never base64 — base64 floods/truncates the context.
            name = _save_fullres(settings, png_b64)
            if settings.public_url:
                url = f"{settings.public_url}/img/{name}"
                out["full_res_url"] = url
                out["full_res_ttl_seconds"] = settings.img_ttl
                out["download"] = f"curl -o {fname} {url}"
                # Describe, don't command, and assume nothing about the host: an imperative "download this /
                # put that in your reply" reads as injection-shaped to a careful model, and a link it embeds
                # in chat breaks when the TTL lapses.
                out["note"] = (f"full_res_url is a short-lived (~{settings.img_ttl // 60} min) link for saving the "
                               "full-res PNG; it expires, so it is not suitable for embedding in a reply. "
                               "`download` saves it from a shell; `params` reproduces it (same seed) if the link "
                               "lapses.")
            else:
                out["full_res_file"] = name  # saved on the server; no public URL configured
                out["note"] = ("full-res saved on the server but FORGE_PUBLIC_URL is not set, so no download "
                               "link can be given. Set it (e.g. http://<host>:<port>) to enable keeper-save.")
        else:
            out["note"] = ("preview only (include_full=False). The same seed with include_full=True returns the "
                           "full-res link.")
        preview = _preview_jpeg(png_b64, settings.preview_max_px, settings.preview_quality)
        return [
            ImageContent(type="image", data=preview, mimeType="image/jpeg"),
            TextContent(type="text", text=json.dumps(out, ensure_ascii=False)),
        ]

    @mcp.tool(title="Generate image", annotations=_gen_hints("Generate image"), structured_output=False)
    async def generate_image(
        prompt: str,
        shot: str = DEFAULT_SHOT,
        model: str | None = None,
        seed: int = -1,
        steps: int | None = None,
        cfg: float | None = None,
        sampler: str | None = None,
        scheduler: str | None = None,
        modules: list[str] | None = None,
        negative: str | None = None,
        negative_profile: str = "sfw-strict",
        style: str | None = None,
        width: int | None = None,
        height: int | None = None,
        include_full: bool = True,
    ) -> list[Any]:
        """Generate an image (txt2img) on the local SDXL box. Returns an inline preview + (in the text block)
        the exact params and, with include_full=True, a short-lived `full_res_url` for saving the full-res PNG
        (a link, not base64 — base64 floods context; it expires, so not for embedding in a reply).

        Args:
            prompt: the positive prompt, sent VERBATIM (attention weights like `(grey eyes:1.3)` work).
            shot: aspect/framing shortcut — `portrait` (832x1216, default, face-focus), `full-figure`,
                `establishing` (1216x832 scene), `square` (1024). Raw width/height override this.
            model: checkpoint (default DreamShaperXL_Turbo_SFW; list_models shows what's available). Switched
                only if different from loaded. Match the prompt to its `prompt_style` (list_models).
            seed: -1 = random (the resolved seed is returned so you can lock it); set it to reproduce.
            steps / cfg / sampler / scheduler: omit to use the model's recipe (list_models shows it) — e.g.
                Turbo 8 steps / CFG 2, Illustrious ~26 / 6. Set them only to override.
            modules: modern-DiT text encoder + VAE (Forge Neo); omit for the model's usual pairing.
            negative: extra negative text (combined with the profile; the NSFW block is always appended).
            negative_profile: named profile(s), e.g. "sfw-strict" (default), "mature", "candid+sfw-strict".
            style: optional positive preset, e.g. "photoreal".
            width/height: raw size, must be a VRAM-safe bucket (832x1216, 1216x832, 1024x1024).
            include_full: default True = also return `full_res_url` (a short-lived download link to the full-res
                PNG + a ready `download` curl command); False = preview + params only, lighter for rapid
                iteration (re-run the echoed seed with include_full=True to get the link for a keeper).
        """
        blocked = positive_is_blocked(prompt)
        if blocked:
            return _refused(f"prompt matched the SFW policy term {blocked!r}", matched=blocked,
                            advice="rephrase without that term — this tool is SFW-only (use the Forge UI directly for NSFW)")
        try:
            w, h = _resolve_wh(shot, width, height)
        except ValueError as e:
            return _refused(str(e), kind="resolution")
        positive = apply_style(prompt, style)
        neg = expand_negative(negative_profile, negative)
        model = model or settings.default_model
        rc = _recipe(model, steps, cfg, sampler, scheduler, modules)
        if refusal := _gate(model, rc["cfg"]):
            return refusal
        payload = {
            "prompt": positive, "negative_prompt": neg, "seed": seed, "steps": rc["steps"], "cfg_scale": rc["cfg"],
            "sampler_name": rc["sampler"], "scheduler": rc["scheduler"], "width": w, "height": h,
            "override_settings_restore_afterwards": True,
        }
        resolved = {"prompt": positive, "negative_prompt": neg, "seed": seed, **rc,
                    "width": w, "height": h, "shot": shot}
        try:
            return await _run("/sdapi/v1/txt2img", payload, model, resolved, include_full, subject=prompt)
        except ForgeOOM as e:
            return _error("gpu_oom", str(e))
        except ForgeError as e:
            return _error("forge", str(e))

    @mcp.tool(title="Edit image", annotations=_gen_hints("Edit image"), structured_output=False)
    async def edit_image(
        prompt: str,
        init_image_ref: str | None = None,
        init_image: str | None = None,
        denoising_strength: float = 0.45,
        shot: str = DEFAULT_SHOT,
        model: str | None = None,
        seed: int = -1,
        steps: int | None = None,
        cfg: float | None = None,
        sampler: str | None = None,
        scheduler: str | None = None,
        modules: list[str] | None = None,
        negative: str | None = None,
        negative_profile: str = "sfw-strict",
        style: str | None = None,
        width: int | None = None,
        height: int | None = None,
        include_full: bool = True,
    ) -> list[Any]:
        """Edit/vary an image (img2img). ⚠ HOLISTIC — re-derives the WHOLE frame from the init, so use it for
        variants that should re-settle (wardrobe, pose, lighting, hair-mass), NOT single-feature fixes (those
        belong in a PSD — pushing just the eyes also moves skin/age/expression). For character consistency,
        pass the character's canonical keeper as `init_image` and its seed/prompt, then change only the delta.

        Args:
            init_image_ref: the source image BY REFERENCE (preferred — keeps base64 out of your context). Either
                (a) the `ref` from uploading the keeper out-of-band, from the shell:
                    curl -H "Authorization: Bearer $FORGE_MCP_TOKEN" --data-binary @keeper.png <server>/upload
                or (b) a recent result's `full_res_url` (or its name) — iterate on a render with no round-trip.
                Refs expire with the full-res TTL (~10 min); re-upload if one lapses. Also load the keeper's
                sidecar params so this render builds on its recipe.
            init_image: the source image as raw base64 — only for small images; a full keeper floods context.
            denoising_strength: 0.3-0.45 = keep the subject, fix details; 0.5-0.65 = restyle. Default 0.45.
            (all other args: see generate_image.)
        """
        blocked = positive_is_blocked(prompt)
        if blocked:
            return _refused(f"prompt matched the SFW policy term {blocked!r}", matched=blocked,
                            advice="rephrase without that term — this tool is SFW-only (use the Forge UI directly for NSFW)")
        if bool(init_image_ref) == bool(init_image):
            return _refused("pass exactly one of init_image_ref (preferred) or init_image", kind="input")
        if init_image_ref:
            try:
                init_image = _resolve_init_ref(settings, init_image_ref)
            except ValueError as e:
                return _refused(str(e), kind="input",
                                advice="re-upload the keeper via POST /upload and pass the new ref")
        try:
            w, h = _resolve_wh(shot, width, height)
        except ValueError as e:
            return _refused(str(e), kind="resolution")
        positive = apply_style(prompt, style)
        neg = expand_negative(negative_profile, negative)
        model = model or settings.default_model
        rc = _recipe(model, steps, cfg, sampler, scheduler, modules)
        if refusal := _gate(model, rc["cfg"]):
            return refusal
        payload = {
            "prompt": positive, "negative_prompt": neg, "init_images": [init_image],
            "denoising_strength": denoising_strength, "seed": seed, "steps": rc["steps"], "cfg_scale": rc["cfg"],
            "sampler_name": rc["sampler"], "scheduler": rc["scheduler"], "width": w, "height": h,
            "override_settings_restore_afterwards": True,
        }
        resolved = {"prompt": positive, "negative_prompt": neg, "seed": seed, **rc,
                    "width": w, "height": h, "shot": shot, "denoising_strength": denoising_strength}
        try:
            return await _run("/sdapi/v1/img2img", payload, model, resolved, include_full, subject=prompt)
        except ForgeOOM as e:
            return _error("gpu_oom", str(e))
        except ForgeError as e:
            return _error("forge", str(e))

    @mcp.tool(title="List models", annotations=_read_hints("List models"), structured_output=False)
    async def list_models(refresh: bool = False) -> list[Any]:
        """List the image models you can use, how to prompt each, and the LoRAs on the box.

        Each model in `models` carries its `prompt_style` — write the prompt that way: "natural" = descriptive
        sentences, "booru" = comma-separated danbooru tags, "phrase" = short phrases + (weight:1.3) — and the
        recipe (steps/cfg/sampler/scheduler) used when you don't pass them. `unavailable` lists models this
        deployment has turned off. LoRAs go in the prompt as `<lora:NAME:weight>` with a name from `loras`.

        Args:
            refresh: rescan Forge's model + LoRA folders first — use after dropping new files on the box.
                Without it, Forge only sees files that were there at its last start/refresh.
        """
        try:
            if refresh:
                await forge.refresh()
            names = await forge.list_models()
            loras = await forge.list_loras()
            current = await forge.current_model()
        except ForgeError as e:
            return _error("forge", str(e))
        available, models, unavailable = [], {}, []
        for name in names:
            r = default_recipe(name)
            if _gate(name, r.cfg) is not None:
                unavailable.append(name)
                continue
            available.append(name)
            models[name] = {"prompt_style": r.prompt_style, "steps": r.steps, "cfg": r.cfg,
                            "sampler": r.sampler, "scheduler": r.scheduler, "note": r.note}
        out = {"status": "ok", "refreshed": refresh, "loaded": current, "default": settings.default_model,
               "available": available, "models": models, "loras": loras}
        if unavailable:
            out["unavailable"] = unavailable
            out["unavailable_reason"] = ("modern DiTs / CFG-1 models ignore the negative prompt, so the NSFW floor "
                                         "can't be enforced on them; this deployment hasn't enabled them")
        return _text(out)

    return mcp


# --- streamable-http bearer gate -------------------------

import hmac  # noqa: E402


class BearerAuth:
    """ASGI gate for streamable-http:
      * /healthz        — always open (Docker healthcheck).
      * /img/<name>     — open, serves a saved full-res PNG by its capability token (short-lived; no bearer so
                          the saving machine can `curl` it without the server secret). Path-traversal-safe.
      * POST /upload    — BEARER-gated (it writes): stores an init image for edit_image, returns {"ref": ...}.
                          The mirror of /img — the keeper travels out-of-band, never as base64 in context.
      * everything else — the MCP app, requiring `Authorization: Bearer <token>` when a token is set.
    """

    def __init__(self, app, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        self.expected = f"Bearer {settings.http_token}".encode() if settings.http_token else None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            if path == "/healthz":
                await _respond(send, 200, b"ok")
                return
            if path.startswith("/img/"):
                await self._serve_image(path[len("/img/"):], send)
                return
            if self.expected is not None:
                got = dict(scope["headers"]).get(b"authorization", b"")
                if not hmac.compare_digest(got, self.expected):
                    await _respond(send, 401, b"unauthorized")
                    return
            if path == "/upload":
                await self._receive_upload(scope, receive, send)
                return
        await self.app(scope, receive, send)

    async def _receive_upload(self, scope, receive, send) -> None:
        if scope["method"] != "POST":
            await _respond(send, 405, b"POST the image bytes (curl --data-binary @file.png)")
            return
        cap = self.settings.upload_max_bytes
        body = bytearray()
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if len(body) > cap:  # stop reading early rather than buffer an unbounded body
                await _json(send, 413, {"status": "refused", "kind": "input",
                                        "reason": f"upload too large (max {cap} bytes)"})
                return
            if not msg.get("more_body"):
                break
        try:
            name = _store_upload(self.settings, bytes(body))
        except ValueError as e:
            await _json(send, 400, {"status": "refused", "kind": "input", "reason": str(e)})
            return
        await _json(send, 200, {"status": "ok", "ref": name, "ttl_seconds": self.settings.img_ttl,
                                "use": f'edit_image(init_image_ref="{name}", ...)'})

    async def _serve_image(self, name: str, send) -> None:
        if not IMG_NAME_RE.fullmatch(name):  # capability tokens only — blocks path traversal
            await _respond(send, 404, b"not found")
            return
        path = os.path.join(self.settings.out_dir, name)
        if not os.path.isfile(path) or time.time() - os.path.getmtime(path) > self.settings.img_ttl:
            await _respond(send, 404, b"not found or expired")
            return
        with open(path, "rb") as f:
            data = f.read()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"image/png"), (b"content-length", str(len(data)).encode())]})
        await send({"type": "http.response.body", "body": data})


async def _json(send, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


async def _respond(send, status: int, body: bytes) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"text/plain"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
