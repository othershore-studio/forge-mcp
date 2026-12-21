"""Per-model sampling recipes — the fallback when a caller gives no steps/cfg/sampler/scheduler/modules.

A guide keyed off the checkpoint name (wrong recipe = bad output or wasted GPU time: a Turbo model cranked to 30
steps buys nothing, a DiT at CFG 7 burns). Whatever is resolved is echoed back in `params`, so a guessed recipe
is still reproducible. Caller-supplied values always win. Same table as llaminGO's `internal/imagegen/recipe.go`.

Modern DiTs (Z-Image, Flux, Qwen-Image, Anima) are three-part: diffusion checkpoint + text encoder + VAE. The
encoder and VAE go to Forge Neo as `forge_additional_modules`; the defaults below name the usual pairing and are
matched against what the box actually has.

⚠ SAFETY: the NSFW negative floor only works when CFG > 1 — at CFG ≤1 the negative prompt is ignored. DiTs run at
CFG 1, so on them the floor is inert. `is_ungated` marks those models; the server refuses them unless the operator
enables them (FORGE_ALLOW_DIT). See CLAUDE.md § Safety.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DIT_MARKERS = ("z_image", "z-image", "zimage", "flux", "klein", "qwen", "anima")


@dataclass(frozen=True)
class Recipe:
    steps: int
    cfg: float
    sampler: str        # Forge's exact name, e.g. "Euler", "DPM++ 2M"
    scheduler: str      # e.g. "simple", "karras"
    prompt_style: str   # "natural" (LLM encoder) | "booru" (danbooru tags) | "phrase" (CLIP phrases + weights)
    note: str
    modules: tuple[str, ...] = field(default=())  # DiT text-encoder + VAE (stems), [] for single-file SDXL/SD1.5


def _has(n: str, *subs: str) -> bool:
    return any(s in n for s in subs)


def _variant(n: str, r: Recipe) -> Recipe:
    """Few-step Turbo/Lightning checkpoints drop steps/CFG (not applied to DiTs, already few-step)."""
    if _has(n, "turbo", "lightning", "lightening", "flash", "hyper", "lcm"):
        return Recipe(8, 2.0, "DPM++ SDE", "karras", r.prompt_style, "few-step variant — " + r.note)
    return r


def default_recipe(model: str) -> Recipe:
    n = model.lower()
    if _has(n, "z_image", "z-image", "zimage"):
        return Recipe(8, 1.0, "Euler", "simple", "natural", "CFG 1 → negative prompt ignored",
                      ("qwen3_4b_fp8_scaled", "z_image_ae"))
    if _has(n, "flux", "klein"):
        return Recipe(8, 1.0, "Euler", "simple", "natural", "distilled; bare prompt skews anime — specify for photoreal",
                      ("qwen3_4b_fp8_scaled", "flux2-vae"))
    if _has(n, "qwen"):
        return Recipe(10, 1.0, "Euler", "simple", "natural", "prompt-hungry — be very specific; CFG 1 → negative ignored",
                      ("qwen3vl_8b_bf16", "qwen_image_2.1_vae_bf16"))
    if _has(n, "anima") and _has(n, "aesthetic"):
        return Recipe(40, 4.5, "ER SDE", "beta", "natural", "anime quality variant (slow refine)",
                      ("qwen_3_06b_base", "qwen_image_vae"))
    if _has(n, "anima"):
        return Recipe(10, 1.0, "Euler", "simple", "natural", "anime-only; CFG 1 → negative ignored",
                      ("qwen_3_06b_base", "qwen_image_vae"))
    if _has(n, "noob", "illustrious", "nova", "perfectdeliberate"):
        return _variant(n, Recipe(26, 6.0, "Euler a", "normal", "booru", "danbooru tags"))
    if _has(n, "juggernaut", "realvis"):
        return _variant(n, Recipe(28, 5.0, "DPM++ 2M", "karras", "phrase", "SDXL photoreal"))
    if _has(n, "dreamshaper") and _has(n, "xl"):
        return _variant(n, Recipe(28, 6.0, "DPM++ 2M", "karras", "phrase", "DreamShaper XL — versatile, semi-real"))
    if _has(n, "dreamshaper") and not _has(n, "xl"):
        return _variant(n, Recipe(25, 7.0, "DPM++ 2M", "karras", "phrase", "SD1.5 — trained at 512², soft at 1 MP"))
    return _variant(n, Recipe(28, 6.0, "DPM++ 2M", "karras", "phrase", "generic SDXL default — verify"))


def is_dit(model: str) -> bool:
    return _has(model.lower(), *DIT_MARKERS)


def is_ungated(model: str, cfg: float) -> bool:
    """True when the NSFW negative floor cannot be enforced: a modern DiT, or any model at CFG ≤1."""
    return is_dit(model) or cfg <= 1.0
