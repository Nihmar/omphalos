"""The server profiles: built-in presets and the user's file (#304).

A profile is the form's values as JSON, so it can be reviewed in a diff, pasted
into a script, or written by hand. The presets are the recipes this repository
measured: ``coding-agent`` is the README's (#285/#298), ``long-context`` is the
safe-KV one, ``fast`` is greedy with the drafter, ``default`` is the server's
own defaults; ``moe-chat`` and ``moe-coding-agent`` are the second model's
(#527). A profile's empty file field means its model family's file.

The file is written atomically and never over a file this module cannot parse:
a corrupt ``profiles.json`` used to be replaced by whatever one save carried,
losing every profile in it (#347).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import schema

CONFIG_DIR = Path.home() / ".config" / "omphalos"
PROFILES_PATH = CONFIG_DIR / "profiles.json"

# The three models the engine runs (#527, #576), each with its files in the
# repo's models/ (the .omph omph-convert writes; the DFlash2 drafter and the
# vision encoder are Qwen3.8's - the two MoE models have neither) and the
# family a file name says.
#
# `OMPH_MODELS_DIR` moves the directory (#534): the AppImage's sources live in a
# read-only mount, so the picker (#532) and the family defaults have to be told
# where the user's models/ is. Read here, at import, because MODELS is built from
# it. The name follows the tool-level `OMPH_LLAMA_STRICT` of tools/llama_pin.py,
# and the engine never sees it: tools/tui/server.py strips every OMPH_* from the
# child.
REPO_MODELS = Path(os.environ.get("OMPH_MODELS_DIR") or Path(__file__).resolve().parents[2] / "models")
MODELS: dict[str, dict[str, Path | None]] = {
    "qwen3.8": {"model": REPO_MODELS / "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.omph",
                "dflash": REPO_MODELS / "Qwen3.8-27B-DFlash2-Q4_K_M.omph",
                "mmproj": REPO_MODELS / "mmproj-Qwen3.8-27B-BF16.gguf"},
    "ornith": {"model": REPO_MODELS / "Ornith-1.5-35B-A3B-Q4_K_M.omph", "dflash": None, "mmproj": None},
    "qwen4": {"model": REPO_MODELS / "Qwen4-35B-A3B-UD-Q4_K_M.omph", "dflash": None, "mmproj": None},
}
FILE_KEYS = ("model", "dflash", "mmproj")
# The form's launch options a model choice owns (#576): a family's measured
# defaults replace them, so a switch does not carry the previous model's mix
# (Ornith's K4/V4 everywhere, or the 27B's 128k context) into the next one.
LAUNCH_KEYS = ("ctx", "chunk", "cache_ram", "kv_ram", "kv_k4", "kv_k4_layers")

# What a family costs and what this repository measured best for it (#576), so
# a picked model proposes the settings it was measured with instead of the
# dense model's. KiB per token is the KV (plus, for qwen4, the indexer's pooled
# keys); `moe` marks the models that fill the card by design and pin the experts
# that do not fit in host RAM (#495, #512); `sharp` the family that may run the
# vendored Qwen Sharp template (#392, #497); `resident_gib` the weights that
# have to be in RAM or VRAM (qwen4 keeps its 10.7 GiB per-layer embedding table
# in the file and reads it by pread, #573).
FAMILIES: dict[str, dict] = {
    "qwen3.8": {"kib_per_token": 26.0, "moe": False, "sharp": True, "resident_gib": None,
                # the README's "everything on": DFlash2 drafts, n-gram drafts, the
                # measured K4 layer mix (bench/results/k4-per-layer-175.txt)
                "defaults": {"ctx": 131072, "chunk": 512, "kv_k4": False,
                             "kv_k4_layers": "2,4,5,6,7,9,11,15", "cache_ram": 2048, "kv_ram": 8192}},
    "ornith": {"kib_per_token": 8.5, "moe": True, "sharp": False, "resident_gib": None,
               # #516/#525: K4/V4 everywhere, a 1024-token chunk for a long prompt
               "defaults": {"ctx": 131072, "chunk": 1024, "kv_k4": True,
                            "kv_k4_layers": "2,4,5,6,7,9,11,15", "cache_ram": 2048, "kv_ram": 8192}},
    "qwen4": {"kib_per_token": 8.8, "moe": True, "sharp": False, "resident_gib": 22.1,
              # #576: a 200k prompt at a 202,752-token capacity (16,062 MiB of VRAM after
              # load, 16,126 peak), the 2048-token chunk the prefill was fastest with, and
              # host caches it can afford: the experts pin ~10 GiB of this machine's RAM.
              # The KV stays on the engine's default mix: K4 on 3 of its 10 attention
              # layers, the 27B's measured set, not a set measured for this model.
              "defaults": {"ctx": 202752, "chunk": 2048, "kv_k4": False,
                           "kv_k4_layers": "2,4,5,6,7,9,11,15", "cache_ram": 1024, "kv_ram": 4096}},
}


def family(model: object) -> str:
    """The family of a model file, by its name (the dense model by default)."""
    name = Path(str(model or "")).name.lower()
    if "ornith" in name:
        return "ornith"
    if "qwen4" in name:
        return "qwen4"
    return "qwen3.8"


def family_defaults(name: str) -> dict:
    """The launch options this repository measured best for a family (#576)."""
    return dict(FAMILIES.get(name, FAMILIES["qwen3.8"])["defaults"])


def moe(model: object) -> bool:
    """A model that fills the card by design (its experts spill to host RAM)."""
    return bool(FAMILIES[family(model)]["moe"])


def default_files(name: str) -> dict[str, str]:
    """A family's files that exist here ("" for a missing or absent one: the
    form leaves an optional file out rather than failing the preflight)."""
    return {k: str(p) if p is not None and p.is_file() else "" for k, p in MODELS[name].items()}


def with_files(values: dict) -> dict:
    """The profile's empty file fields filled with its model family's files
    (an empty field means "the default", #304; the model's family decides
    which, #527)."""
    out = dict(values)
    files = default_files(family(out.get("model")) if out.get("model") else "qwen3.8")
    for k in FILE_KEYS:
        if not out.get(k):
            out[k] = files[k]
    return out


def switch_model(values: dict, name: str, model: str | None = None) -> dict:
    """The same form on another model (a family's own file, or `model`): that
    family's drafter, encoder and launch options (#576: ctx, chunk, KV mix, the
    host-RAM budgets), the sampling choices kept, except what the target cannot
    run (Qwen Sharp is Qwen3.8's template, refused for the Qwen3.5 and Qwen4
    ones, #497)."""
    # whatever the previous model's family chose for these goes back to the
    # schema's default first, so a switch cannot inherit Ornith's K4/V4
    defaults = schema.defaults()
    launch = {k: defaults[k] for k in LAUNCH_KEYS}
    out = {**values, **launch, **default_files(name), **family_defaults(name)}
    if model:
        out["model"] = model
    if not FAMILIES[name]["sharp"] and out.get("chat_template") == "sharp":
        out["chat_template"] = "original"
    return out


def families_with_models() -> list[str]:
    """The families whose model file is in models/, in the order F6 walks
    them (#576: three models now, so the toggle became a cycle)."""
    return [name for name in MODELS if MODELS[name]["model"] is not None and MODELS[name]["model"].is_file()]


def next_family(current: object) -> str | None:
    """The family F6 switches to: the next one that has a model file, or None
    when there is no other."""
    have = families_with_models()
    if len(have) < 2:
        return None
    here = family(current)
    start = have.index(here) if here in have else -1
    return have[(start + 1) % len(have)]


def available_models(models_dir: Path | None = None) -> list[str]:
    """The .omph files in models/ a server can load (#532): the DFlash2 drafters,
    which are .omph files too, left out."""
    d = models_dir or REPO_MODELS
    if not d.is_dir():
        return []
    return sorted(str(p) for p in d.glob("*.omph") if "dflash" not in p.name.lower())


def resolve_model_arg(arg: str) -> str:
    """--model FILE, or a family name (qwen3.8, ornith, qwen4) for its file in
    models/."""
    if arg in MODELS:
        return str(MODELS[arg]["model"])
    return arg

def with_family(values: dict, name: str | None = None) -> dict:
    """The form's values with its model family's launch defaults *underneath*
    (#576): a preset that does not name a context, a chunk or a KV mix gets the
    ones the chosen model was measured with, and a value the preset or profile
    does name wins."""
    model = values.get("model")
    fam = name or (family(model) if model else "qwen3.8")
    return {**schema.defaults(), **family_defaults(fam), **values}


PRESETS: dict[str, dict] = {
    # A preset is the difference from the engine's defaults (#576): what it does
    # not name - the context, the chunk, the KV mix, the host caches - follows
    # the model it is started on, so "coding-agent" means the same recipe on the
    # 27B's 128k, on Ornith's 128k and on Qwen4's 200k.
    "default": {**schema.defaults(), "ctx": 8192},
    "coding-agent": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repeat_penalty": 1.1,
                     "repeat_last_n": 1024, "max_tokens": 16384},
    "long-context": {"kv_k4_layers": "none", "cache_ram": 4096, "temperature": 0.6, "top_p": 0.95,
                     "top_k": 20, "repeat_penalty": 1.1, "repeat_last_n": 1024, "max_tokens": 16384},
    "fast": {"ctx": 32768, "cache_ram": 0, "kv_ram": 0},
    "vision": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repeat_penalty": 1.1,
               "repeat_last_n": 1024, "max_tokens": 16384},
    # the MoE model (#527): its own file; K4/V4 (no measurable NLL cost, 10 %
    # faster at depth, #516), a 1024 chunk for long prompts (the 128k prefill
    # in 97 vs 127 s, #516); MTP drafts 1 token per step on it by itself (#496)
    "moe-chat": {"model": str(MODELS["ornith"]["model"]), "ctx": 32768, "kv_k4": True},
    "moe-coding-agent": {"model": str(MODELS["ornith"]["model"]), "ctx": 131072, "chunk": 1024,
                         "kv_k4": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                         "repeat_penalty": 1.1, "repeat_last_n": 1024, "max_tokens": 16384},
    # Qwen4-35B-A3B (#573, #576): its own file; the long-context recipe is the
    # one measured at 200k (bench/results/qwen4-context-576.txt), the chat one
    # inside the measured sweet spot (a 12k decode is 24 ms/token)
    "qwen4-chat": {"model": str(MODELS["qwen4"]["model"]), "ctx": 32768, "chunk": 2048,
                   "cache_ram": 1024, "kv_ram": 4096},
    "qwen4-long-context": {"model": str(MODELS["qwen4"]["model"]), "ctx": 202752, "chunk": 2048,
                           "cache_ram": 1024, "kv_ram": 4096, "temperature": 0.6, "top_p": 0.95,
                           "top_k": 20, "repeat_penalty": 1.1, "repeat_last_n": 1024,
                           "max_tokens": 16384},
}


def _read_user() -> dict | None:
    """The user's profiles, or None when the file exists but is not readable
    JSON (a save must not wipe it, #347)."""
    if not PROFILES_PATH.exists():
        return {}
    try:
        raw = json.loads(PROFILES_PATH.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None
    if not isinstance(raw, dict):
        return None
    return {k: v for k, v in raw.items() if isinstance(v, dict)}


def _write_user(profiles: dict) -> None:
    """Atomic: a crash mid-write leaves the previous file, not half a file."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROFILES_PATH.with_name(PROFILES_PATH.name + ".tmp")
    tmp.write_text(json.dumps(profiles, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, PROFILES_PATH)


def load() -> dict[str, dict]:
    """The presets plus whatever the user saved, user keys winning."""
    out = {k: dict(v) for k, v in PRESETS.items()}
    user = _read_user()
    for name, values in (user or {}).items():
        out[name] = {**schema.defaults(), **values}
    return out


def save(name: str, values: dict) -> Path | None:
    """Write one profile into the user's file, keeping the others. Returns the
    path, or None when the file exists and cannot be parsed."""
    existing = _read_user()
    if existing is None:
        return None
    existing[name] = {k: v for k, v in values.items() if k in schema.BY_KEY}
    _write_user(existing)
    return PROFILES_PATH


def delete(name: str) -> bool:
    existing = _read_user()
    if not existing or name not in existing:
        return False
    del existing[name]
    _write_user(existing)
    return True
