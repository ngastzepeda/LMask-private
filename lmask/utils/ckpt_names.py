"""Checkpoint names <variant>_<size>[_v<k>_s<seed>]_<mode>.ckpt, shared by evaluation/."""

import re
from pathlib import Path

CKPT_NAME_RE = re.compile(
    r"^(?P<variant>[a-z]+)_(?P<size>n\d+(?:_[sm]w)?)(?:_(?P<tag>v\d+_s\d+))?_(?P<mode>best_feas|best|last)\.ckpt$"
)


def parse_ckpt_name(fname: str) -> dict:
    """'lmask_n20_v2_s33609_best.ckpt' -> run, mode, variant, size, tag ('' for old names)."""
    m = CKPT_NAME_RE.match(fname)
    if m is None:
        raise ValueError(f"unexpected checkpoint name: {fname}")
    d = m.groupdict()
    d["tag"] = d["tag"] or ""
    d["run"] = fname[: -len(f"_{d['mode']}.ckpt")]
    return d


def results_suffix(ckpt_dir) -> str:
    """checkpoints -> '', checkpoints_v2 -> '_v2', other/dir -> '_dir'."""
    name = Path(ckpt_dir).resolve().name
    if name.startswith("checkpoints"):
        return name[len("checkpoints"):]
    return f"_{name}"
