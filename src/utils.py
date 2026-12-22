"""Small shared helpers for the command-line scripts."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def console_progress(frac: float, msg: str) -> None:
    """Progress callback that redraws one console line (same signature as the UI's)."""
    sys.stdout.write(f"\r[{frac * 100:5.1f}%] {msg:<70}")
    if frac >= 1.0:
        sys.stdout.write("\n")
    sys.stdout.flush()


def markdown_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
