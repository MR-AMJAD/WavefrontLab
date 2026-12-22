"""Command line: ``python -m wavefrontlab <engines|run|examples|verify|demo>``."""
from __future__ import annotations

from pathlib import Path

from opticalagent_core import runs
from opticalagent_core.cli import run_cli
from opticalagent_core.registry import Registry

from . import __version__
from .demo import demo
from .engines import ENGINES

REFERENCE_DIR = Path(__file__).resolve().parent / "reference"


def registry() -> Registry:
    reg = Registry("wavefrontlab", __version__)
    for spec in ENGINES:
        reg.register(spec)
    return reg


def regenerate_examples(out_dir: Path) -> list[Path]:
    return runs.regenerate_examples(registry(), REFERENCE_DIR, out_dir, "WavefrontLab examples",
                                    "python -m wavefrontlab examples")


def main(argv: list[str] | None = None) -> int:
    return run_cli(argv, "wavefrontlab", registry, regenerate_examples, demo=demo)
