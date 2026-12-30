"""Expose both RL version packages from their source directories."""
from pathlib import Path

_source = Path(__file__).parent
__path__ = [str(_source), str(_source / "RL-v1"), str(_source / "RL-v2")]
