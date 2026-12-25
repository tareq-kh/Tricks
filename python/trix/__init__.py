"""The card game Trix, for people and programs.

`Match` is one match, `Tables` is thousands at once, and `trix.jax_engine` is the same game again
for a GPU. `RULES.md` has the exact rules.
"""

from trix._engine import Tables
from trix.match import DealResult, Match, Move, View, unpack
from trix.rules import CONTRACTS, PHASES, Rules

__all__ = [
    "CONTRACTS",
    "PHASES",
    "DealResult",
    "Match",
    "Move",
    "Rules",
    "Tables",
    "View",
    "unpack",
]
