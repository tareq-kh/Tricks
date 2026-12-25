"""The card game Trix, for people and programs.

`Match` is one match, `Tables` is thousands at once, and `trix.jax_engine` is the same game again
for a GPU. `Network` is a trained player, and `trix.train` trains it. `RULES.md` has the exact rules.
"""

from trix._engine import Network, Tables
from trix.match import DealResult, Match, Move, View, unpack
from trix.rules import CONTRACTS, PHASES, Rules

__all__ = [
    "CONTRACTS",
    "PHASES",
    "DealResult",
    "Match",
    "Move",
    "Network",
    "Rules",
    "Tables",
    "View",
    "unpack",
]
