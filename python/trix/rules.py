"""House rules and names, shared by both engines."""

from dataclasses import dataclass

CONTRACTS = ("king", "queens", "diamonds", "ltoosh", "trix")

# What the game is waiting for: new cards, a contract, a yes or no to new cards or to a double,
# a card in a trick, a card or a pass in Trix, or nothing more.
PHASES = ("deal", "choose", "redeal", "double", "tricks", "layout", "over")


@dataclass(frozen=True)
class Rules:
    """House rules. `RULES.md` explains each switch."""

    doubling: bool = True
    contract_order: tuple[str, ...] | None = None
    free_heart_leads: bool = False
    forced_discard: bool = False
    own_double_pays_leader: bool = True
    swapped_points: bool = False
    redeal: bool = True
    stop_early: bool = True

    def __post_init__(self):
        if self.contract_order is not None:
            if sorted(self.contract_order) != sorted(CONTRACTS):
                raise ValueError(f"contract_order must name each of {CONTRACTS} once")
            object.__setattr__(self, "contract_order", tuple(self.contract_order))
