"""One match, for playing from Python."""

import enum
import json
import secrets
from dataclasses import asdict, dataclass
from typing import NamedTuple, Self

import numpy as np

from trix import _engine
from trix.rules import Rules


class _Named(enum.IntEnum):
    def __str__(self) -> str:
        return self.name

    __repr__ = __str__


# The 64 moves. `Move["7H"]` finds one by name and `Move(22)` by number. A card is written as the
# move that plays it.
Move = _Named("Move", _engine.move_names(), start=0, module=__name__)

Cards = tuple[Move, ...]


def _moves(bits: int) -> Cards:
    return tuple(move for move in Move if bits >> move & 1)


def unpack(sets: np.ndarray) -> np.ndarray:
    """Sets of cards or moves, as uint64, to booleans: one more axis, with 64 entries."""
    as_bytes = np.asarray(sets, "<u8")[..., None].view(np.uint8)
    return np.unpackbits(as_bytes, axis=-1, bitorder="little").astype(bool)


class DealResult(NamedTuple):
    """One line of the score sheet."""

    owner: int
    contract: str
    doubled: tuple[Cards, ...]
    points: tuple[int, ...]


@dataclass(frozen=True)
class View:
    """Everything one player may know, and nothing else.

    Lists of four have one entry per seat. While another player decides about doubling or new
    cards, the view says that the owner is about to play, because who is being asked is a secret.
    Only `Match.to_move` says whose turn it really is.
    """

    rules: Rules
    seat: int
    phase: str
    to_move: int
    asked: Move | None  # the card this player may double now
    deal: int  # how many deals are finished
    redeals: int  # how often this deal has been thrown in
    owner: int
    contract: str | None
    contracts_left: tuple[str, ...]
    scores: tuple[int, ...]  # from finished deals
    points: tuple[int, ...]  # from this deal
    hand: Cards
    hand_sizes: tuple[int, ...]
    plays: tuple[tuple[int, Move], ...]  # every card played in this deal, and by whom
    trick: tuple[tuple[int, Move], ...]
    captured: tuple[Cards, ...]
    doubled: tuple[Cards, ...]
    excluded: tuple[Cards, ...]  # what everyone knows a seat does not hold
    could_hold: tuple[Cards, ...]  # exact, from everything that happened


class Match:
    """One match. The same seed and rules always deal the same cards."""

    def __init__(self, seed: int | None = None, rules: Rules = Rules()):
        # 53 bits, so that JavaScript can read the seed of a saved match too.
        self.seed = secrets.randbits(53) if seed is None else seed
        self.rules = rules
        self._match = _engine.Match(self.seed, rules)

    @property
    def over(self) -> bool:
        return self.phase == "over"

    @property
    def phase(self) -> str:
        """What the game is waiting for: one of `trix.PHASES`."""
        return self._match.phase

    @property
    def to_move(self) -> int:
        """The seat to move, 0 to 3."""
        return self._match.to_move

    @property
    def deal(self) -> int:
        """How many deals are finished."""
        return self._match.deal

    @property
    def owner(self) -> int:
        """The owner of the kingdom."""
        return self._match.owner

    @property
    def contract(self) -> str | None:
        return self._match.contract

    @property
    def scores(self) -> tuple[int, ...]:
        """Points from finished deals."""
        return tuple(self._match.scores)

    @property
    def points(self) -> tuple[int, ...]:
        """Points from the current deal."""
        return tuple(self._match.points)

    @property
    def hands(self) -> tuple[Cards, ...]:
        """All four hands. Players should only see their `view`."""
        return tuple(map(_moves, self._match.hands))

    @property
    def moves(self) -> Cards:
        """Every move so far."""
        return tuple(map(Move, self._match.moves))

    @property
    def results(self) -> list[DealResult]:
        """The score sheet."""
        return [
            DealResult(owner, contract, tuple(map(_moves, doubled)), tuple(points))
            for owner, contract, doubled, points in self._match.results
        ]

    def legal(self) -> Cards:
        """The moves that the seat to move may choose from."""
        return _moves(self._match.legal)

    def play(self, move: int | str) -> None:
        """Plays a move, by number or by name, for the seat to move."""
        self._match.play(Move[move] if isinstance(move, str) else move)

    def bot_move(self, deals: int = 0, network: _engine.Network | None = None) -> Move:
        """The move that a computer player would make for the seat to move.

        This is the rule-based player, or the network if there is one. With `deals`, the player
        thinks ahead and plays out this many deals before it decides. All of them use only what
        that seat may know.
        """
        return Move(self._match.bot_move(deals, network))

    def expected_points(
        self, deals: int = 200, network: _engine.Network | None = None
    ) -> dict[Move, float]:
        """The points that a player who thinks ahead expects from each legal move.

        For a card or a double, these are that seat's points in the whole deal. For a contract or
        new cards, they say how much better than the average player it does. With a network, that
        includes the contracts that the owner has to play later.
        """
        points = self._match.expected_points(deals, network)
        return {Move(move): value for move, value in points}

    def view(self, seat: int) -> View:
        """What this seat may know now."""
        view = self._match.view(seat)
        for key in ("captured", "doubled", "excluded", "could_hold"):
            view[key] = tuple(map(_moves, view[key]))
        for key in ("plays", "trick"):
            view[key] = tuple((player, Move(card)) for player, card in view[key])
        for key in ("contracts_left", "scores", "points", "hand_sizes"):
            view[key] = tuple(view[key])
        if view["asked"] is not None:
            view["asked"] = Move(view["asked"])
        view["hand"] = _moves(view["hand"])
        return View(rules=self.rules, **view)

    def save(self) -> str:
        """The match as JSON text. The seed, the rules and the moves are enough to rebuild it."""
        moves = [str(move) for move in self.moves]
        rules = asdict(self.rules)
        return json.dumps(
            {"seed": self.seed, "rules": rules, "moves": moves, "scores": self.scores}
        )

    @classmethod
    def load(cls, text: str) -> Self:
        """Rebuilds a saved match by playing it again."""
        saved = json.loads(text)
        match = cls(saved["seed"], Rules(**saved["rules"]))
        for move in saved["moves"]:
            match.play(move)
        if match.scores != tuple(saved["scores"]):
            raise ValueError("the saved scores do not match a replay of the saved moves")
        return match
