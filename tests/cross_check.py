"""Plays the same deals and the same random moves on both engines and compares them all the way.

`python tests/cross_check.py 1000000` checks a million deals, on every core.
"""

import functools
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import jax
import jax.numpy as jnp
import numpy as np

import trix
from trix import jax_engine as twin

SEATS = np.arange(4)


class Mismatch(AssertionError):
    """The two engines disagree."""


class Twin:
    """The JAX engine under some rules, compiled for many matches at once."""

    def __init__(self, rules: trix.Rules):
        self.game = twin.Trix(rules)
        self.step = jax.jit(jax.vmap(self.game.apply_action))
        self.legal = jax.jit(jax.vmap(self.game.legal_actions_mask))
        self.could_hold = jax.jit(jax.vmap(self.game.could_hold, (0, None)))
        self.returns = jax.jit(jax.vmap(self.game.returns))
        self.deal = jax.jit(jax.vmap(self._deal_if_needed))

    def _deal_if_needed(self, state, hands):
        holder = hands.argmax(axis=0).astype(jnp.int8)
        waiting = state.phase == twin.DEAL
        return twin._select(waiting, self.game.deal(state, holder), state)

    def new(self, matches: int):
        def repeat(x):
            return jnp.broadcast_to(x, (matches, *x.shape))

        return jax.tree.map(repeat, self.game.new_initial_state())


@functools.cache
def compiled(rules: trix.Rules) -> Twin:
    return Twin(rules)


def cards(sets: np.ndarray) -> np.ndarray:
    """Sets of cards from the Rust engine, as booleans."""
    return trix.unpack(sets)[..., :52]


def compare(tables: trix.Tables, jax_twin: Twin, state, seat: int, seed: int) -> None:
    """Raises `Mismatch` unless both engines are in the same situation at every table."""
    over = tables.over
    legal = np.asarray(jax_twin.legal(state))
    doubled = np.zeros((len(tables), 52), bool)
    doubled[:, twin.CAN_DOUBLE] = state.doubled
    asked = twin.CAN_DOUBLE[legal[:, twin.FIRST_DOUBLE : twin.NEW_CARDS].argmax(axis=1)]

    # The current trick is the end of the order of play.
    in_tricks = np.asarray(state.phase) == twin.TRICKS
    place = np.asarray(state.n_played) % 4 * in_tricks
    spots = (np.asarray(state.n_played) - place)[:, None] + SEATS
    trick = np.take_along_axis(np.asarray(state.play), spots % 52, axis=1)
    players = np.take_along_axis(np.asarray(state.play_seat), spots % 52, axis=1)
    leader = np.where(place > 0, players[:, 0], state.current_player)

    for name, rust, jax_ in [
        ("legal", trix.unpack(tables.legal), legal),
        ("asked", tables.asked, np.where(state.phase == twin.DOUBLE, asked, -1)),
        ("trick", tables.trick * in_tricks[:, None], trick_so_far(trick, place, in_tricks)),
        ("leader", tables.leader * in_tricks, leader * in_tricks),
        ("phase", tables.phase, state.phase),
        ("over", over, state.is_terminal),
        ("to_move", tables.to_move * ~over, state.current_player * ~over),
        ("deal", tables.deal, state.deal),
        ("redeals", tables.redeals, state.redeals),
        ("owner", tables.owner, state.owner),
        ("contract", tables.contract, state.contract),
        ("used", tables.used, state.used @ (1 << np.arange(5))),
        ("scores", tables.scores, state.scores),
        ("points", tables.points, state.points),
        ("hands", cards(tables.hands), by_seat(state.holder)),
        ("excluded", cards(tables.excluded), state.excluded),
        ("doubled", cards(tables.doubled), by_seat(state.dealt) & doubled[:, None]),
        ("captured", cards(tables.captured), by_seat(state.won_by)),
        (f"could_hold({seat})", cards(tables.could_hold(seat)), jax_twin.could_hold(state, seat)),
    ]:
        different = (rust != np.asarray(jax_)).reshape(len(tables), -1).any(axis=1)
        if different.any():
            raise Mismatch(f"{name} at the table with seed {seed + different.argmax()}")


def trick_so_far(trick: np.ndarray, place: np.ndarray, in_tricks: np.ndarray) -> np.ndarray:
    """-1 for the cards still to come, and 0 where nobody is playing tricks."""
    return np.where(SEATS < place[:, None], trick, -1) * in_tricks[:, None]


def by_seat(who: jax.Array) -> np.ndarray:
    """From one seat per card to one set of cards per seat."""
    return SEATS[:, None] == np.asarray(who)[:, None]


def cross_check(
    matches: int,
    seed: int = 0,
    rules: trix.Rules = trix.Rules(),
    jax_rules: trix.Rules | None = None,
) -> Counter:
    """Plays this many whole matches and compares both engines after every move.

    Returns how often each rare thing happened. `jax_rules` gives the JAX engine other rules, to
    show that the check would notice.
    """
    jax_twin = compiled(jax_rules or rules)
    random = np.random.default_rng(seed)
    tables = trix.Tables(matches, seed, rules)
    state = jax_twin.deal(jax_twin.new(matches), cards(tables.hands))
    happened = Counter(deals=matches * 20)
    while True:
        compare(tables, jax_twin, state, int(random.integers(4)), seed)
        over = tables.over
        if over.all():
            if (tables.scores != np.asarray(jax_twin.returns(state))).any():
                raise Mismatch("returns")
            return happened
        legal = trix.unpack(tables.legal)
        moves = (legal * random.random(legal.shape)).argmax(axis=1)
        before = state
        state = jax_twin.step(state, moves.astype(np.int32))
        tables.play(moves.astype(np.uint8))
        happened["moves"] += int((~over).sum())
        count_rare_things(happened, before, state, moves, legal)
        state = jax_twin.deal(state, cards(tables.hands))


def count_rare_things(happened: Counter, before, after, moves, legal) -> None:
    """Shows that random play reaches the unusual rules."""
    before = jax.tree.map(np.asarray, before)
    after = jax.tree.map(np.asarray, after)
    tricks, layout = before.phase == twin.TRICKS, before.phase == twin.LAYOUT
    king = before.contract == twin.KING
    leading = tricks & (before.n_played % 4 == 0)
    only_hearts = ~legal[:, :52][:, twin.SUITS != twin.HEART].any(axis=1)
    ended = after.deal > before.deal

    # What became of the doubled cards in the trick that this move finished.
    just_won = (after.won_by >= 0) & (before.won_by < 0) & tricks[:, None]
    doubled = (just_won[:, twin.CAN_DOUBLE] & after.doubled).T
    winner, holder = after.won_by[:, twin.CAN_DOUBLE].T, after.dealt[:, twin.CAN_DOUBLE].T
    leader = after.play_seat[np.arange(len(moves)), np.maximum(after.n_played - 4, 0)]

    for name, where in {
        "new cards demanded": moves == twin.NEW_CARDS,
        "new cards declined": (before.phase == twin.REDEAL) & (moves == twin.PASS),
        "doubled card taken by another player": doubled & (winner != holder),
        "doubled card won by its holder on another's lead": doubled
        & (winner == holder)
        & (leader != holder),
        "doubled card led by its holder and won": doubled & (winner == holder) & (leader == holder),
        "two or more doubled cards in one trick": doubled.sum(axis=0) > 1,
        "heart led in King of Hearts from a hand of hearts": leading & king & only_hearts,
        "pass in Trix": layout & (moves == twin.PASS),
        "deal stopped early": tricks & ended & (after.n_played < 52),
        "deal played to the last card": tricks & ended & (after.n_played == 52),
    }.items():
        happened[name] += int(where.sum())


if __name__ == "__main__":
    deals = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    batch = 2_500
    total, started = Counter(), time.time()
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        parts = [pool.submit(cross_check, batch, seed) for seed in range(0, deals // 20, batch)]
        for part in as_completed(parts):
            total += part.result()
            print(f"{total['deals']:>12,} deals agree after {time.time() - started:.0f} s", flush=True)
    for name, count in total.items():
        print(f"{count:>12,}  {name}")
