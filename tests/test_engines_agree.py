"""The Rust and JAX engines must agree. `cross_check.py` runs the same check on a million deals."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cross_check import Mismatch, cards, compiled, cross_check

import trix
from trix import jax_engine as twin

USUAL = trix.Rules()
FIXED_ORDER = ("trix", "queens", "king", "diamonds", "ltoosh")
SWITCHES = [
    {"doubling": False},
    {"contract_order": FIXED_ORDER},
    {"free_heart_leads": True},
    {"forced_discard": True},
    {"own_double_pays_leader": False},
    {"swapped_points": True},
    {"redeal": False},
    {"stop_early": False},
]


def name(switch: dict) -> str:
    return next(iter(switch))


def test_they_agree_on_the_usual_rules():
    happened = cross_check(500, seed=0)
    assert all(count > 10 for count in happened.values()), happened


@pytest.mark.parametrize("switch", SWITCHES, ids=name)
def test_they_agree_on_every_house_rule(switch):
    rules = replace(USUAL, **switch)
    cross_check(200, seed=1000, rules=rules)
    # The check would notice if one engine ignored the switch.
    with pytest.raises(Mismatch):
        cross_check(200, seed=1000, rules=USUAL, jax_rules=rules)


def test_they_agree_with_every_switch_changed_at_once():
    changed = {key: value for switch in SWITCHES for key, value in switch.items()}
    cross_check(200, seed=2000, rules=trix.Rules(**changed))
    # Without doubling its other rule never matters, so try that one with doubling too.
    cross_check(200, seed=3000, rules=trix.Rules(**changed | {"doubling": True}))


def test_every_player_sees_the_same_on_both():
    count = 12
    matches = [trix.Match(seed) for seed in range(count)]
    tables = trix.Tables(count, seed=0)
    jax_twin = compiled(USUAL)
    see = jax.vmap(jax_twin.game.view, (None, 0))
    views = jax.jit(jax.vmap(lambda state: see(state, jnp.arange(4))))
    random = np.random.default_rng(4)
    state = jax_twin.deal(jax_twin.new(count), cards(tables.hands))
    masked = 0
    while not tables.over.all():
        seen = jax.tree.map(np.asarray, views(state))
        moves = np.zeros(count, np.uint8)
        for i, match in enumerate(matches):
            if match.over:
                continue
            for seat in range(4):
                view = match.view(seat)
                assert as_view({key: x[i, seat] for key, x in seen.items()}) == view
                masked += view.phase != match.phase
            moves[i] = random.choice(match.legal())
            match.play(moves[i])
        tables.play(moves)
        state = jax_twin.deal(jax_twin.step(state, moves.astype(np.int32)), cards(tables.hands))
    assert masked > 100


def as_view(view: dict) -> trix.View:
    """The JAX engine's view of one player, written like the Rust engine's."""

    def chosen(which) -> tuple[trix.Move, ...]:
        return tuple(trix.Move(card) for card in np.flatnonzero(which))

    n_played, contract, asked = view["n_played"], view["contract"], view["asked"]
    seats_and_cards = zip(view["play_seat"][:n_played], view["play"][:n_played])
    plays = [(seat, trix.Move(card)) for seat, card in seats_and_cards]
    phase = trix.PHASES[view["phase"]]
    doubled_by = np.full(52, -1)
    doubled_by[twin.CAN_DOUBLE] = view["doubled_by"]
    return trix.View(
        rules=USUAL,
        seat=view["seat"],
        phase=phase,
        to_move=view["to_move"],
        asked=None if asked < 0 else trix.Move(asked),
        deal=view["deal"],
        redeals=view["redeals"],
        owner=view["owner"],
        contract=None if contract < 0 else trix.CONTRACTS[contract],
        contracts_left=tuple(c for c, used in zip(trix.CONTRACTS, view["used"]) if not used),
        scores=tuple(view["scores"]),
        points=tuple(view["points"]),
        hand=chosen(view["hand"]),
        hand_sizes=tuple(view["hand_sizes"]),
        plays=tuple(plays),
        trick=tuple(plays[n_played - n_played % 4 :]) if phase == "tricks" else (),
        captured=tuple(chosen(view["won_by"] == seat) for seat in range(4)),
        doubled=tuple(chosen(doubled_by == seat) for seat in range(4)),
        excluded=tuple(chosen(which) for which in view["excluded"]),
        could_hold=tuple(chosen(which) for which in view["could_hold"]),
    )


def test_cards_can_be_dealt_one_by_one():
    """OpenSpiel deals one card at a time, each to the next seat. The result must be the same."""
    game = twin.Trix()
    step = jax.jit(game.apply_action)
    state = game.new_initial_state()
    order = np.random.default_rng(5).permutation(52)
    for i, card in enumerate(order):
        assert state.phase == twin.DEAL and game.is_chance_node(state)
        assert not game.legal_actions_mask(state).any()
        likely = np.asarray(game.chance_outcomes(state))
        np.testing.assert_allclose(likely[order[i:]], 1 / (52 - i), rtol=1e-6)
        assert likely.sum() == pytest.approx(1)
        state = step(state, card)
    holder = np.empty(52, np.int8)
    holder[order] = np.arange(52) % 4
    at_once = game.deal(game.new_initial_state(), jnp.asarray(holder))
    assert jax.tree.all(jax.tree.map(lambda a, b: (a == b).all(), state, at_once))


def test_a_deal_in_progress_stays_secret():
    game = twin.Trix()
    step, view = jax.jit(game.apply_action), jax.jit(game.view)
    random = np.random.default_rng(6)
    order = random.permutation(52).reshape(13, 4)
    # Seat 0 gets the same cards again, while the others get theirs in another order. The second
    # state also still remembers something from the deal before.
    other = order.copy()
    other[:, 1:] = random.permutation(order[:, 1:].ravel()).reshape(13, 3)
    a = game.new_initial_state()
    b = a._replace(excluded=jnp.ones((4, 52), bool))
    for card, other_card in zip(order.ravel(), other.ravel()):
        assert jax.tree.all(jax.tree.map(lambda x, y: (x == y).all(), view(a, 0), view(b, 0)))
        a, b = step(a, card), step(b, other_card)


def test_the_jax_shuffle_is_fair():
    deals = jax.vmap(twin.shuffle)(jax.random.split(jax.random.key(0), 40_000))
    seats = np.asarray(deals)[:, :, None] == np.arange(4)
    assert (seats.sum(axis=1) == 13).all()
    # 5.5 standard deviations is about 476 deals.
    assert (abs(seats.sum(axis=0) - 10_000) < 476).all()


def test_nothing_happens_after_the_end():
    jax_twin = compiled(USUAL)
    tables = trix.Tables(4, 0)
    state = jax_twin.deal(jax_twin.new(4), cards(tables.hands))
    while not tables.over.all():
        moves = trix.unpack(tables.legal).argmax(axis=1)
        tables.play(moves.astype(np.uint8))
        state = jax_twin.deal(jax_twin.step(state, moves.astype(np.int32)), cards(tables.hands))
    after = jax_twin.step(state, np.zeros(4, np.int32))
    assert jax.tree.all(jax.tree.map(lambda a, b: (a == b).all(), state, after))
    assert (state.current_player == twin.NOBODY).all()
    assert not jax_twin.legal(state).any()
