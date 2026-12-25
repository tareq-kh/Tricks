"""The Python package: one match at a time, many at once, saving, and the README."""

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

import trix
from trix import Move


def play_out(match: trix.Match, seed: int) -> trix.Match:
    chooser = random.Random(seed)
    while not match.over:
        match.play(chooser.choice(match.legal()))
    return match


@pytest.mark.parametrize("example", re.findall(r"```python\n(.*?)```", Path("README.md").read_text(), re.S))
def test_the_examples_in_the_readme_run(example):
    exec(example, {})


def test_moves_have_names():
    assert Move["7H"] == 22 and str(Move(22)) == "7H" and repr([Move["double KH"]]) == "[double KH]"
    by_name, by_number = trix.Match(seed=1), trix.Match(seed=1)
    by_name.play("trix")
    by_number.play(Move["trix"])
    assert by_name.moves == by_number.moves == (Move["trix"],)


def test_illegal_moves_are_refused():
    match = trix.Match(seed=1)
    for wrong in ("7H", 0, 64, 255):
        with pytest.raises(ValueError):
            match.play(wrong)
    with pytest.raises(KeyError):
        match.play("1H")
    with pytest.raises(ValueError):
        match.view(4)
    assert match.moves == ()


def test_a_saved_match_can_be_replayed():
    rules = trix.Rules(contract_order=("trix", "king", "queens", "diamonds", "ltoosh"))
    match = play_out(trix.Match(rules=rules), seed=1)
    again = trix.Match.load(match.save())
    assert again.save() == match.save()
    assert (again.results, again.rules, again.seed) == (match.results, rules, match.seed)

    unfinished = trix.Match(seed=3)
    unfinished.play("king")
    assert trix.Match.load(unfinished.save()).hands == unfinished.hands


def test_a_changed_file_is_refused():
    saved = json.loads(play_out(trix.Match(seed=2), seed=2).save())
    saved["scores"][0] += 25
    with pytest.raises(ValueError, match="do not match"):
        trix.Match.load(json.dumps(saved))
    saved["seed"] += 1
    with pytest.raises(ValueError, match="not legal"):
        trix.Match.load(json.dumps(saved))


def test_a_view_shows_your_own_cards_only():
    match = trix.Match(seed=7)
    match.play("queens")
    assert match.phase == "double"
    for seat in range(4):
        view = match.view(seat)
        others = {card for s in range(4) if s != seat for card in match.hands[s]}
        assert view.hand == view.could_hold[seat] == match.hands[seat]
        assert (Move["7H"] in view.excluded[seat]) == (seat != view.owner)
        assert (view.phase, view.asked is not None) == (
            ("double", True) if seat == match.to_move else ("tricks", False)
        )
        for other in set(range(4)) - {seat}:
            assert others - set(view.could_hold[other]) <= {Move["7H"]}


def test_the_rule_based_player_beats_random_ones():
    chooser = random.Random(8)
    total = 0
    for seed in range(40):
        match, bot = trix.Match(seed), seed % 4
        while not match.over:
            move = match.bot_move() if match.to_move == bot else chooser.choice(match.legal())
            match.play(move)
        total += match.scores[bot]
    assert total / 40 > 500
    with pytest.raises(ValueError):
        match.bot_move()


def test_the_search_bot_thinks_the_same_way_every_time():
    match = trix.Match(seed=9)
    while not match.over:
        points = match.expected_points(deals=5)
        assert points == match.expected_points(deals=5) and sorted(points) == list(match.legal())
        move = match.bot_move(deals=5)
        assert move == match.bot_move(deals=5) and move in match.legal()
        match.play(match.bot_move())
    with pytest.raises(ValueError):
        match.expected_points()


def test_the_search_bot_beats_the_rule_based_player():
    total = 0
    for seed in range(16):
        match, bot = trix.Match(seed), seed % 4
        while not match.over:
            match.play(match.bot_move(deals=30 if match.to_move == bot else 0))
        total += match.scores[bot]
    assert total / 16 > 100


def test_a_network_plays_and_thinks_ahead(tmp_path):
    random = np.random.default_rng(0)
    layers = [2112, 512, 128, 64]
    weights = 6 * sum((a + 1) * b for a, b in zip(layers, layers[1:]))
    file = tmp_path / "network.trix"
    parts = [np.array(layers, "<u4"), np.zeros(32, "<f4"), random.normal(0, 0.1, weights)]
    parts[2] = parts[2].astype("<f2")
    file.write_bytes(b"trixnet1" + b"".join(part.tobytes() for part in parts))
    network = trix.Network.load(file)
    match = trix.Match(seed=1)
    while match.deal < 2:
        assert match.bot_move(deals=2, network=network) in match.legal()
        points = match.expected_points(deals=2, network=network)
        assert sorted(points) == sorted(match.legal())
        match.play(match.bot_move(network=network))
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="not a network"):
        trix.Network.load(file)


def test_house_rules_are_checked():
    with pytest.raises(ValueError):
        trix.Rules(contract_order=("king",) * 5)
    assert trix.Rules(contract_order=list(trix.CONTRACTS)).contract_order == trix.CONTRACTS


def test_many_tables_play_like_single_matches():
    count = 50
    tables = trix.Tables(count, seed=100)
    matches = [trix.Match(seed) for seed in range(100, 100 + count)]
    chooser = random.Random(6)
    while not tables.over.all():
        moves = np.zeros(count, np.uint8)
        legal, hands = trix.unpack(tables.legal), trix.unpack(tables.hands)
        for i, match in enumerate(matches):
            assert tuple(np.flatnonzero(legal[i])) == match.legal()
            assert tuple(tables.scores[i]) == match.scores
            if not match.over:
                assert tables.to_move[i] == match.to_move
                assert tuple(np.flatnonzero(hands[i, 2])) == match.hands[2]
                moves[i] = chooser.choice(match.legal())
                match.play(moves[i])
        tables.play(moves)
    assert all(match.over for match in matches)


def test_one_illegal_move_stops_every_table():
    tables = trix.Tables(3)
    moves = trix.unpack(tables.legal).argmax(axis=1).astype(np.uint8)
    before = tables.hands
    for wrong in (np.where([0, 0, 1], 63, moves).astype(np.uint8), moves[:2]):
        with pytest.raises(ValueError):
            tables.play(wrong)
    assert (tables.phase == trix.PHASES.index("choose")).all() and (tables.hands == before).all()


def test_both_languages_have_the_same_usual_rules():
    tables, again = trix.Tables(200), trix.Tables(200, rules=trix.Rules())
    chooser = np.random.default_rng(7)
    while not tables.over.all():
        assert (tables.legal == again.legal).all() and (tables.scores == again.scores).all()
        legal = trix.unpack(tables.legal)
        moves = (legal * chooser.random(legal.shape)).argmax(axis=1).astype(np.uint8)
        tables.play(moves)
        again.play(moves)
    assert (tables.scores == again.scores).all()
