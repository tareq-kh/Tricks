"""The table in trix.html: whole matches played in a browser, checked against the engine."""

import gzip
import itertools
import json
import math
import re
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import trix
from trix import Move

PAGE = Path(__file__).parents[1] / "trix.html"
DEALS, FEWEST = map(int, re.search(r"THINKING = { most: (\d+), least: (\d+),", PAGE.read_text()).groups())
SEATS = ("You", "Right", "Across", "Left")
NAMES = {"king": "King of Hearts", "queens": "Queens", "diamonds": "Diamonds", "ltoosh": "Ltoosh", "trix": "Trix"}
MATCHES = [
    {"seed": 7, "rules": {}, "players": ["person", "simple", "person", "search"], "by": "mouse"},
    {
        "seed": 2024,
        "rules": {
            "contract_order": ["trix", "queens", "king", "diamonds", "ltoosh"],
            "free_heart_leads": True,
            "forced_discard": True,
            "own_double_pays_leader": False,
            "swapped_points": True,
            "stop_early": False,
        },
        "players": ["person", "simple", "simple", "simple"],
        "by": "finger",
    },
    {
        "seed": 53,
        "rules": {"doubling": False, "redeal": False},
        "players": ["person", "simple", "simple", "simple"],
        "by": "keyboard",
    },
]


def test_the_page_is_built_from_its_latest_parts():
    page = PAGE.read_text()
    for part in (PAGE.parent / "table/page").iterdir():
        assert part.name == "index.html" or part.read_text().strip() in page, f"run table/build.py: {part.name} changed"


def play_in_the_page(matches: list[dict]) -> list[dict]:
    try:
        subprocess.run(["node", "-e", "require('playwright')"], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("this test needs Node and Playwright")
    script = Path(__file__).with_name("play_by_mouse.js")
    run = subprocess.run(["node", script, json.dumps(matches)], check=True, stdout=subprocess.PIPE)
    return json.loads(run.stdout)


def play_among_bots(seed: int, rules: trix.Rules) -> tuple:
    match = trix.Match(seed, rules)
    while not match.over:
        match.play(match.bot_move())
    return match.moves, match.scores


def test_the_page_knows_every_house_rule():
    usual = trix.Rules()
    others = [replace(usual, **{name: not value}) for name, value in asdict(usual).items() if isinstance(value, bool)]
    others.append(replace(usual, contract_order=("ltoosh", "king", "trix", "queens", "diamonds")))
    # The first match in which every one of them makes a difference.
    seed = next(
        seed
        for seed in itertools.count()
        if all(play_among_bots(seed, rules) != play_among_bots(seed, usual) for rules in others)
    )
    asked = [{"seed": seed, "rules": asdict(rules), "by": "bots"} for rules in [usual, *others]]
    for rules, shown in zip([usual, *others], play_in_the_page(asked)):
        match = trix.Match.load(shown["save"])
        assert match.rules == rules and (match.moves, match.scores) == play_among_bots(seed, rules)


@pytest.mark.parametrize("patient", [True, False])
def test_trained_networks_think_ahead_in_the_page(network_file, patient):
    packed = network_file.with_name("packed.trix")  # as vercel.json puts it online
    packed.write_bytes(gzip.compress(network_file.read_bytes()))
    asked = {"seed": 3, "by": "networks", "networks": str(network_file if patient else packed), "patient": patient}
    [shown] = play_in_the_page([asked])
    assert shown["players"] == ["network"] * 4
    assert [note.split(".")[0] for note in shown["notes"]] == [
        "Choose the file network",
        "This file has no networks for this table",
        "They are here, and think ahead before every move",
    ]
    match = trix.Match.load(shown["save"])
    network = trix.Network.load(network_file)
    replay = trix.Match(match.seed, match.rules)
    for move in match.moves:
        is_secret = replay.phase in ("double", "redeal")
        assert move == replay.bot_move(0 if is_secret else DEALS if patient else FEWEST, network=network)
        replay.play(move)
    assert replay.deal == 2


@pytest.fixture(scope="module")
def played():
    return play_in_the_page(MATCHES)


def moves_shown(turn: dict, match: trix.Match) -> list[str]:
    """The moves behind what the page offered."""
    moves = {name: contract for contract, name in NAMES.items()}
    moves |= {"New cards": "redeal", "Keep this hand": "pass", "Keep quiet": "pass"}
    if match.phase == "double":
        asked = match.view(match.to_move).asked
        moves["Double it"] = f"double {asked}"
        sign = str(asked).translate(str.maketrans("CDHS", "♣♦♥♠")) if asked != Move["QD"] else "Q♦"
        assert turn["title"].endswith(f"Double {sign}?")
    return [moves.get(words, words) for words in turn["choices"]]


def rounded(points: float) -> int:
    """To whole points as JavaScript does it: halves go up."""
    return math.floor(points + 0.5)


@pytest.mark.parametrize("index", range(len(MATCHES)))
def test_a_whole_match(played, index):
    asked_for, shown = MATCHES[index], played[index]
    assert shown["problems"] == []
    match = trix.Match.load(shown["save"])
    rules = {rule: tuple(value) if isinstance(value, list) else value for rule, value in asked_for["rules"].items()}
    assert match.over and match.seed == asked_for["seed"] and match.rules == trix.Rules(**rules)

    # Every turn offered exactly the legal moves, every hint was right, and every other move was the bot's.
    deals = {"simple": 0, "search": DEALS}
    turns = {turn["made"]: turn for turn in shown["turns"]}
    replay = trix.Match(match.seed, match.rules)
    for made, move in enumerate(match.moves):
        player = asked_for["players"][replay.to_move]
        if turn := turns.get(made):
            choices = moves_shown(turn, replay)
            assert player == "person" and sorted(choices) == sorted(map(str, replay.legal()))
            if turn["hint"] >= 0:
                expected = replay.expected_points(deals["search"])
                assert [int(points) for points in turn["expected"]] == [rounded(expected[Move[name]]) for name in choices]
                is_secret = replay.phase in ("double", "redeal")  # the bot itself does not think about those
                assert is_secret or choices[turn["hint"]] == str(replay.bot_move(deals["search"]))
        elif player == "person":
            assert replay.legal() == (Move["pass"],)
        else:
            assert move == replay.bot_move(deals[player])
        replay.play(move)

    # Every number that was shown is right.
    totals = [0] * 4
    deals = []
    for result in match.results:
        totals = [total + points for total, points in zip(totals, result.points)]
        deals.append([NAMES[result.contract], [list(row) for row in zip(SEATS, result.points, totals)]])
    assert shown["deals"] == deals[:-1]
    end = shown["end"]
    assert sorted(end["result"]) == sorted(deals[-1][1])
    assert [row[2] for row in end["result"]] == sorted(match.scores, reverse=True)
    assert end["plates"] == list(match.scores)
    sheet = []
    for kingdom in range(4):
        results = {result.contract: result for result in match.results[5 * kingdom : 5 * kingdom + 5]}
        owner = SEATS[results["king"].owner]
        sheet.append([f"{kingdom + 1}. {owner}", *map(sum, zip(*(result.points for result in results.values())))])
        sheet += [[NAMES[contract].split()[0], *results[contract].points] for contract in NAMES]
    assert end["sheet"] == [*sheet, ["Total", *match.scores]]
