"""The training: whether Rust and JAX calculate the same, and whether a short one teaches anything."""

import random
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import trix
from trix import train
from trix._engine import PARTS, compare
from trix.train import SCALES, SHAPES, Learner, bits, expect, later_points, network_file


def learner(part: int) -> Learner:
    return Learner(part, train.CHUNK, 1024, jax.random.key(part))


def test_rust_and_jax_expect_the_same_points():
    learners = [learner(part) for part in range(PARTS)]
    file = network_file([one.layers() for one in learners], np.zeros(32, np.float32))
    network = trix.Network(file)
    dice, checked = random.Random(1), np.zeros(PARTS)
    match = trix.Match(seed=1)
    while not match.over:
        legal = match.legal()
        if len(legal) > 1:
            part, inputs = match._match.inputs()
            expected = expect(
                learners[part].state["average"], bits(jnp.array([inputs], jnp.uint32))
            )[0]
            for move, points in network.values(match._match):
                # The weights are rounded in Rust, so a small difference is fine.
                assert points == pytest.approx(expected[move] * SCALES[part], abs=0.5)
            checked[part] += 1
        match.play(dice.choice(legal))
    assert (checked > 10).all()


def test_contracts_for_later_have_a_value():
    # A network that knows one thing: King brings 30 points with the 2 of clubs and costs 30
    # without it. Everything else is worth 5.
    choice = learner(PARTS - 1)
    layers = {name: np.zeros(shape, np.float32) for name, shape in SHAPES.items()}
    layers["first"][0, 0] = layers["second"][0, 0] = 1
    layers["last"][53, 0] = 60 / choice.scale
    layers["last_bias"][53:58] = np.array([-30, 5, 5, 5, 5]) / choice.scale
    choice.state["average"] = layers
    inputs, legal, points = (np.asarray(each).copy() for each in choice.exercises)
    inputs[::2, 0] = 1  # every other hand has the 2 of clubs
    legal[:, 1] = 0b11111 << 21
    points[:, 53:58] = 5
    points[:, 53] = np.where(inputs[:, 0], 30, -30)
    choice.exercises, choice.seen = (inputs, legal, points), len(inputs)

    later = later_points(choice)
    assert later[0b00000] == 0
    assert later[0b00001] == 0  # King has to be played with any hand
    assert later[0b11110] == pytest.approx(20)
    # King now with a good hand and Queens later, or the other way round.
    assert later[0b00011] == pytest.approx((30 + 5) / 2 + (5 + 0) / 2)
    # The longer the owner can wait for a good hand, the better.
    assert later[0b00111] == pytest.approx((30 + 10) / 2 + (5 + later[0b00011]) / 2)


def test_a_short_training_teaches_something(tmp_path, capsys):
    options = {"threads": 2, "lessons": 0.6, "room": 50_000, "batch": 1024}

    def run(hours: float) -> str:
        command = [sys.executable, "-m", "trix.train", tmp_path, "--hours", hours, "--no-exams"]
        command += [word for name, value in options.items() for word in (f"--{name}", value)]
        result = subprocess.run(map(str, command), capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert "The training is over" in run(40 / 3600)
    _, (points, margin) = compare(str(tmp_path / "network.trix"), "random", 50)
    assert points > margin
    # Started again, it has nothing left to do, or goes on where it stopped.
    before = dict(np.load(tmp_path / "state.npz"))
    assert "exercises" not in run(40 / 3600)
    run(45 / 3600)
    after = np.load(tmp_path / "state.npz")
    assert after["spent"] >= 45
    assert all(after[f"{part}['time']"] >= before[f"{part}['time']"] for part in range(PARTS))

    training = train.Training(tmp_path, 1, **options, exams=True)
    training.examine("network.trix", [(":2", "random", "random players", 5)])
    exam = "EXAM of network.trix while thinking ahead against three random players: wins"
    assert exam in capsys.readouterr().out

    network = trix.Network.load(tmp_path / "network.trix")
    match = trix.Match(seed=2)
    while not match.over:
        assert match.bot_move(network=network) in match.legal()
        match.play(match.bot_move(deals=match.to_move % 2, network=network))
