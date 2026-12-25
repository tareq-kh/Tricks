"""Trains the networks that play Trix.

    python -m trix.train runs/night --hours 10

In the background, all processor cores play matches. Some turns become exercises: every legal move
is tried on the real cards, and the deal is played to its end after each one. The networks learn to
expect the points that this brings. At first the rule-based player does the playing. Then the
networks take over, and from there on they learn from their own, better and better play.

Two things keep them from going round in circles. The one who learns meets opponents who stay the
same for a while, and some of them are older. And the steps of the learning get smaller and smaller.

Now and then a network is kept as `older-NN.trix` and has to pass an exam against the search bot. The
folder also gets the newest network as `network.trix`, and everything that is needed to go on after
a stop: just start the same command again.
"""

import argparse
import os
import secrets
import signal
import threading
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # take no more memory than needed

import jax
import jax.numpy as jnp
import numpy as np

from trix._engine import LAYERS, PARTS, Network, Practice, compare, suit_swaps
from trix.rules import CONTRACTS

INPUTS, FIRST, SECOND, MOVES = LAYERS
SHAPES = {
    "first": (INPUTS, FIRST),
    "first_bias": (FIRST,),
    "second": (FIRST, SECOND),
    "second_bias": (SECOND,),
    "last": (MOVES, SECOND),
    "last_bias": (MOVES,),
}
NAMES = (*CONTRACTS, "choice")
# A usual difference between two moves, in points. Dividing by it makes all networks learn alike.
SCALES = (30, 20, 15, 25, 30, 30)
# The suits that are special in each contract, and before it is chosen.
SPECIAL_SUITS = ({2}, set(), {1}, set(), set(), {1, 2})

# How far one step of the learning goes: at the start, when the networks take over and at the end.
RATES = (1e-3, 2e-4, 5e-6)
BLOCKS = 64  # how often the opponents change
KEEP_EVERY = 4  # which of them stay as older opponents
OLDER = 0.3  # how often the opponents of a deal are one of those instead of the newest
EXERCISES = 0.5  # how often a turn of the learner becomes an exercise
RANDOM_MOVES = 0.03
CHUNK = 8192  # how many exercises arrive at once
USES = 2  # how often each one is used, after the lessons

# Who plays the exams: how many deals the network thinks ahead, the three others, what to call them,
# and how many matches there are for each processor thread. Each match is played from all four seats.
EXAMS = (("", "simple", "rule-based players", 25), ("", "search:100", "quick search bots", 8))
LAST_EXAMS = (
    ("", "simple", "rule-based players", 25),
    ("", "search:500", "search bots", 12),
    (":100", "search:500", "search bots", 12),
)
LAST_HOURS = 0.5  # what the last ones take, about


def expect(layers, inputs):
    """The points that every move brings, divided by the scale."""
    first = jax.nn.relu(inputs @ layers["first"] + layers["first_bias"])
    second = jax.nn.relu(first @ layers["second"] + layers["second_bias"])
    return second @ layers["last"].T + layers["last_bias"]


def bits(words):
    """One number, 0 or 1, for each bit of these 32-bit numbers."""
    ones = words[..., None] >> jnp.arange(32, dtype=jnp.uint32) & 1
    return ones.reshape(*words.shape[:-1], -1).astype(jnp.float32)


def loss(layers, inputs, legal, points, swap):
    """How wrong the network is about the differences between the moves of a turn.

    How good the turn is for the player as a whole matters little: it does not change the choice,
    and it is mostly luck.
    """
    to, moves = swap
    swapped = layers | {"first": layers["first"][to]}
    swapped |= {name: layers[name][moves] for name in ("last", "last_bias")}
    error = (expect(swapped, inputs) - points) * legal
    count = legal.sum(axis=1, keepdims=True)
    common = error.sum(axis=1, keepdims=True) / count
    differences = ((error - common * legal) ** 2).sum(axis=1, keepdims=True) / count
    return (differences + 0.02 * common**2).mean()


@partial(jax.jit, donate_argnums=0)
def add(exercises, new, at):
    """Puts new exercises in the place of old ones."""
    put = partial(jax.lax.dynamic_update_slice_in_dim, start_index=at, axis=0)
    return jax.tree.map(put, exercises, new)


@partial(jax.jit, static_argnames=("steps", "batch"), donate_argnums=0)
def learn(state, exercises, count, swaps, scale, rate, key, *, steps, batch):
    """Learns from exercises picked at random, with Adam. Returns how wrong the network was."""

    def step(state, key):
        first, second = jax.random.split(key)
        inputs, legal, points = (
            each[jax.random.randint(first, batch, 0, count)] for each in exercises
        )
        swap = jax.tree.map(lambda each: each[jax.random.randint(second, (), 0, len(each))], swaps)
        wrong, slope = jax.value_and_grad(loss)(
            state["layers"], bits(inputs), bits(legal), points / scale, swap
        )
        time = state["time"] + 1
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, state["mean"], slope)
        square = jax.tree.map(lambda s, g: 0.999 * s + 0.001 * g * g, state["square"], slope)
        layers = jax.tree.map(
            lambda w, m, s: (
                w - rate * m / (1 - 0.9**time) / (jnp.sqrt(s / (1 - 0.999**time)) + 1e-8)
            ),
            state["layers"],
            mean,
            square,
        )
        keep = 1 - 1 / (time / 10 + 1)  # an average of the last 10% of all steps, about
        average = jax.tree.map(lambda a, w: keep * a + (1 - keep) * w, state["average"], layers)
        return dict(time=time, layers=layers, mean=mean, square=square, average=average), wrong

    state, wrong = jax.lax.scan(step, state, jax.random.split(key, steps))
    return state, wrong.mean()


class Learner:
    """One of the networks, and the newest exercises for it."""

    def __init__(self, part: int, room: int, batch: int, key):
        self.scale, self.batch = SCALES[part], batch
        suits, to, moves = suit_swaps()
        fine = [
            i
            for i, swap in enumerate(suits)
            if all(swap[suit] == suit for suit in SPECIAL_SUITS[part])
        ]
        self.swaps = (jnp.asarray(to[fine]), jnp.asarray(moves[fine]))

        keys = iter(jax.random.split(key, 3))
        layers = {name: jnp.zeros(shape) for name, shape in SHAPES.items()}
        # About 100 inputs are on at a time.
        for name, spread in {
            "first": 0.14,
            "second": (2 / FIRST) ** 0.5,
            "last": 0.3 / SECOND**0.5,
        }.items():
            layers[name] = spread * jax.random.normal(next(keys), SHAPES[name])
        zeros = jax.tree.map(jnp.zeros_like, layers)
        self.state = dict(time=0, layers=layers, mean=zeros, square=zeros, average=layers)
        self.state = jax.tree.map(jnp.array, self.state)  # `learn` reuses the memory of each

        self.room = max(room // CHUNK, 1) * CHUNK
        self.exercises = (
            jnp.zeros((self.room, INPUTS // 32), jnp.uint32),
            jnp.zeros((self.room, MOVES // 32), jnp.uint32),
            jnp.zeros((self.room, MOVES), jnp.int16),
        )
        self.seen = 0
        self.wrong = jnp.nan

    def learn(self, exercises, uses: int, rate: float, key) -> None:
        """Takes a chunk of new exercises and learns for a while from old and new ones."""
        jax.block_until_ready(self.wrong)  # do not run ahead of the graphics card
        self.exercises = add(self.exercises, exercises, self.seen % self.room)
        self.seen += CHUNK
        self.state, self.wrong = learn(
            self.state,
            self.exercises,
            min(self.seen, self.room),
            self.swaps,
            self.scale,
            rate,
            key,
            steps=uses * CHUNK // self.batch,
            batch=self.batch,
        )

    def layers(self) -> dict[str, np.ndarray]:
        """The averaged weights, for points instead of scaled ones."""
        layers = {name: np.asarray(weights) for name, weights in self.state["average"].items()}
        return layers | {name: layers[name] * self.scale for name in ("last", "last_bias")}


@jax.jit
def _choices(layers, inputs):
    return expect(layers, bits(inputs))


def later_points(choice: Learner) -> np.ndarray:
    """What the owner can expect from every set of contracts, compared with the average player.

    The owner has to play all five sooner or later, so taking Trix now also means not having it
    later. The hands do not depend on the contracts that are left. That is why a turn with many
    contracts to choose from also shows what happens with any of them.
    """
    later = np.zeros(32, np.float32)
    count = min(choice.seen, choice.room, 1 << 16)
    if count == 0:
        return later
    inputs, legal, points = (np.asarray(each[:count]) for each in choice.exercises)
    guesses = np.concatenate(
        [
            np.asarray(_choices(choice.state["average"], part))
            for part in np.split(inputs, count // CHUNK)
        ]
    )
    there = legal[:, 1] >> 21 & 31  # the contracts are moves 53 to 57
    guesses, points = guesses[:, 53:58] * choice.scale, points[:, 53:58]
    for left in sorted(range(1, 32), key=int.bit_count):
        contracts = [contract for contract in range(5) if left >> contract & 1]
        rest = later[[left & ~(1 << contract) for contract in contracts]]
        turns = there & left == left
        best = (guesses[turns][:, contracts] + rest).argmax(axis=1)
        if len(best):
            later[left] = (points[turns][:, contracts] + rest)[np.arange(len(best)), best].mean()
    return later


def network_file(parts: list[dict[str, np.ndarray]], later: np.ndarray) -> bytes:
    """The networks as `Network` reads them."""
    head = b"trixnet1" + np.array(LAYERS, "<u4").tobytes() + later.astype("<f4").tobytes()
    return head + b"".join(
        layers[name].astype("<f2").tobytes() for layers in parts for name in SHAPES
    )


def write(path: Path, data: bytes) -> None:
    """Writes a file so that it is never half finished."""
    new = path.with_name(path.name + ".new")
    new.write_bytes(data)
    new.replace(path)


class Training:
    def __init__(
        self,
        folder: Path,
        hours: float,
        threads: int,
        lessons: float,
        room: int,
        batch: int,
        exams: bool,
    ):
        self.folder, self.total, self.threads = folder, hours * 3600, threads
        self.lessons, self.exams = lessons, exams
        folder.mkdir(parents=True, exist_ok=True)
        self.key = jax.random.key(secrets.randbits(32))
        self.learners = [Learner(part, room, batch, self.next_key()) for part in range(PARTS)]
        self.done = 0.0  # seconds, before this start
        self.older = []
        if (folder / "state.npz").exists():
            self.load()
        self.start = time.monotonic()
        self.practice = Practice(threads, secrets.randbits(64), EXERCISES, RANDOM_MOVES, OLDER)

    def next_key(self):
        self.key, key = jax.random.split(self.key)
        return key

    @property
    def spent(self) -> float:
        """How many seconds the training has taken so far, before a stop too."""
        return self.done + time.monotonic() - self.start

    def file(self) -> bytes:
        return network_file(
            [learner.layers() for learner in self.learners],
            later_points(self.learners[-1]),
        )

    def save(self) -> None:
        arrays = {"spent": self.spent}
        for part, learner in enumerate(self.learners):
            leaves, _ = jax.tree.flatten_with_path(learner.state)
            arrays |= {
                f"{part}{jax.tree_util.keystr(path)}": np.asarray(leaf) for path, leaf in leaves
            }
        path = self.folder / "state.new.npz"
        np.savez(path, **arrays)
        path.replace(self.folder / "state.npz")

    def load(self) -> None:
        with np.load(self.folder / "state.npz") as arrays:
            self.done = float(arrays["spent"])
            for part, learner in enumerate(self.learners):
                leaves, tree = jax.tree.flatten_with_path(learner.state)
                saved = [arrays[f"{part}{jax.tree_util.keystr(path)}"] for path, _ in leaves]
                learner.state = jax.tree.unflatten(tree, map(jnp.asarray, saved))
        self.older = [Network.load(path) for path in sorted(self.folder.glob("older-*.trix"))]

    def run(self) -> None:
        """Trains until the time is up."""
        block = -1
        changed = saved = said = examined = -np.inf
        opponents, exam = [], threading.Thread()
        while (spent := self.spent) < self.total:
            progress = spent / self.total
            taken = self.practice.take(CHUNK)
            if taken is not None:
                part, *exercises = taken
                rate = np.exp(np.interp(progress, (0, self.lessons, 1), np.log(RATES)))
                # The rule-based player is so quick that there are always new exercises.
                uses = 1 if progress < self.lessons else USES
                self.learners[part].learn(tuple(exercises), uses, rate, self.next_key())
            if progress > self.lessons and spent - changed > 10:
                changed = spent
                file = self.file()
                network = Network(file)
                if block != int(progress * BLOCKS):
                    block = int(progress * BLOCKS)
                    if block >= len(self.older) * KEEP_EVERY:
                        name = f"older-{len(self.older):02}.trix"
                        write(self.folder / name, file)
                        self.older.append(network)
                        if self.exams and spent - examined > 1800 and not exam.is_alive():
                            examined = spent
                            exam = threading.Thread(
                                target=self.examine, args=(name, EXAMS), daemon=True
                            )
                            exam.start()
                    opponents = [*self.older, network]
                self.practice.change(network, opponents)
            if spent - said > self.total / 200 and all(learner.seen for learner in self.learners):
                said = spent
                self.say()
            if spent - saved > 600:
                saved = spent
                self.finish()
        if exam.is_alive():
            exam.join()

    def finish(self) -> None:
        """Saves everything, so that the training can go on later."""
        self.save()
        write(self.folder / "network.trix", self.file())

    def say(self) -> None:
        seen = sum(learner.seen for learner in self.learners)
        wrong = ", ".join(
            f"{name} {float(learner.wrong):.3f}" for name, learner in zip(NAMES, self.learners)
        )
        self.print(f"{seen / 1e6:.1f} million exercises since the start. Error: {wrong}")

    def examine(self, name: str, exams) -> None:
        """Lets a network play against three others of a kind and says how it did."""
        for deals, others, called, matches in exams:
            (wins, _), (points, margin) = compare(
                f"{self.folder / name}{deals}", others, matches * self.threads
            )
            thinking = " while thinking ahead" if deals else ""
            self.print(
                f"EXAM of {name}{thinking} against three {called}: wins {wins:.0f}% of the matches "
                f"(25% is even), {points:+.0f} points a match, give or take {margin:.0f}"
            )

    def print(self, text: str) -> None:
        minutes = round(self.spent / 60)
        print(f"{minutes // 60:2}:{minutes % 60:02}  {text}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trains the networks that play Trix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("folder", type=Path, help="where the results go")
    add("--hours", type=float, default=10, help="how long it takes in all")
    cores = len(os.sched_getaffinity(0))
    add("--threads", type=int, default=max(cores - 1, 1), help="processor threads that play")
    add("--lessons", type=float, default=0.03, help="share of the time to watch simple players")
    add("--room", type=int, default=1 << 21, help="exercises to keep for each network")
    add("--batch", type=int, default=4096, help="exercises in each step")
    add("--no-exams", action="store_true", help="do not measure how well the networks play")
    args = vars(parser.parse_args())
    if exams := not args.pop("no_exams"):
        args["hours"] = max(args["hours"] - LAST_HOURS, 0)

    # Stop in the same orderly way as after Ctrl+C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    training = Training(**args, exams=exams)
    device = jax.devices()[0].device_kind
    training.print(f"Learning on {device}, playing on {training.threads} processor threads")
    try:
        training.run()
    except KeyboardInterrupt:
        training.print("Stopped. Start the same command again to go on.")
        return
    finally:
        training.finish()
    training.print(f"The training is over. The network is in {training.folder / 'network.trix'}")
    if exams:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)  # there is nothing left to save
        training.print("The last exams take about half an hour")
        del training.practice  # the exams get the whole processor
        training.examine("network.trix", LAST_EXAMS)
        training.print("Done")


if __name__ == "__main__":
    main()
