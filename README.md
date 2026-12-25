# Tricks

The card game Trix (تركس) as a program: first the game itself, then a table to play it with the mouse, and finally an AI that beats people at it.

The game and the table are finished. The AI comes next. Until then, a simple rule-based player takes the other three seats.

## Play with the mouse

Download [trix.html](trix.html) and open it in a browser. This one file is the whole table, with nothing to install. It works on a phone too.

Click a card to play it. Cards you may not play are grey. A click on the empty table makes the others hurry. The buttons do the rest:

- **Hint** shows what the rule-based player would do, and **Take back** undoes your last choice.
- **Replay deal** starts the same cards again, **Last trick** shows it once more, and **Show hands** opens all four hands.
- **New match** has the house rules. The same match number always deals the same cards.
- **Save or load** turns the match into text. `trix.Match.load` in Python reads that text too.
- **Settings** has the speed of the others, and the seats you play yourself.

## Play a match from Python

You need Python 3.12 or newer and [Rust](https://rustup.rs). In a clone of this repository:

```sh
pip install .
```

```python
import random
import trix

match = trix.Match(seed=7, rules=trix.Rules(doubling=True))
while not match.over:
    match.play(random.choice(match.legal()))
print(match.scores)
```

The same seed always deals the same cards. `match.play("7H")` plays a card by its name, and `match.save()` turns the match into text that `trix.Match.load` can replay.

`match.bot_move()` is what a simple rule-based player would do. It uses only what the player to move may know, and wins about 660 points a match against three players who pick at random.

`match.to_move` says whose turn it is, and `match.view(seat)` is everything one player may know. Never read the turn from a view: it hides when another player is deciding in secret.

## Play thousands of matches at once

```python
import numpy as np
import trix

tables = trix.Tables(10_000, seed=0)
random = np.random.default_rng(0)
while not tables.over.all():
    legal = trix.unpack(tables.legal)
    choice = (legal * random.random(legal.shape)).argmax(axis=1)
    tables.play(choice.astype(np.uint8))
print(tables.scores.mean(axis=0))
```

## Play on a GPU

`trix.jax_engine` is the same game written a second time, in [JAX](https://docs.jax.dev), so that training can keep the whole game on the GPU. Install it with `pip install ".[jax]"`, which runs on the processor. For an Nvidia card, also run `pip install "jax[cuda13]"`.

```python
import jax
from trix.jax_engine import Trix, shuffle

game = Trix()
keys = jax.random.split(jax.random.key(0), 10_000)
start = jax.vmap(lambda key: game.deal(game.new_initial_state(), shuffle(key)))
states = start(keys)
print(jax.vmap(game.legal_actions_mask)(states).shape)
```

Both versions must always agree. They are compared after every move on the same random deals.

## The rules

[RULES.md](RULES.md) has the exact rules, and a switch for each house rule. Please read it once: anything that is not how you play has to be fixed before an AI learns it.

## Where things are

| Folder | What is in it |
| --- | --- |
| `engine` | The rules, in Rust |
| `bots` | The rule-based player, in Rust |
| `table` | The parts of `trix.html`: the page, and the Rust code behind it |
| `bindings`, `python` | The Python package `trix` |
| `python/trix/jax_engine.py` | The second engine, for the GPU |
| `tests` | Tests for the package and the table, and the comparison of both engines |

## Run the tests

```sh
cargo test
pip install ".[test]" && pytest
python tests/cross_check.py 1000000  # both engines on a million deals, a few minutes
```

The last two test the installed package, so install it again after every change.

One test plays whole matches on the table in a real browser and checks every score. It is skipped unless you have [Node](https://nodejs.org) and run this once:

```sh
npm install --no-save playwright
npx playwright install chromium
```

## Change the table

After a change in `table`, `engine` or `bots`, build `trix.html` again:

```sh
rustup target add wasm32-unknown-unknown  # once
python table/build.py
```
