# Tricks

The card game Trix (تركس) as a program: first the game itself, then a table to play it with the mouse, and finally an AI that beats people at it.

This is the first part, the game engine. It has no screen yet. Programs play it directly.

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

The same seed always deals the same cards. `match.view(seat)` is everything one player may know, `match.play("7H")` plays a card by its name, and `match.save()` turns the match into text that `trix.Match.load` can replay.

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

`trix.jax_engine` is the same game written a second time, in [JAX](https://docs.jax.dev), so that training can keep the whole game on the GPU. Install it with `pip install ".[jax]"`.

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
| `bindings`, `python` | The Python package `trix` |
| `python/trix/jax_engine.py` | The second engine, for the GPU |
| `tests` | Tests for the package, and the comparison of both engines |

## Run the tests

```sh
cargo test
pip install ".[test]" && pytest
python tests/cross_check.py 1000000  # both engines on a million deals, a few minutes
```
