# Tricks

The card game Trix (تركس) as a program: first the game itself, then a table to play it with the mouse, and finally an AI that beats people at it.

The game and the table are finished, and there are two computer players. The rule-based player follows simple rules. The search bot thinks ahead and is much stronger. Next comes an AI that learns by playing against itself.

## Play with the mouse

Download [trix.html](trix.html) and open it in a browser. This one file is the whole table, with nothing to install. It works on a phone too.

Click a card to play it. Cards you may not play are grey. A click on the empty table makes the others hurry. The buttons do the rest:

- **Hint** shows what the search bot would do and how many points it expects from every choice. **Take back** undoes your last choice.
- **Replay deal** starts the same cards again, **Last trick** shows it once more, and **Show hands** opens all four hands.
- **New match** has the house rules. The same match number always deals the same cards.
- **Save or load** turns the match into text. `trix.Match.load` in Python reads that text too.
- **Settings** has the speed of the others, and who plays each seat: you, the search bot or the rule-based player.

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

`match.bot_move()` is what the rule-based player would do, and `match.bot_move(deals=200)` is what the search bot would do. `match.expected_points(deals=200)` has the points that the search bot expects from every legal move. Both players use only what the player to move may know.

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

## How the search bot works

It never looks at hidden cards. In every turn it does this a few hundred times:

1. It deals the cards it cannot see. They have to fit everything it knows, such as who could not follow a suit. Deals that explain what the others did come up more often: their contracts, their doubles and every card they played.
2. It plays this deal to the end once for each of its moves, with the rule-based player in all four seats.

Then it makes the move that brought the most points on average.

`arena` measures how strong a player is. One player sits down with three of another kind and plays every match from all four seats, so that good and bad cards even out:

```sh
cargo run --release --bin arena -- search:200 simple 100
```

This is how the search bot does against three rule-based players, over 100 matches. An equal player would win 25% of them and 0 points. The true values lie within the ± margins 19 times out of 20.

| Deals per move | Matches won | Points a match | Time per move |
| ---: | ---: | ---: | ---: |
| 100 | 59% ± 4 | +214 ± 14 | 3 ms |
| 200 | 62% ± 4 | +237 ± 13 | 6 ms |
| 500, as on the table | 68% ± 4 | +253 ± 12 | 14 ms |

The other way round, a rule-based player against three search bots with 200 deals per move wins 11% ± 4 of its matches and loses 177 ± 25 points a match.

## The rules

[RULES.md](RULES.md) has the exact rules, and a switch for each house rule. Please read it once: anything that is not how you play has to be fixed before an AI learns it.

## Where things are

| Folder | What is in it |
| --- | --- |
| `engine` | The rules, in Rust |
| `bots` | The two computer players and the arena, in Rust |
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
