# Tricks

The card game Trix (تركس) as a program: first the game itself, then a table to play it with the mouse, and finally an AI that beats people at it.

The game and the table are finished, and there are two computer players. The rule-based player follows simple rules. The search bot thinks ahead and is much stronger. The newest part trains neural networks that learn from their own games, for one night on your own computer.

## Play with the mouse

Download [trix.html](trix.html) and open it in a browser. This one file is the whole table, with nothing to install. It works on a phone too.

Click a card to play it. Cards you may not play are grey. A click on the empty table makes the others hurry. The buttons do the rest:

- **Hint** shows what the strongest player at hand would do and how many points it expects from every choice. **Take back** undoes your last choice.
- **Replay deal** starts the same cards again, **Last trick** shows it once more, and **Show hands** opens all four hands.
- **New match** has the house rules. The same match number always deals the same cards.
- **Save or load** turns the match into text. `trix.Match.load` in Python reads that text too.
- **Settings** has the speed of the others, and who plays each seat: you, trained networks, the search bot or the rule-based player. For the networks, choose the file [network.trix](network.trix), which has learned for two nights, or the one from [your own training](#train-the-networks-overnight).

Before each move, the others think for up to a second. A slow phone gets through fewer deals in that time, but always at least 100.

### Put it online

On [Vercel](https://vercel.com), import this repository as a new project and press Deploy. `vercel.json` has all the settings. The networks in `network.trix` come along and take the other three seats. Everything runs in the browser of whoever plays.

The page online asks whether it may send the matches to you. After every kingdom, the function in `api` then keeps the match in storage on Vercel: the cards, all moves, who sat where, the name if someone gave one, and whether they used **Hint**, **Take back**, **Replay deal** or **Show hands**. For that, create a Blob store for the project once:

```sh
vercel blob create-store games --access public --region fra1 --yes
```

In Vercel's dashboard, **Open** shows the text of a match. Anyone who has the link to it can read it too, so the links contain a long random code. `trix.Match.load` reads every match from there. The page that you open from the disk sends nothing.

If the networks do not arrive, the page says so and offers to try again. The record of a match shows who really played: `players` has the seats, and `network` the version of the networks, or `none` and the error.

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

`trix.jax_engine` is the same game written a second time, in [JAX](https://docs.jax.dev), for programs that keep the whole game on the GPU. Install it with `pip install ".[jax]"`, which runs on the processor. For an Nvidia card, also run `pip install "jax[cuda13]"`.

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
| 500, the most at the table | 68% ± 4 | +253 ± 12 | 14 ms |

The other way round, a rule-based player against three search bots with 200 deals per move wins 11% ± 4 of its matches and loses 177 ± 25 points a match.

## Ask for advice at a real table

`advise` recommends a move from what one player can see: their own cards, the contract and what has been played.

```sh
cargo run --release --bin advise -- network.trix:500 --contract queens --owner left \
    --hand "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS" --played "KC 3C 8C 7C 5D"
```

```
Queens in left's kingdom. Trick 2: left 5D.
Play 9D.

Points you can expect from this deal:
  9D         -24.1  <
  3D         -24.3
  KD         -28.4
```

The first word says who gives the advice: `simple` for the rule-based player, `search:500` for the search bot, or the file of a network, with `:500` if it should think ahead. The seats are `me`, `right`, `across` and `left`, and the player on your right comes after you. `--played` has all cards of this deal in order, yours too. `advise` works out who played what, and says so when something does not fit together.

`--doubled "right QS"` says who doubled what. In Trix, write `pass` in `--played` whenever someone passes. Leave out `--contract` to hear which one to choose, and add `--used "king trix"` if you have already played some. `advise --help` has the rest, such as house rules.

### With a voice assistant

It is easier to talk than to type. An assistant that can write files and run programs can keep the position in a file and tell you the advice. Ask it to read [`ASSISTANT.md`](ASSISTANT.md) and to follow it. Then you only say your cards once and what is played.

The file has one part on each line, and every new card goes to the end:

```
hand 2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C
owner left
contract queens
kept QH
played KC
```

```sh
target/release/advise network.trix:500 game.txt
```

`hand` can stay as it was at the start of the deal. Between your turns, `advise` says who is next, and at the end how many points each player got. Without a file, it reads the same lines from its input.

### From another program

The server follows a whole game for another program on the same computer. It remembers what was played, who is next, whose kingdom it is and the scores, so the program only sends what is new.

```sh
cargo run --release --bin server -- network.trix:500  # the server, on http://127.0.0.1:8000
python server/client.py                               # in a second window: a small program that talks to it
```

| Request | What to send | When |
| --- | --- | --- |
| `POST /new` | `{"hand": "2C 5C JC ...", "owner": "left"}` | At the start of every deal, with your 13 cards |
| `POST /play` | `{"play": "left KC"}` | Whenever something happens |
| `POST /undo` | nothing | To take back the last request |
| `GET /` | nothing | To see where the game is |
| `GET /docs` | nothing | To read the whole documentation, in a browser. `/docs.md` is the same as text |

`owner` is only needed for the first deal, because the server knows whose kingdom comes next. Add `"first": true` if it is the first deal of a match. Someone who starts in the middle of a kingdom adds the contracts that are over: `"used": "king trix"`.

`play` takes one thing or several at once, such as `"me 5C, right 3C, across 8C"`. It can be a card, a contract (`"left queens"`), a doubled card (`"left double QC"`), `"pass"` in Trix or for not doubling your own card, and `"redeal"` when someone gets new cards. Without a player, it is whoever is next.

Doubling is one turn. After the contract, the answer says whether to double your own cards. Then send all doubles together, in any order, and the first cards with them if you like: `"me pass, left double QC, right double QS, left KC"`. Players who do not double can be left out. Without a word about your own card, it counts as not doubled once the first card is played.

Every answer looks like this:

```json
{"next": "me", "play": "5C", "say": "Play the five of clubs.",
 "points": {"5C": -27.5, "7C": -27.6, "JC": -27.9, "2C": -31.0},
 "table": "Queens in left's kingdom. Trick 1: left KC.",
 "hand": ["2C", "3D", "..."], "over": false, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": 0, "left": 0}}
```

[server/README.md](server/README.md) is the documentation for programmers, with a whole deal as an example. The server shows it at `http://127.0.0.1:8000/docs`, so other programmers need nothing else once it runs.

`play` is `null` while someone else is next. Send the same word back when you have played it, or the card that you played instead. If something cannot be right, the answer is `{"error": "me is next, not left"}` with status 400, and nothing has changed.

## Train the networks overnight

On a Linux computer with a C compiler:

```sh
./train.sh  # 10 hours, in the background
```

It fetches Rust into the folder `.tools`, needs no root rights and goes on when you log out. After a stop, the same command goes on from there. `./train.sh 8 second` takes 8 hours and writes to `runs/second`.

The next night can go on from what an earlier one has learned:

```sh
./train.sh 10 third --start runs/second/network.trix
```

The new networks can be larger than the old ones. They play the same at first, and then use the additional room. In the first hour or two, they can lose a few points before they get better. The exams against the first version then show how much better they are than the networks they started from.

It uses all cores of the processor and no graphics card. Most of the time goes into playing the practice deals. The networks are small and need few numbers at a time, so the processor learns from these deals on the side. The more cores it has, the more the networks learn in a night.

`./graphs.py` shows graphs of it in the browser while it goes on. It only reads the log, `runs/night/log.txt`, so it can be started and stopped at any time. Through SSH, it also says how to open the graphs on your own computer. With `--lan`, other devices in your network can open them too.

What counts are the exams, the lines with EXAM in the log: a network sits down with three rule-based players, three search bots, three strangers or three copies of its own first version. If it is as good as they are, it wins 25% of the matches and gets 0 points on average. The points should keep growing.

Strangers are amateurs whose habits are drawn at random, with new ones in every match. The networks never practise against them. So this exam shows how they do against people they have never met.

When the networks start to lose against their first version instead, something is wrong. Then the training stops, and the log says which network was the best.

The graphs also have a link to the table, where the newest networks take the other three seats. There they think ahead like the search bot. They also work out how each of the others plays, like a network or by simple rules, and guess from that what they hold. On any other computer, open `trix.html` and choose the file `network.trix` in the settings.

In the end, `runs/night/network.trix` has the trained networks. This lets them play against any other player:

```sh
target/release/arena runs/night/network.trix search:200 100
target/release/arena runs/night/network.trix:100 search:200 100  # thinks ahead
```

How much could someone win who knows these networks inside out? To find out, train others that only ever play against them:

```sh
./train.sh 3 attack --attack runs/night/network.trix
```

Here, the first version is the network under attack, so the exams against it show what the attackers win. The less that is, the harder it is for anyone to beat three of these networks.

In Python, `trix.Network.load("runs/night/network.trix")` reads it. Give that to `match.bot_move` or `match.expected_points` as `network`. With `deals=100`, it thinks ahead too.

This is how the networks learn:

1. All processor cores play matches. At some turns, every legal move is tried on the real cards, and the deal is played to its end after each one. The points it brings are what the network should have expected. All players still see only what their seats may know.
2. At first, the rule-based player does all the playing, because it is quick.
3. Then the networks play themselves, and learn from their own, better and better play. The one who learns meets opponents who stay the same for a while, and some of them are older. Otherwise all four could go round in circles.
4. In one deal out of five, the opponents are still rule-based players. Networks that only ever meet each other do worse against other kinds of players.

There are six networks: one for each contract, and one that chooses the contract. That one also counts what the contracts that are left are worth. Otherwise it would always take Trix first, the only contract with points to win.

## The rules

[RULES.md](RULES.md) has the exact rules, and a switch for each house rule. Please read it once: anything that is not how you play has to be fixed before an AI learns it.

## Where things are

| Folder | What is in it |
| --- | --- |
| `engine` | The rules, in Rust |
| `bots` | The computer players, their training, the arena and `advise`, in Rust |
| `table` | The parts of `trix.html`: the page, and the Rust code behind it |
| `api` | The function that keeps the matches played online |
| `server` | The local server that follows a game for other programs, in Rust |
| `bindings`, `python` | The Python package `trix` |
| `train.sh` | Starts the training |
| `graphs.py`, `graphs.html` | Graphs of the training, drawn from its log |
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
