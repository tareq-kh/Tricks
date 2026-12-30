# The local API

This server follows a game of Trix for your program and tells it what to play. You send it one player's 13 cards and everything that happens at the table. It answers with who is next and, when it is your player's turn, with the best move.

It remembers the whole match, so you only ever send what is new. It never needs the hands of the other players.

While the server runs, it shows this page itself: at `http://127.0.0.1:8000/docs` in a browser, and at `/docs.md` as plain text for programs.

- [Start the server](#start-the-server)
- [A client in 25 lines](#a-client-in-25-lines)
- [How cards, players and moves are written](#how-cards-players-and-moves-are-written)
- [Requests](#requests)
- [The answer](#the-answer)
- [A deal from start to end](#a-deal-from-start-to-end)
- [Special cases](#special-cases)
- [Errors](#errors)
- [Good to know](#good-to-know)

## Start the server

You need [Rust](https://rustup.rs). In the folder of the repository:

```sh
cargo run --release --bin server -- network.trix:500
```

It listens on `http://127.0.0.1:8000` until you stop it with Ctrl+C. To use another port, add it at the end: `network.trix:500 8123`. The window shows every request and its answer.

The word before the port says who gives the advice:

| Player | What it is | Time per answer |
| --- | --- | --- |
| `network.trix:500` | The trained networks, thinking ahead over 500 imagined deals | about 0.1 seconds, at most 0.5 |
| `network.trix` | The trained networks, answering at once | under a millisecond |
| `search:500` | The rule-based player, thinking ahead | about 15 milliseconds |
| `simple` | The rule-based player, answering at once | under a millisecond |

Fewer deals are quicker, such as `network.trix:100`. The ones that think ahead also say how many points to expect from each move.

To try the server by hand, run `python server/client.py` in a second window.

## A client in 25 lines

This is all that a program has to do. `others()` is yours: it waits until your player has to decide something, the deal is over or there are new cards. Then it returns what the others did in the meantime, such as `["left queens"]` or `["right 3C", "across 8C"]`.

```python
import json
import urllib.error
import urllib.request


def send(path, **data):
    request = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps(data).encode())
    try:
        with urllib.request.urlopen(request) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as error:
        raise ValueError(json.load(error)["error"]) from None


def play_deal(hand, others, **more):
    answer = send("/new", hand=hand, **more)
    while answer["next"]:
        news = []
        if answer["next"] == "me":
            news.append("me " + answer["play"])  # or what your player did instead
        news += others()
        answer = send("/play", play=news)
    return answer
```

The same loop covers the contract, doubling and the cards. Call `play_deal` again with every new hand. For the first deal, call it with `owner="left", first=True`, or whoever owns the first kingdom.

In JavaScript, `send` looks like this:

```js
async function send(path, data = {}) {
  const request = { method: "POST", body: JSON.stringify(data) };
  const response = await fetch("http://127.0.0.1:8000" + path, request);
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}
```

## How cards, players and moves are written

**Cards** are a rank and a suit: `2` to `9`, `T` for ten, `J`, `Q`, `K`, `A`, then `C` for clubs, `D` for diamonds, `H` for hearts and `S` for spades. `QH` is the queen of hearts. The server also reads `10H`, `qh` and `Q♥`, and always answers with `TH` and `QH`.

**Players** are named as your player sees them: `me`, `right`, `across` and `left`. Play goes from `me` to `right`, `across`, `left` and back.

**Moves** are what a player can do:

| Move | When |
| --- | --- |
| `king`, `queens`, `diamonds`, `ltoosh`, `trix` | The owner of the kingdom picks the contract |
| `double KH`, `double QC` | Someone doubles a card, in king and queens |
| `7C` | Someone plays a card |
| `pass` | Someone cannot lay a card in Trix, or your player does not double |
| `redeal` | Someone gets new cards at the start of Trix |

An **event** is a player and a move: `left KC`, `me pass`, `right double QS`. Without a player, it is whoever is next: `KC`. For a doubled card, it is `me`.

## Requests

Send JSON with `POST`. Every request answers with [the same fields](#the-answer).

### `POST /new`: a new deal

| Field | Type | |
| --- | --- | --- |
| `hand` | text or list | Required. Your player's 13 cards: `"2D 2H 3C ..."` or `["2D", "2H", "3C", ...]` |
| `owner` | text | Who picks the contract. Required once. After that, the server knows it |
| `first` | true or false | True for the first deal of a match. The scores start again at 0, and the owner has to be whoever got the seven of hearts. If you choose the first owner in another way, leave it out |
| `used` | text or list | The contracts already played in this kingdom, if the server has not followed them: `"king trix"` |

A `/new` in the middle of a deal replaces that deal. This is also how you correct a wrong hand.

### `POST /play`: something happened

| Field | Type | |
| --- | --- | --- |
| `play` | text or list | Required. One or more events in the order in which they happened: `"left KC"`, `"me 5C, right 3C"` or `["me 5C", "right 3C"]` |

Send as many events at once as you like. The quickest way is one request for each of your player's turns, with their own move and everything after it.

### `POST /undo`: take back the last request

It needs no body. It takes back the last `/new` or `/play` that worked, with all its events. You can repeat it, back to the start.

### `GET /`: where the game is

It changes nothing and returns the last answer again.

### `GET /docs`: this page

`/docs` and `/rules` are pages for a browser: this documentation and the rules of the game. `/docs.md` and `/rules.md` are the same as Markdown.

## The answer

| Field | Type | |
| --- | --- | --- |
| `next` | text or null | Who has to do something now. `null`: the server needs a new hand, because the deal is over or there are new cards |
| `play` | text or null | The best move if `next` is `me`, otherwise `null`. Send it back as `me <play>` once your player has done it |
| `say` | text or null | The same as a sentence: `Play the nine of clubs.` |
| `points` | object | The points to expect from each possible move, the best first. Empty if there is only one, for doubling, and for players that do not think ahead |
| `table` | text | What is on the table, for people and for log files. Its wording can change |
| `hand` | list | The cards your player still holds. Empty after the deal |
| `over` | true or false | Whether the deal is over |
| `owner` | text or null | Whose kingdom it is. After a deal, whose kingdom the next one is in |
| `scores` | object | The points of each player from all finished deals |

`points` counts your player's points in the whole deal. For a contract, it is how much better than the average of the four players they would do. The networks also count the owner's contracts that are left after it, by the end of the kingdom, so these numbers shrink from deal to deal. Compare them only within one answer. Now and then, `play` is not the first one in the list. Then the difference is so small that it may be chance.

## A deal from start to end

The first deal of a match. Your player's 13 cards are dealt, and the player on the left owns the kingdom.

```http
POST /new
{"hand": "2D 2H 3C 5D 5S 6C 8S 9C 9H JC QC KD AC", "owner": "left", "first": true}
```

```json
{"next": "left", "play": null, "say": null,
 "points": {},
 "table": "Left chooses the contract.",
 "hand": ["2D", "2H", "3C", "5D", "5S", "6C", "8S", "9C", "9H", "JC", "QC", "KD", "AC"],
 "over": false, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": 0, "left": 0}}
```

Left picks king. Your player does not hold the king of hearts, so there is nothing to decide about doubling.

```http
POST /play
{"play": "left king"}
```

```json
{"next": "left", "play": null, "say": null,
 "points": {},
 "table": "King in left's kingdom. Left leads trick 1.",
 "hand": ["2D", "2H", "3C", "5D", "5S", "6C", "8S", "9C", "9H", "JC", "QC", "KD", "AC"],
 "over": false, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": 0, "left": 0}}
```

Left doubles the king of hearts and leads the ten of clubs. Now it is your player's turn.

```http
POST /play
{"play": "left double KH, left TC"}
```

```json
{"next": "me", "play": "9C", "say": "Play the nine of clubs.",
 "points": {"9C": -21.9, "6C": -22.5, "AC": -24.0, "JC": -24.6, "QC": -24.6, "3C": -57.9},
 "table": "King in left's kingdom. Trick 1: left TC.",
 "hand": ["2D", "2H", "3C", "5D", "5S", "6C", "8S", "9C", "9H", "JC", "QC", "KD", "AC"],
 "over": false, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": 0, "left": 0}}
```

Your player follows the advice, and the others play on until it is their turn again. Across has won the first trick and leads.

```http
POST /play
{"play": "me 9C, right 5C, across KC, across 8C, left KH"}
```

```json
{"next": "me", "play": "6C", "say": "Play the six of clubs.",
 "points": {"6C": 0.0, "3C": 0.0, "JC": -150.0, "QC": -150.0, "AC": -150.0},
 "table": "King in left's kingdom. Trick 2: across 8C, left KH.",
 "hand": ["2D", "2H", "3C", "5D", "5S", "6C", "8S", "9H", "JC", "QC", "KD", "AC"],
 "over": false, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": 0, "left": 0}}
```

The king of hearts was the only card that counts, so the deal is over after this trick. Across had to take it.

```http
POST /play
{"play": "me 6C, right 4C"}
```

```json
{"next": null, "play": null, "say": null,
 "points": {},
 "table": "This deal is over. Points: me +0, right +0, across -150, left +75.",
 "hand": [],
 "over": true, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": -150, "left": 75}}
```

For the next deal, the hand is enough. The server knows that it is still left's kingdom and that king is gone.

```http
POST /new
{"hand": "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C"}
```

```json
{"next": "left", "play": null, "say": null,
 "points": {},
 "table": "Left chooses the contract.",
 "hand": ["2C", "3D", "4H", "5C", "6S", "7C", "8H", "9D", "TS", "JC", "QH", "KD", "AS"],
 "over": false, "owner": "left",
 "scores": {"me": 0, "right": 0, "across": -150, "left": 75}}
```

When your player owns the kingdom, the answer to `/new` already says which contract to choose. Send it back like any other move: `me diamonds`.

```http
POST /new
{"hand": "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C", "owner": "me"}
```

```json
{"next": "me", "play": "diamonds", "say": "Choose diamonds.",
 "points": {"diamonds": 86.1, "ltoosh": 85.4, "queens": 75.6, "trix": 59.1, "king": 45.3},
 "table": "You choose the contract.",
 "hand": ["2C", "3D", "4H", "5C", "6S", "7C", "8H", "9D", "TS", "JC", "QH", "KD", "AS"],
 "over": false, "owner": "me",
 "scores": {"me": 0, "right": 0, "across": -150, "left": 75}}
```

## Special cases

### Doubling

It is one turn, between the contract and the first card, and only in king and queens.

1. Send the contract. If your player holds the king of hearts or a queen that counts, `next` is `me`, and `play` is `double QH` or `pass`. With several queens, the server asks about one after the other.
2. Send everybody's doubles together, in any order: `me pass, left double QC, right double QS`. The first cards can be in the same request.

Players who do not double can be left out. If your player's own answer is missing, it counts as not doubled once the first card is played.

If your player leads the first trick, send all doubles before you use the advice for the first card. Players after them may still double, and that can change it.

### Trix

Send every pass, also those of the others: `right pass`. The server learns from it what they do not hold. When your player cannot lay a card, `play` is `pass`.

### New cards

A player with a terrible hand may demand new cards when Trix is chosen. If your player can, `play` is `redeal` or `pass`. After a `redeal` by anyone, `next` is `null`. Send the new hand to `/new`, and the owner picks a contract again.

### Your player did something else

Send what they really did. The advice after that takes it into account.

### Starting in the middle

If the server has not seen the kingdom from its start, tell it once which contracts are gone: `{"hand": "...", "owner": "right", "used": "king trix"}`. If it is the middle of a deal, send the 13 cards your player got and then all events so far in one `/play`.

## Errors

If something cannot be right, the status is 400 instead of 200, and the answer has only one field. **Nothing has changed then**, not even by the events before the wrong one.

```http
POST /play
{"play": "right 3C"}
```

```json
{"error": "me is next, not right"}
```

These are the most common ones:

| Error | What it usually means |
| --- | --- |
| `me is next, not left` | An event is missing before this one, or the player is wrong |
| `KC is there twice` | The card was played before, or your player holds it |
| `you never had 5H` | Your player cannot have played this card |
| `you could not play 8H` | Your player has to follow suit |
| `right cannot have 3C, because of what they played before` | That player had no more clubs earlier, so one of the two cards is wrong |
| `right could not lay 9D` | In Trix, this card does not fit yet. Perhaps a card before it is missing |
| `someone who decides after you has doubled: did you?` | Your player's own answer about doubling is missing |
| `you cannot have 7H` | `first` is true and your player is the owner, but the seven of hearts is not in the hand |
| `the hand has 12 cards, not 13` | `/new` needs all 13 cards |
| `this deal is over: send your next 13 cards to /new` | There is an event too many |

The texts are for people and can change. In your program, only check the status.

## Good to know

- **One game at a time.** For a second game, start a second server on another port.
- **Nothing is saved.** When the server stops, the game is gone. To go on, start as described [above](#starting-in-the-middle).
- **Only this computer** can reach it. There is no password.
- **Web pages** cannot read the answers, because the server does not send CORS headers. Call it from a program instead.
- **One request after the other.** Wait for an answer before you send the next request.
- **The same game gets the same advice**, however you split the events into requests.
- **The rules** are the usual ones in [RULES.md](../RULES.md). The server has no switches for house rules yet.
- **The headers** do not matter. The body is JSON in UTF-8.
