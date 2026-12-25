# The rules this engine plays

Each player plays alone, doubling is allowed, and contracts can be picked in any order.
Everything else follows [Pagat's Trix page](https://www.pagat.com/compendium/trex.html).
Playing in partnerships and Trix Complex are not built yet.

If something here is not how you play, it is a switch or a small fix, but it has to be right before any training.

## The match

- Four players, each alone, get 13 cards each. Play runs counter-clockwise, so the player on your right comes after you.
- A match is four kingdoms of five deals, 20 deals in all.
- Whoever holds 7♥ in the first deal owns the first kingdom. Each later kingdom belongs to the player on the last owner's right.
- In every deal the owner sees their hand, picks a contract they have not used in their kingdom yet, and plays first.
- After 20 deals, each player wins or loses as many points as their final score. If only first place counts where you play, that has to be settled before the AI trains, because it would play differently.

## The contracts

| Contract | Points |
| --- | --- |
| King of Hearts (شيخ الكبة) | −75 for taking K♥ |
| Queens (بنات) | −25 for each queen taken |
| Diamonds (ديناري) | −10 for each diamond taken |
| Ltoosh (لطوش) | −15 for each trick taken |
| Trix (تركس) | +200, +150, +100 and +50, in the order players run out of cards |

Every kingdom sums to zero, so every match does too.

**In the first four**, you follow suit if you can and play anything if you cannot. The highest card of the suit led wins the trick, and the winner leads the next one. In King of Hearts you may lead a heart only if you hold nothing else.

**In Trix**, you lay one card per turn if you can: any jack, or a card one above or below a card already laid in its suit. You pass only when you have nothing to lay.

## Doubling

Before the first card, the holder of K♥ (in King of Hearts) or of any queen (in Queens) may show that card to double it.

| What happens to the doubled card | K♥ | Each queen |
| --- | --- | --- |
| Another player takes it | taker −150, holder +75 | taker −50, holder +25 |
| Its holder wins it on a trick someone else led | holder −150, leader +75 | holder −50, leader +25 |
| Its holder leads it and it wins | holder −75 | holder −25 |

## New cards in Trix

When Trix is chosen, a player holding all four 2s, or three 2s and the 3 of the fourth suit, may demand new cards. The deal is thrown in, and the owner looks at the new hand and picks again from the same contracts, Trix included. In a random deal, someone holds such a hand about one time in 22.

## Switches

| Switch | Default | What it does when changed |
| --- | --- | --- |
| `doubling` | on | Off: no card can be doubled |
| `contract_order` | any order | A fixed order, the same in every kingdom |
| `free_heart_leads` | off | On: hearts may be led at any time in King of Hearts |
| `forced_discard` | off | On: if you cannot follow suit you must throw a penalty card when you hold one |
| `own_double_pays_leader` | on | Off: winning your own doubled card costs only the normal penalty |
| `swapped_points` | off | On: diamonds cost 15 each and tricks 10 each |
| `redeal` | on | Off: nobody can demand new cards in Trix |
| `stop_early` | on | Off: every trick is played out, even when no points are left |

## What the source leaves open

Pagat does not settle these points. This is how the engine plays them.

1. **Who decides about doubling first?** The owner, then counter-clockwise, once around. A double is seen by everyone as soon as it is made, so later players know about it.
2. **What do others learn when you decline?** Nothing. Declining to double, or to demand new cards, is never shown.
3. **When does a deal end?** As soon as no points are left to win: when K♥, the last queen or the last diamond is taken, or when three players are out in Trix. This cannot change any score.
4. **What does the first deal give away?** Everyone knows its owner holds 7♥, until it is played or the cards are thrown in.
5. **Who plays first in the very first deal?** The owner, as in every other deal, no matter who dealt the cards.
6. **What if the very first deal is thrown in?** The kingdom stays with its owner, whoever gets 7♥ in the new cards.
