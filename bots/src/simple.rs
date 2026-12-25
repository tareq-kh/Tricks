//! A player that follows simple rules.
//!
//! It counts the cards and gives every legal move a number. Then it plays the move with the
//! highest number. The numbers in this file were tuned under the default rules, by playing single
//! deals against itself.

use trix_engine::cards::{Card, Cards, DECK, KING_OF_HEARTS, bit, each, suit, suit_cards};
use trix_engine::moves::{CHOOSE, DOUBLE, Move, PASS, REDEAL};
use trix_engine::{Contract, View};

/// The move this player makes.
pub fn choose(view: &View, legal: u64) -> Move {
    let best = rate(view, legal).max_by(|(_, a), (_, b)| a.total_cmp(b));
    best.expect("someone has to move").0
}

/// The legal moves and how good each one looks: higher is better. The numbers only compare moves
/// of the same turn.
pub fn rate(view: &View, legal: u64) -> impl Iterator<Item = (Move, f64)> {
    let facts = Facts::new(view);
    each(legal).map(move |mv| {
        let rating = match (mv, view.contract) {
            (PASS, _) => 0.0,
            (REDEAL, _) => 1.0, // new cards can only be better than a hand full of twos
            (DOUBLE..REDEAL, _) => rate_double(view),
            (_, None) => rate_contract(view, Contract::ALL[(mv - CHOOSE) as usize]),
            (_, Some(Contract::Trix)) => rate_layout(view, &facts, mv),
            (_, Some(contract)) => rate_trick(view, &facts, mv, contract),
        };
        (mv, rating)
    })
}

/// What the player works out once per turn.
struct Facts {
    unseen: Cards,
    doubled: Cards,
    /// `none[seat][n]` is the chance that a player holds none of `n` cards of a suit that they
    /// could hold, if the unseen cards are dealt at random.
    none: [[f64; 14]; 4],
}

impl Facts {
    fn new(view: &View) -> Facts {
        let unseen = view.unseen();
        let none = view.hand_sizes.map(|size| {
            let miss = (1.0 - f64::from(size) / count(unseen).max(1.0)).max(0.0);
            let mut none = [1.0; 14];
            (1..14).for_each(|n| none[n] = none[n - 1] * miss);
            none
        });
        Facts { unseen, doubled: view.doubled.iter().fold(0, |all, cards| all | cards), none }
    }
}

/// How many points more than usual the owner of this hand can expect.
fn rate_contract(view: &View, contract: Contract) -> f64 {
    let total = |cards| each(cards).map(|card| worth(view, contract, card)).sum::<f64>();
    total(view.hand) - total(DECK) / 4.0
}

/// What holding a card adds to the owner's points, measured by playing out 14,000 hands.
fn worth(view: &View, contract: Contract, card: Card) -> f64 {
    if (contract, card) == (Contract::King, KING_OF_HEARTS) && !view.rules.doubling {
        return 18.0;
    }
    let special = matches!((contract, suit(card)), (Contract::King, 2) | (Contract::Diamonds, 1));
    #[rustfmt::skip]
    let by_rank = match (contract, special) {
        //                                2   3   4   5   6   7   8   9  10    J    Q    K    A
        (Contract::King, true) =>      [  5,  5,  4,  5,  5,  4,  3,  3,  3,   2,   1,  94,   0],
        (Contract::King, false) =>     [  8,  4, -1, -4, -6, -7, -8, -9, -9, -10, -10, -11, -11],
        (Contract::Queens, _) =>       [  7,  5,  3,  1, -1, -1, -2, -2, -3,  -4,  -2, -12, -14],
        (Contract::Diamonds, true) =>  [ 22, 23, 21, 15, 11,  8,  4,  0, -4,  -7, -10, -12, -12],
        (Contract::Diamonds, false) => [  0, -1, -3, -4, -4, -5, -6, -6, -6,  -6,  -7,  -6,  -7],
        (Contract::Ltoosh, _) =>       [  6,  5,  5,  2,  0, -1, -3, -5, -7,  -9, -11, -12, -13],
        (Contract::Trix, _) =>         [-18, -3,  5,  9, 12, 14, 14, 15, 15,  12,  13,  13,  13],
    };
    by_rank[card as usize / 4].into()
}

/// Doubling K♥ nearly always pays. A queen also needs two lower cards to hide behind, or a suit
/// that soon runs out, so that the queen can be thrown away.
fn rate_double(view: &View) -> f64 {
    let card = view.asked.expect("a double is only legal when asked");
    let lower = view.hand & suit_cards(suit(card)) & below(card);
    let others = (0..4).filter(|&other| other != suit(card));
    let shortest = others.map(|other| (view.hand & suit_cards(other)).count_ones()).min();
    let pays = card == KING_OF_HEARTS || lower.count_ones() >= 2 || shortest <= Some(1);
    if pays { 1.0 } else { -1.0 }
}

/// How to play a trick contract. All but the first are points.
struct Style {
    /// How often someone who could play under a card goes over it all the same.
    over: f64,
    /// Having to lead again after winning a trick.
    lead: f64,
    /// Keeping a card that beats every unseen card of its suit.
    high: f64,
    /// Being one card away from running out of a suit.
    short: f64,
    /// Keeping K♥ or a queen.
    penalty: f64,
    /// Keeping a card that K♥ or a queen could fall under.
    catcher: f64,
}

#[rustfmt::skip]
fn style(contract: Contract) -> Style {
    let [over, lead, high, short, penalty, catcher] = match contract {
        Contract::King =>     [0.0,  3.0, 12.0,  4.0, 70.0, 0.0],
        Contract::Queens =>   [0.25, 4.0,  7.0, 10.0, 12.0, 3.0],
        Contract::Diamonds => [0.4,  3.0,  9.0,  9.0,  0.0, 0.0],
        _ =>                  [0.12, 5.0, 16.0, 27.0,  0.0, 0.0],
    };
    Style { over, lead, high, short, penalty, catcher }
}

/// The trouble that a card would cause later, minus what it probably costs in this trick.
fn rate_trick(view: &View, facts: &Facts, card: Card, contract: Contract) -> f64 {
    let style = style(contract);
    let later = trouble(view, facts, card, contract, &style);
    let led = view.trick.first().map_or(suit(card), |&(_, first)| suit(first));
    let best = view.trick.iter().map(|&(_, other)| other).filter(|&c| suit(c) == led).max();
    if suit(card) != led || best > Some(card) {
        return later; // someone else takes this trick
    }

    // The price of one penalty card, and of the trick itself.
    let (price, trick) = match contract {
        Contract::King => (75.0, 0.0),
        Contract::Queens => (25.0, 0.0),
        Contract::Diamonds => (10.0, 0.0),
        _ => (0.0, 15.0),
    };
    let penalties = contract.penalty_cards();
    let table = penalties & view.trick.iter().fold(bit(card), |all, &(_, other)| all | bit(other));
    let mut cost = trick + price * (count(table) + count(table & facts.doubled));
    let mut wins = 1.0;
    let led = suit_cards(led);
    for next in (1..4 - view.trick.len()).map(|i| (view.seat + i) % 4) {
        let chance = |cards: Cards| {
            1.0 - facts.none[next][(cards & view.could_hold[next]).count_ones() as usize]
        };
        let costs = |cards: Cards| {
            let possible = cards & penalties & view.could_hold[next];
            chance(possible) * if possible & facts.doubled != 0 { 2.0 * price } else { price }
        };
        let (under, over) = (chance(led & below(card)), chance(led & above(card)));
        wins *= 1.0 - over * (1.0 - under + style.over * under);
        cost += costs(led & below(card)) + (1.0 - chance(led)) * costs(!led);
    }
    later - wins * (cost + style.lead)
}

/// What keeping a card would probably cost later.
fn trouble(view: &View, facts: &Facts, card: Card, contract: Contract, style: &Style) -> f64 {
    let own = view.hand & suit_cards(suit(card));
    let out = facts.unseen & suit_cards(suit(card));
    let penalties = contract.penalty_cards();
    let mut points = 0.0;
    if out != 0 {
        let mut beats = count(out & below(card)) / count(out);
        if contract == Contract::King {
            // K♥ often falls, and ends the deal, before a card with lower ones has to be played.
            // Not `powi`, because its last digit depends on the platform.
            each(own & below(card)).for_each(|_| beats *= 0.8);
        }
        points += style.high * beats + style.short / count(own);
    }
    if penalties & bit(card) != 0 {
        points += style.penalty;
    } else if penalties & out & below(card) != 0 {
        points += style.catcher;
    }
    points
}

/// Laying a card is good when this player's other cards can follow it.
fn rate_layout(view: &View, facts: &Facts, card: Card) -> f64 {
    let lower = || opens(view, facts, (suit(card)..card).step_by(4).rev());
    let higher = || opens(view, facts, (card + 4..52).step_by(4));
    match card / 4 {
        0 | 12 => 0.23, // nothing can follow the last card of a suit
        9 => lower() + higher() - 1.34,
        rank if rank < 9 => lower(),
        _ => higher(),
    }
}

/// What it is worth to open the way to these cards, given nearest first.
fn opens(view: &View, facts: &Facts, cards: impl Iterator<Item = Card>) -> f64 {
    let mut points = 0.0;
    let mut urgent = 1.0;
    for card in cards {
        if view.hand & bit(card) != 0 {
            points += urgent;
        } else if facts.unseen & bit(card) != 0 {
            points -= 0.08;
            urgent *= 1.25; // the further away a card is, the sooner its way has to open
        }
    }
    points
}

fn count(cards: Cards) -> f64 {
    cards.count_ones().into()
}

fn below(card: Card) -> Cards {
    bit(card) - 1
}

fn above(card: Card) -> Cards {
    DECK & !(bit(card) | below(card))
}
