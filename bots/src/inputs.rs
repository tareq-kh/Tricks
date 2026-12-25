//! What a seat knows, as the inputs of a network.
//!
//! Every input is one bit. Most words are sets of cards, with the same bits as [`Cards`], and the
//! last four hold small numbers. Seats count from the player who decides: 0 is that player, 1 the
//! next one, and so on. Few bits are on at a time, which makes the networks fast.

use trix_engine::cards::{Card, Cards, QUEENS, bit, each, suit, suit_cards};
use trix_engine::moves::PASS;
use trix_engine::{Contract, State, View};

pub type Inputs = [u64; WORDS];

pub const WORDS: usize = CARD_WORDS + 4;

/// The words that are sets of cards. They come first.
const CARD_WORDS: usize = 29;

/// How the 24 ways to swap the suits change the inputs and the moves: where each one goes.
pub struct Swap {
    pub suits: [u8; 4],
    pub inputs: Vec<usize>,
    pub moves: Vec<usize>,
}

/// Who played which cards in this deal, and how.
#[derive(Clone, Copy, Default)]
pub struct History {
    played: [Cards; 4],
    /// The cards that each seat led to a trick.
    led: [Cards; 4],
    /// The cards that each seat played to a trick because it could not follow suit.
    thrown: [Cards; 4],
}

impl History {
    pub fn new(view: &View) -> History {
        let mut history = History::default();
        for trick in view.plays.chunks(4) {
            for (i, &(seat, card)) in trick.iter().enumerate() {
                let first = (i > 0).then_some(trick[0].1);
                history.note(seat, card, view.contract, first);
            }
        }
        history
    }

    /// Notes the card that the seat to move is about to play. Other moves change nothing.
    pub fn add(&mut self, state: &State, card: Card) {
        if card < PASS {
            self.note(state.to_move, card, state.contract, state.trick().first().copied());
        }
    }

    fn note(&mut self, seat: usize, card: Card, contract: Option<Contract>, first: Option<Card>) {
        self.played[seat] |= bit(card);
        match first {
            _ if contract == Some(Contract::Trix) => {}
            None => self.led[seat] |= bit(card),
            Some(first) if suit(first) != suit(card) => self.thrown[seat] |= bit(card),
            Some(_) => {}
        }
    }
}

/// The inputs for the seat to move.
pub fn inputs(view: &View, history: &History, legal: u64) -> Inputs {
    let seats = [0, 1, 2, 3].map(|i| (view.seat + i) % 4);
    let place = |seat: usize| (seat + 4 - view.seat) % 4;
    let unseen = view.unseen();
    let trix = view.contract == Some(Contract::Trix);

    let mut inputs = [0; WORDS];
    let mut words = inputs.iter_mut();
    let mut add = |word: u64| *words.next().expect("there is a place for every word") = word;

    add(view.hand);
    if let Some(card) = view.asked {
        // The card to double or not, and the player's queens that come next.
        add(bit(card));
        add(QUEENS & view.hand & !(2 * bit(card) - 1));
    } else {
        // The cards that may be played, if not all of them. The card that wins the trick so far.
        let cards = legal & (bit(PASS) - 1);
        add(if cards == view.hand { 0 } else { cards });
        let led = view.trick.first().map_or(0, |&(_, card)| suit_cards(suit(card)));
        let trick = view.trick.iter().fold(0, |all, &(_, card)| all | bit(card));
        add((trick & led).checked_ilog2().map_or(0, |best| bit(best as Card)));
    }
    let mut in_trick = [0; 4];
    view.trick.iter().for_each(|&(seat, card)| in_trick[place(seat)] = bit(card));
    in_trick[1..].iter().for_each(|&card| add(card));
    seats.iter().for_each(|&seat| add(history.played[seat]));
    seats[1..].iter().for_each(|&seat| add(history.led[seat]));
    seats[1..].iter().for_each(|&seat| add(history.thrown[seat]));
    seats[1..].iter().for_each(|&seat| add(unseen & !view.could_hold[seat]));
    seats.iter().for_each(|&seat| add(view.doubled[seat]));
    // The player's cards for which each of two numbers is 0, 1 or 2.
    let mut few = [[0; 3]; 2];
    for card in each(if view.contract.is_some() { view.hand } else { 0 }) {
        for (sets, number) in few.iter_mut().zip(around(view, unseen, card)) {
            if let Some(set) = sets.get_mut(number as usize) {
                *set |= bit(card);
            }
        }
    }
    few.iter().flatten().for_each(|&cards| add(cards));

    let four =
        |numbers: [u32; 4]| (0..4).fold(0, |all, i| all | 1 << (14 * i + numbers[i as usize]));
    add(four([0, 1, 2, 3].map(|suit| (view.hand & suit_cards(suit)).count_ones())));
    add(four([0, 1, 2, 3].map(|suit| (unseen & suit_cards(suit)).count_ones())));
    add(if trix { four(seats.map(|seat| view.hand_sizes[seat])) } else { 0 });
    let left = view.hand_sizes.iter().sum::<u32>().div_ceil(4);
    let contract = view.contract.map_or(0, |contract| 1 << contract as u32);
    let small = [
        (4, 1 << place(view.owner)),
        (4, 1 << view.trick.len()),
        (14, 1 << left),
        (5, u64::from(view.used)),
        (5, contract),
    ];
    add(small.iter().rev().fold(0, |all, &(size, bits)| all << size | bits));
    inputs
}

/// Two numbers about one of the player's cards.
///
/// In a trick: how many cards of its suit the others hold above it, and how many below. In Trix:
/// how many cards of others have to be laid before it, and how many own ones wait behind it.
fn around(view: &View, unseen: Cards, card: Card) -> [u32; 2] {
    let cards = suit_cards(suit(card));
    let below = cards & (bit(card) - 1);
    let above = cards & !below & !bit(card);
    let count = |cards: Cards| cards.count_ones();
    if view.contract != Some(Contract::Trix) {
        return [count(unseen & above), count(unseen & below)];
    }
    let jack = 36 + suit(card);
    let up_to_jack = cards & (2 * bit(jack) - 1);
    let from_jack = cards & !(bit(jack) - 1);
    match card.cmp(&jack) {
        std::cmp::Ordering::Less => [count(unseen & above & up_to_jack), count(view.hand & below)],
        std::cmp::Ordering::Equal => [0, count(view.hand & (above | below))],
        std::cmp::Ordering::Greater => {
            [count(unseen & below & from_jack), count(view.hand & above)]
        }
    }
}

/// All 24 ways to swap the suits. A network that sees the same turn in all of them learns faster.
pub fn swaps() -> Vec<Swap> {
    let all = (0..256).map(|n: usize| [0, 2, 4, 6].map(|shift| (n >> shift & 3) as u8));
    let orders = all.filter(|suits| suits.iter().fold(0, |seen, &suit| seen | 1 << suit) == 0b1111);
    orders.map(Swap::new).collect()
}

impl Swap {
    /// The suit `i` turns into `suits[i]`.
    fn new(suits: [u8; 4]) -> Swap {
        let card = |card: usize| card / 4 * 4 + usize::from(suits[card % 4]);
        let mut moves: Vec<usize> = (0..64).collect();
        (0..52).for_each(|i| moves[i] = card(i));
        // Doubling a queen.
        (0..4).for_each(|i| moves[59 + i] = 59 + usize::from(suits[i]));
        let mut inputs: Vec<usize> = (0..WORDS * 64).collect();
        for (i, to) in inputs.iter_mut().enumerate() {
            let (word, bit) = (i / 64, i % 64);
            if word < CARD_WORDS && bit < 52 {
                *to = word * 64 + card(bit);
            } else if (CARD_WORDS..CARD_WORDS + 2).contains(&word) && bit < 56 {
                // How many cards of each suit.
                *to = word * 64 + usize::from(suits[bit / 14]) * 14 + bit % 14;
            }
        }
        Swap { suits, inputs, moves }
    }
}
