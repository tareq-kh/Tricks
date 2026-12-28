use std::fmt;

use crate::cards::{
    Card, Cards, DECK, HEARTS, JACKS, SEVEN_OF_HEARTS, TWOS, bit, each, suit, suit_cards,
};
use crate::moves::{self, CHOOSE, Move, PASS, REDEAL};
use crate::rules::{Contract, Rules};

/// Deals in a match: four kingdoms of five.
pub const DEALS: u8 = 20;

const TRIX_POINTS: [i32; 4] = [200, 150, 100, 50];

/// What the game is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    /// New cards, through [`State::deal`].
    Deal,
    /// The owner to choose a contract.
    Choose,
    /// A player with a terrible hand to demand new cards or not. Only that player knows.
    Redeal,
    /// A player to double one of their cards or not. Only that player knows.
    Double,
    /// A card in one of the four trick contracts.
    Tricks,
    /// A card or a pass in Trix.
    Layout,
    /// Nothing: all 20 deals are done.
    Over,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::Deal => "deal",
            Phase::Choose => "choose",
            Phase::Redeal => "redeal",
            Phase::Double => "double",
            Phase::Tricks => "tricks",
            Phase::Layout => "layout",
            Phase::Over => "over",
        }
    }
}

/// Why something was refused. The game is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// This move is not legal now.
    Illegal(Move),
    /// The game is not waiting for cards.
    NotDealing,
    /// The hands are not a full deck split into four times 13.
    BadDeal,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Illegal(mv) if *mv < 64 => write!(f, "{} is not legal now", moves::name(*mv)),
            Error::Illegal(mv) => write!(f, "there is no move {mv}"),
            Error::NotDealing => write!(f, "the game is not waiting for cards"),
            Error::BadDeal => write!(f, "the hands must split the 52 cards into four times 13"),
        }
    }
}

impl std::error::Error for Error {}

/// A match at one moment, with every card visible.
///
/// Seats are numbered 0 to 3 in playing order. When a deal ends, `points`, `contract` and the
/// other fields about it stay as they were until new cards arrive; only the hands are emptied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub rules: Rules,
    pub phase: Phase,
    /// The seat to move. It means nothing in [`Phase::Deal`] and [`Phase::Over`].
    pub to_move: usize,
    /// How many deals are finished.
    pub deal: u8,
    /// How often the current deal has been thrown in.
    pub redeals: u32,
    /// The owner of the kingdom.
    pub owner: usize,
    /// The contracts already played in this kingdom, one bit each.
    pub used: u8,
    /// Points from finished deals.
    pub scores: [i32; 4],

    pub contract: Option<Contract>,
    pub hands: [Cards; 4],
    /// Points from the current deal.
    pub points: [i32; 4],
    /// Cards that everyone knows a seat does not hold, because of what happened at the table.
    pub excluded: [Cards; 4],
    /// The cards each seat has doubled.
    pub doubled: [Cards; 4],
    /// The cards each seat has won in tricks.
    pub captured: [Cards; 4],
    /// Cards that may be doubled and whose holders have not decided yet.
    pub undecided: Cards,
    /// Who led the current trick.
    pub leader: usize,
    pub(crate) trick: [Card; 4],
    pub(crate) trick_len: usize,
    /// How many players have run out of cards in Trix.
    pub(crate) out: usize,
}

impl State {
    /// A new match, waiting for its first cards.
    pub fn new(rules: Rules) -> State {
        State {
            rules,
            phase: Phase::Deal,
            to_move: 0,
            deal: 0,
            redeals: 0,
            owner: 0,
            used: 0,
            scores: [0; 4],
            contract: None,
            hands: [0; 4],
            points: [0; 4],
            excluded: [0; 4],
            doubled: [0; 4],
            captured: [0; 4],
            undecided: 0,
            leader: 0,
            trick: [0; 4],
            trick_len: 0,
            out: 0,
        }
    }

    /// The cards on the table in the current trick. The first is the leader's.
    pub fn trick(&self) -> &[Card] {
        &self.trick[..self.trick_len]
    }

    /// The cards played so far in this deal.
    pub fn played(&self) -> Cards {
        DECK & !(self.hands[0] | self.hands[1] | self.hands[2] | self.hands[3])
    }

    /// The card that the seat to move may double now.
    pub fn asked(&self) -> Option<Card> {
        let mine = self.hands[self.to_move] & self.undecided;
        (self.phase == Phase::Double).then(|| mine.trailing_zeros() as Card)
    }

    /// The legal moves, one bit each. None while the game waits for cards or is over.
    pub fn legal(&self) -> u64 {
        match self.phase {
            Phase::Deal | Phase::Over => 0,
            Phase::Choose => match self.rules.contract_order {
                Some(order) => 1 << (CHOOSE + order[self.used.count_ones() as usize] as Move),
                None => u64::from(!self.used & 0b11111) << CHOOSE,
            },
            Phase::Redeal => 1 << PASS | 1 << REDEAL,
            Phase::Double => {
                let card = self.asked().expect("someone is asked in this phase");
                1 << PASS | 1 << moves::double(card)
            }
            Phase::Tricks => self.trick_cards(),
            Phase::Layout => match self.hands[self.to_move] & layable(self.played()) {
                0 => 1 << PASS,
                cards => cards,
            },
        }
    }

    /// The cards the seat to move may play to the current trick.
    fn trick_cards(&self) -> Cards {
        let hand = self.hands[self.to_move];
        let others = hand & !HEARTS;
        if self.trick_len == 0 {
            let hearts_barred = self.hearts_barred() && others != 0;
            return if hearts_barred { others } else { hand };
        }
        let follow = hand & suit_cards(suit(self.trick[0]));
        let penalty = hand & self.penalty_cards();
        if follow != 0 {
            follow
        } else if self.rules.forced_discard && penalty != 0 {
            penalty
        } else {
            hand
        }
    }

    fn hearts_barred(&self) -> bool {
        self.contract == Some(Contract::King) && !self.rules.free_heart_leads
    }

    fn penalty_cards(&self) -> Cards {
        self.contract.map_or(0, Contract::penalty_cards)
    }

    /// Starts the next deal with these hands.
    pub fn deal(&mut self, hands: [Cards; 4]) -> Result<(), Error> {
        if self.phase != Phase::Deal {
            return Err(Error::NotDealing);
        }
        let all = hands.iter().fold(0, |all, hand| all | hand);
        if all != DECK || hands.iter().any(|hand| hand.count_ones() != 13) {
            return Err(Error::BadDeal);
        }
        self.hands = hands;
        self.contract = None;
        self.points = [0; 4];
        self.excluded = [0; 4];
        self.doubled = [0; 4];
        self.captured = [0; 4];
        self.undecided = 0;
        self.trick_len = 0;
        self.out = 0;
        if self.deal == 0 && self.redeals == 0 {
            let holds = |seat: &usize| hands[*seat] & bit(SEVEN_OF_HEARTS) != 0;
            self.owner = (0..4).find(holds).expect("the deck is complete");
            self.show(self.owner, SEVEN_OF_HEARTS);
        }
        self.phase = Phase::Choose;
        self.to_move = self.owner;
        Ok(())
    }

    /// Plays a move for the seat to move.
    pub fn play(&mut self, mv: Move) -> Result<(), Error> {
        if mv >= 64 || self.legal() >> mv & 1 == 0 {
            return Err(Error::Illegal(mv));
        }
        self.apply(mv);
        Ok(())
    }

    /// Plays a move that has been checked.
    pub(crate) fn apply(&mut self, mv: Move) {
        match self.phase {
            Phase::Choose => self.choose(Contract::ALL[(mv - CHOOSE) as usize]),
            Phase::Redeal if mv == REDEAL => {
                self.hands = [0; 4];
                self.contract = None;
                self.redeals += 1;
                self.phase = Phase::Deal;
            }
            Phase::Redeal => self.start_play(),
            Phase::Double => self.decide_double(mv != PASS),
            Phase::Tricks => self.play_to_trick(mv),
            Phase::Layout if mv == PASS => {
                self.excluded[self.to_move] |= layable(self.played());
                self.to_move = self.next_with_cards();
            }
            Phase::Layout => self.lay(mv),
            Phase::Deal | Phase::Over => unreachable!("no move is legal here"),
        }
    }

    fn choose(&mut self, contract: Contract) {
        self.contract = Some(contract);
        if contract == Contract::Trix
            && self.rules.redeal
            && let Some(seat) = (0..4).find(|&seat| is_terrible(self.hands[seat]))
        {
            self.phase = Phase::Redeal;
            self.to_move = seat;
            return;
        }
        if self.rules.doubling {
            self.undecided = contract.doubling_cards();
        }
        self.ask_about_doubling();
    }

    /// Asks the next player who may double, from the owner on. When none is left, play starts.
    fn ask_about_doubling(&mut self) {
        let mut seats = (0..4).map(|i| (self.owner + i) % 4);
        match seats.find(|&seat| self.hands[seat] & self.undecided != 0) {
            Some(seat) => {
                self.phase = Phase::Double;
                self.to_move = seat;
            }
            None => self.start_play(),
        }
    }

    fn decide_double(&mut self, yes: bool) {
        let seat = self.to_move;
        let card = self.asked().expect("someone is asked in this phase");
        self.undecided &= !bit(card);
        if yes {
            self.doubled[seat] |= bit(card);
            self.show(seat, card);
        }
        self.ask_about_doubling();
    }

    /// Everyone learns that this seat holds this card.
    fn show(&mut self, seat: usize, card: Card) {
        for other in (0..4).filter(|&other| other != seat) {
            self.excluded[other] |= bit(card);
        }
    }

    fn start_play(&mut self) {
        self.phase = match self.contract {
            Some(Contract::Trix) => Phase::Layout,
            _ => Phase::Tricks,
        };
        self.leader = self.owner;
        self.to_move = self.owner;
    }

    fn play_to_trick(&mut self, card: Card) {
        let seat = self.to_move;
        if self.trick_len == 0 {
            if self.hearts_barred() && suit_cards(suit(card)) == HEARTS {
                self.excluded[seat] |= DECK & !HEARTS;
            }
        } else if suit(card) != suit(self.trick[0]) {
            self.excluded[seat] |= suit_cards(suit(self.trick[0]));
            if self.rules.forced_discard && bit(card) & self.penalty_cards() == 0 {
                self.excluded[seat] |= self.penalty_cards();
            }
        }
        self.hands[seat] &= !bit(card);
        self.trick[self.trick_len] = card;
        self.trick_len += 1;
        if self.trick_len < 4 {
            self.to_move = (seat + 1) % 4;
        } else {
            self.finish_trick();
        }
    }

    fn finish_trick(&mut self) {
        // Within a suit, a higher card has a higher number.
        let led = suit(self.trick[0]);
        let best = (0..4)
            .filter(|&i| suit(self.trick[i]) == led)
            .max_by_key(|&i| self.trick[i])
            .expect("the card led is of the suit led");
        let taker = (self.leader + best) % 4;
        let cards = self.trick.iter().fold(0, |cards, &card| cards | bit(card));
        self.captured[taker] |= cards;

        let (diamond, trick) = if self.rules.swapped_points { (15, 10) } else { (10, 15) };
        let penalties = cards & self.penalty_cards();
        match self.contract.expect("a trick has a contract") {
            Contract::King => each(penalties).for_each(|card| self.charge(taker, card, 75)),
            Contract::Queens => each(penalties).for_each(|card| self.charge(taker, card, 25)),
            Contract::Diamonds => self.points[taker] -= diamond * penalties.count_ones() as i32,
            Contract::Ltoosh => self.points[taker] -= trick,
            Contract::Trix => unreachable!("Trix has no tricks"),
        }

        let costly = self.penalty_cards();
        let taken = self.captured.iter().fold(0, |taken, cards| taken | cards);
        let decided = costly != 0 && taken & costly == costly && self.rules.stop_early;
        if decided || self.played() == DECK {
            self.finish_deal();
        } else {
            self.trick_len = 0;
            self.leader = taker;
            self.to_move = taker;
        }
    }

    /// Scores K♥ or a queen from the trick just finished.
    fn charge(&mut self, taker: usize, card: Card, value: i32) {
        let place = self.trick.iter().position(|&c| c == card).expect("it is in the trick");
        let holder = (self.leader + place) % 4;
        let own = holder == taker;
        let doubled = self.doubled[holder] & bit(card) != 0;
        if !doubled || (own && !self.rules.own_double_pays_leader) {
            self.points[taker] -= value;
        } else {
            self.points[taker] -= 2 * value;
            self.points[if own { self.leader } else { holder }] += value;
        }
    }

    fn lay(&mut self, card: Card) {
        let seat = self.to_move;
        self.hands[seat] &= !bit(card);
        if self.hands[seat] == 0 {
            self.points[seat] = TRIX_POINTS[self.out];
            self.out += 1;
        }
        self.to_move = self.next_with_cards();
        if self.out == 3 {
            self.points[self.to_move] = TRIX_POINTS[3];
            self.finish_deal();
        }
    }

    /// The next seat that still holds cards.
    fn next_with_cards(&self) -> usize {
        (1..=4)
            .map(|i| (self.to_move + i) % 4)
            .find(|&seat| self.hands[seat] != 0)
            .expect("Trix ends before everyone is out")
    }

    fn finish_deal(&mut self) {
        for seat in 0..4 {
            self.scores[seat] += self.points[seat];
        }
        self.hands = [0; 4];
        self.used |= 1 << self.contract.expect("a finished deal has a contract") as u8;
        self.deal += 1;
        self.redeals = 0;
        self.phase = if self.deal == DEALS { Phase::Over } else { Phase::Deal };
        if self.deal.is_multiple_of(5) && self.deal < DEALS {
            self.owner = (self.owner + 1) % 4;
            self.used = 0;
        }
    }
}

/// The cards that can be laid in Trix when these are on the table: any jack, and the neighbours
/// of a laid card. One rank up or down in the same suit is four bits away.
pub(crate) fn layable(laid: Cards) -> Cards {
    (JACKS | laid << 4 | laid >> 4) & DECK & !laid
}

/// Four 2s, or three 2s and the 3 of the fourth suit.
fn is_terrible(hand: Cards) -> bool {
    let missing = TWOS & !hand;
    missing == 0 || (missing.count_ones() == 1 && hand & missing << 4 != 0)
}
