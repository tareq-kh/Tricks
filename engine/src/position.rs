use crate::cards::{self, Card, Cards, DECK, SEVEN_OF_HEARTS, TWOS, bit, each, suit};
use crate::moves::{self, CHOOSE, Move, PASS};
use crate::rules::{Contract, Rules};
use crate::state::{Phase, State, layable};
use crate::view::View;

const SEATS: [&str; 4] = ["you", "right", "across", "left"];

/// A deal as one player sees it at a real table.
///
/// That player is seat 0. The one on the right is seat 1 and comes next.
#[derive(Clone, Debug, Default)]
pub struct Position {
    pub rules: Rules,
    /// Whether this is the first deal of the match, whose owner had to show 7♥.
    pub first: bool,
    /// The owner of the kingdom.
    pub owner: usize,
    /// The contracts already played in this kingdom, one bit each.
    pub used: u8,
    /// None if the player has to choose one now.
    pub contract: Option<Contract>,
    /// The cards the player still holds, or all 13 that they got.
    pub hand: Cards,
    /// The cards each seat has doubled.
    pub doubled: [Cards; 4],
    /// Cards the player decided not to double. A 2 means that they did not demand new cards.
    pub kept: Cards,
    /// The cards played in this deal and the passes in Trix, in order.
    pub moves: Vec<Move>,
}

impl Position {
    /// What the player knows and their legal moves. There are none when someone else is next or the
    /// deal is over.
    ///
    /// The error says what does not fit together.
    pub fn view(&self) -> Result<(View, u64), String> {
        if self.moves.iter().any(|&mv| mv > PASS) {
            return Err("only cards and passes are played".into());
        }
        let moves = self.who_moved();
        let mut state = self.start(self.hands(&moves)?)?;
        let Some(contract) = self.contract else {
            if !moves.is_empty() || self.doubled != [0; 4] {
                return Err("the contract is missing".into());
            }
            return Ok(seen(&state, &[]));
        };
        state.play(CHOOSE + contract as Move).map_err(|error| error.to_string())?;
        if self.decide(&mut state)? {
            return Ok(seen(&state, &[]));
        }

        let mut plays = Vec::new();
        for (seat, mv) in moves {
            check(&state, seat, mv)?;
            state.apply(mv);
            if mv < PASS {
                plays.push((seat, mv));
            }
        }
        if !has_room(&state) {
            return Err(
                "nobody can hold the missing cards: too many players are out of a suit".into()
            );
        }
        Ok(seen(&state, &plays))
    }

    /// Who made each move.
    fn who_moved(&self) -> Vec<(usize, Move)> {
        let mut seat = self.owner;
        let mut moves: Vec<(usize, Move)> = Vec::new();
        for &mv in &self.moves {
            moves.push((seat, mv));
            let laid = |seat| moves.iter().filter(|&&(s, mv)| s == seat && mv < PASS).count();
            seat = if self.contract == Some(Contract::Trix) {
                (1..4).map(|i| (seat + i) % 4).find(|&seat| laid(seat) < 13).unwrap_or(seat)
            } else if moves.len().is_multiple_of(4) {
                let trick = &moves[moves.len() - 4..];
                let follows = trick.iter().filter(|(_, card)| suit(*card) == suit(trick[0].1));
                follows.max_by_key(|(_, card)| card).expect("the first card is there").0
            } else {
                (seat + 1) % 4
            };
        }
        moves
    }

    /// Hands to start with. What nobody has seen yet is anywhere: a [`View`] does not depend on it.
    fn hands(&self, moves: &[(usize, Move)]) -> Result<[Cards; 4], String> {
        let mut hands = [self.hand, 0, 0, 0];
        let own = moves.iter().filter(|&&(seat, mv)| seat == 0 && mv < PASS);
        if self.hand.count_ones() == 13 {
            for &(_, card) in own {
                if hands[0] & bit(card) == 0 {
                    return Err(format!("you never had {}", cards::name(card)));
                }
                hands[0] &= !bit(card);
            }
        }
        let mut seen = hands[0];
        for &(seat, card) in moves.iter().filter(|(_, mv)| *mv < PASS) {
            if seen & bit(card) != 0 {
                return Err(format!("{} is there twice", cards::name(card)));
            }
            seen |= bit(card);
            hands[seat] |= bit(card);
        }
        let mut shown = self.doubled;
        if self.first {
            shown[self.owner] |= bit(SEVEN_OF_HEARTS);
        }
        for seat in 0..4 {
            for card in each(shown[seat] & !hands[seat]) {
                if seat == 0 || seen & bit(card) != 0 {
                    return Err(format!("{} cannot have {}", SEATS[seat], cards::name(card)));
                }
                seen |= bit(card);
                hands[seat] |= bit(card);
            }
        }
        if hands[0].count_ones() != 13 {
            let count = hands[0].count_ones();
            return Err(format!("your hand and the cards you played are {count} cards, not 13"));
        }
        let mut rest = each(DECK & !seen);
        for (seat, hand) in hands.iter_mut().enumerate() {
            if hand.count_ones() > 13 {
                return Err(format!("{} has more than 13 cards", SEATS[seat]));
            }
            let missing = 13 - hand.count_ones() as usize;
            rest.by_ref().take(missing).for_each(|card| *hand |= bit(card));
        }
        Ok(hands)
    }

    fn start(&self, hands: [Cards; 4]) -> Result<State, String> {
        let mut state = State::new(self.rules);
        if self.used >= 0b11111 {
            return Err("all five contracts of this kingdom are played".into());
        }
        if self.first && self.used != 0 {
            return Err("in the first deal, no contract has been played yet".into());
        }
        // Which kingdom it is makes no difference, except that the first deal is special.
        state.deal = if self.first { 0 } else { 5 + self.used.count_ones() as u8 };
        state.owner = self.owner;
        state.used = self.used;
        state.deal(hands).map_err(|error| error.to_string())?;
        Ok(state)
    }

    /// Goes through the questions about new cards and doubling. True if the player has to answer
    /// one now.
    fn decide(&self, state: &mut State) -> Result<bool, String> {
        while matches!(state.phase, Phase::Redeal | Phase::Double) {
            let seat = state.to_move;
            let (cards, yes) = match state.asked() {
                Some(card) => (bit(card), moves::double(card)),
                None => (TWOS, PASS),
            };
            if self.doubled[seat] & cards != 0 {
                state.apply(yes);
            } else if seat == 0 && self.moves.is_empty() && self.kept & cards == 0 {
                if (1..4).any(|seat| self.doubled[seat] != state.doubled[seat]) {
                    return Err("someone who decides after you has doubled: did you?".into());
                }
                return Ok(true);
            } else {
                state.apply(PASS);
            }
        }
        if self.doubled != state.doubled {
            return Err("a card is doubled that cannot be doubled here".into());
        }
        Ok(false)
    }
}

/// What the player at seat 0 knows, and what they can do now.
fn seen(state: &State, plays: &[(usize, Card)]) -> (View, u64) {
    (View::new(state, 0, plays), if state.to_move == 0 { state.legal() } else { 0 })
}

/// Whether this seat can have made this move, as far as the player can tell.
fn check(state: &State, seat: usize, mv: Move) -> Result<(), String> {
    let (who, name) = (SEATS[seat], moves::name(mv));
    let excluded = |card: Card| state.excluded[seat] & bit(card) != 0;
    match state.phase {
        Phase::Tricks | Phase::Layout if seat == 0 => {
            let legal = state.legal() >> mv & 1 != 0;
            legal.then_some(()).ok_or(format!("you could not play {name}"))
        }
        Phase::Tricks if mv >= PASS => Err("nobody passes in this contract".into()),
        Phase::Layout if mv < PASS && layable(state.played()) & bit(mv) == 0 => {
            Err(format!("{who} could not lay {name}"))
        }
        Phase::Tricks | Phase::Layout if mv < PASS && excluded(mv) => {
            Err(format!("{who} cannot have {name}, because of what they played before"))
        }
        Phase::Tricks | Phase::Layout => Ok(()),
        _ => Err(format!("the deal is over before {name}")),
    }
}

/// Whether the hidden cards can be split so that they fit what the others have shown.
fn has_room(state: &State) -> bool {
    let unseen = state.hands[1] | state.hands[2] | state.hands[3];
    (1..8).all(|group: usize| {
        let seats = (1..4).filter(|seat| group >> (seat - 1) & 1 != 0);
        let (cards, room) = seats.fold((0, 0), |(cards, room), seat| {
            (cards | unseen & !state.excluded[seat], room + state.hands[seat].count_ones())
        });
        cards.count_ones() >= room
    })
}
