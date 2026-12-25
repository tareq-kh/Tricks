use crate::cards::{Card, Cards};
use crate::rules::{Contract, Rules};
use crate::state::{Phase, State};

/// Everything one player may know, and nothing else.
///
/// While another player decides about doubling or new cards, `phase` and `to_move` say that the
/// owner is about to play, because who is being asked is a secret. Only [`State::to_move`] says
/// whose turn it really is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub seat: usize,
    pub rules: Rules,
    pub phase: Phase,
    pub to_move: usize,
    /// The card this player may double now.
    pub asked: Option<Card>,
    pub deal: u8,
    pub owner: usize,
    pub used: u8,
    pub contract: Option<Contract>,
    pub scores: [i32; 4],
    pub points: [i32; 4],
    pub hand: Cards,
    pub hand_sizes: [u32; 4],
    /// The cards played in this deal, in order, with who played them.
    pub plays: Vec<(usize, Card)>,
    /// The cards in the current trick, in order, with who played them.
    pub trick: Vec<(usize, Card)>,
    pub captured: [Cards; 4],
    pub doubled: [Cards; 4],
    /// The cards each player could still hold.
    pub could_hold: [Cards; 4],
}

impl View {
    pub(crate) fn new(state: &State, seat: usize, plays: &[(usize, Card)]) -> View {
        let secret = matches!(state.phase, Phase::Redeal | Phase::Double) && state.to_move != seat;
        let (phase, to_move) = match state.contract {
            Some(Contract::Trix) if secret => (Phase::Layout, state.owner),
            _ if secret => (Phase::Tricks, state.owner),
            _ => (state.phase, state.to_move),
        };
        let trick = state.trick().iter().enumerate();
        View {
            seat,
            rules: state.rules,
            phase,
            to_move,
            asked: state.asked().filter(|_| !secret),
            deal: state.deal,
            owner: state.owner,
            used: state.used,
            contract: state.contract,
            scores: state.scores,
            points: state.points,
            hand: state.hands[seat],
            hand_sizes: state.hands.map(Cards::count_ones),
            plays: plays.to_vec(),
            trick: trick.map(|(i, &card)| ((state.leader + i) % 4, card)).collect(),
            captured: state.captured,
            doubled: state.doubled,
            could_hold: state.could_hold(seat),
        }
    }
}

impl State {
    /// The cards each player could hold, as far as `seat` can tell.
    ///
    /// This is exact: a card is listed for a player if and only if some split of the unseen cards
    /// puts it there and fits everything that has happened in this deal.
    pub fn could_hold(&self, seat: usize) -> [Cards; 4] {
        let unseen: Cards = (0..4).filter(|&s| s != seat).map(|s| self.hands[s]).sum();
        let allowed = |s: usize| if s == seat { 0 } else { unseen & !self.excluded[s] };
        let mut could: [Cards; 4] = std::array::from_fn(allowed);
        could[seat] = self.hands[seat];

        // Count: when a group of players has room for exactly the cards that nobody outside the
        // group could hold, those cards fill their hands and they hold nothing else.
        for group in 1..16u32 {
            let inside = |s: &usize| group >> s & 1 == 1;
            if inside(&seat) {
                continue;
            }
            let room: u32 = (0..4).filter(inside).map(|s| self.hands[s].count_ones()).sum();
            let elsewhere = (0..4).filter(|s| !inside(s)).fold(0, |all, s| all | allowed(s));
            let only_here = unseen & !elsewhere;
            if only_here.count_ones() == room {
                (0..4).filter(inside).for_each(|s| could[s] &= only_here);
            }
        }
        could
    }
}
