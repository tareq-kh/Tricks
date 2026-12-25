use crate::cards::{Card, Cards, bit};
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
    pub redeals: u32,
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
    /// Cards that everyone knows a seat does not hold, because of what happened at the table.
    pub excluded: [Cards; 4],
    /// The cards each player could still hold, as far as this one can tell.
    pub could_hold: [Cards; 4],
}

impl View {
    /// What this seat may know, when these cards have been played in this deal.
    pub fn new(state: &State, seat: usize, plays: &[(usize, Card)]) -> View {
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
            redeals: state.redeals,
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
            excluded: state.excluded,
            could_hold: state.could_hold(seat),
        }
    }

    /// The cards the other players hold.
    pub fn unseen(&self) -> Cards {
        let others = (0..4).filter(|&seat| seat != self.seat);
        others.fold(0, |all, seat| all | self.could_hold[seat])
    }

    /// The whole game, if these are the hands. They have to fit `could_hold`.
    pub fn state(&self, hands: [Cards; 4]) -> State {
        let mut trick = [0; 4];
        trick.iter_mut().zip(&self.trick).for_each(|(place, &(_, card))| *place = card);
        State {
            rules: self.rules,
            phase: self.phase,
            to_move: self.to_move,
            deal: self.deal,
            redeals: self.redeals,
            owner: self.owner,
            used: self.used,
            scores: self.scores,
            contract: self.contract,
            hands,
            points: self.points,
            excluded: self.excluded,
            doubled: self.doubled,
            captured: self.captured,
            undecided: self.undecided(hands),
            leader: self.trick.first().map_or(self.to_move, |&(leader, _)| leader),
            trick,
            trick_len: self.trick.len(),
            out: hands.iter().filter(|&&hand| hand == 0).count(),
        }
    }

    /// The cards still to be asked about, if these are the hands: this player's own from `asked`
    /// on, and those of the players who are asked later.
    fn undecided(&self, hands: [Cards; 4]) -> Cards {
        let (Some(card), Some(contract)) = (self.asked, self.contract) else {
            return 0;
        };
        let turn = |seat: usize| (seat + 4 - self.owner) % 4;
        let later = (0..4).filter(|&seat| turn(seat) > turn(self.seat));
        let own = hands[self.seat] & !(bit(card) - 1);
        later.fold(own, |all, seat| all | hands[seat]) & contract.doubling_cards()
    }
}

impl State {
    /// The cards each player could hold, as far as `seat` can tell.
    ///
    /// This is exact: a card is listed for a player if and only if some split of the unseen cards
    /// puts it there and fits everything that has happened in this deal.
    pub fn could_hold(&self, seat: usize) -> [Cards; 4] {
        let others = [1, 2, 3].map(|i| (seat + i) % 4);
        let unseen: Cards = others.iter().map(|&other| self.hands[other]).sum();
        let allowed = self.excluded.map(|excluded| unseen & !excluded);
        let mut could = allowed;
        could[seat] = self.hands[seat];

        for i in 0..3 {
            let [one, two, three] = [0, 1, 2].map(|j| others[(i + j) % 3]);
            let room = self.hands[one].count_ones();
            // Someone who is allowed only as many cards as they hold has all of them.
            if allowed[one].count_ones() == room {
                could[two] &= !allowed[one];
                could[three] &= !allowed[one];
            }
            // Someone whose hand is full of cards that nobody else is allowed has no others.
            let only_here = unseen & !(allowed[two] | allowed[three]);
            if only_here.count_ones() == room {
                could[one] &= only_here;
            }
        }
        could
    }
}
