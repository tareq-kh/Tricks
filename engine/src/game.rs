use crate::cards::{Card, Cards};
use crate::dealer::shuffle;
use crate::moves::{Move, PASS};
use crate::rules::{Contract, Rules};
use crate::state::{Error, Phase, State};
use crate::view::View;

/// One line of the score sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DealResult {
    pub owner: usize,
    pub contract: Contract,
    pub doubled: [Cards; 4],
    pub points: [i32; 4],
}

/// A match with its record. The rules, the seed and the moves are enough to replay it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pub state: State,
    /// Where the cards come from. Without a seed, the caller deals through [`Match::deal`].
    pub seed: Option<u64>,
    /// Every set of hands dealt so far, thrown-in ones included.
    pub deals: Vec<[Cards; 4]>,
    pub moves: Vec<Move>,
    /// The cards played in the current deal, in order, with who played them.
    pub plays: Vec<(usize, Card)>,
    pub results: Vec<DealResult>,
}

impl Match {
    pub fn new(seed: Option<u64>, rules: Rules) -> Match {
        let mut new = Match {
            state: State::new(rules),
            seed,
            deals: Vec::new(),
            moves: Vec::new(),
            plays: Vec::new(),
            results: Vec::new(),
        };
        new.deal_from_seed();
        new
    }

    /// Deals these hands. Only for a match without a seed.
    pub fn deal(&mut self, hands: [Cards; 4]) -> Result<(), Error> {
        self.state.deal(hands)?;
        self.deals.push(hands);
        self.plays.clear();
        Ok(())
    }

    fn deal_from_seed(&mut self) {
        if let (Some(seed), Phase::Deal) = (self.seed, self.state.phase) {
            let hands = shuffle(seed, self.state.deal, self.state.redeals);
            self.deal(hands).expect("a shuffled deck is a full deal");
        }
    }

    /// Plays a move for the seat to move, then deals the next cards when a deal has ended.
    pub fn play(&mut self, mv: Move) -> Result<(), Error> {
        let before = self.state;
        self.state.play(mv)?;
        self.moves.push(mv);
        if mv < PASS {
            self.plays.push((before.to_move, mv));
        }
        if self.state.deal > before.deal {
            self.results.push(DealResult {
                owner: before.owner,
                contract: before.contract.expect("a finished deal has a contract"),
                doubled: before.doubled,
                points: self.state.points,
            });
        }
        self.deal_from_seed();
        Ok(())
    }

    /// What this seat may know now.
    pub fn view(&self, seat: usize) -> View {
        View::new(&self.state, seat, &self.plays)
    }
}
