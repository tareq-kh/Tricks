//! Finds out which of two players is better, and by how much.
//!
//! The first player sits down with three of the second kind and plays every match four times, once
//! from each seat. All of them get good and bad cards in this way, so luck cancels out better.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use trix_engine::cards::each;
use trix_engine::moves::Move;
use trix_engine::{Match, Phase, Random, Rules, View};

use crate::network::Network;
use crate::search::{self, Guide};
use crate::stranger::Stranger;

pub enum Player {
    /// Makes any legal move.
    Random,
    /// Someone else in every match and in every seat.
    Stranger,
    /// Plays out this many deals per move with this guide.
    Thinker { guide: Guide, deals: u32 },
}

impl Player {
    /// Finds a player by name: `random`, `stranger`, `simple`, `search:` with the number of deals it
    /// plays out per move, or the file of a network. With `:100` after the file, the network thinks
    /// ahead too, for 100 deals per move.
    pub fn new(name: &str) -> Result<Player, String> {
        let (first, deals) = match name.rsplit_once(':') {
            Some((first, number)) => match number.parse() {
                Ok(deals) => (first, deals),
                Err(_) => (name, 0),
            },
            None => (name, 0),
        };
        match (first, deals) {
            ("random", 0) => Ok(Player::Random),
            ("stranger", 0) => Ok(Player::Stranger),
            ("simple", 0) | ("search", 1..) => Ok(Player::Thinker { guide: None, deals }),
            _ => {
                let file = std::fs::read(first).map_err(|error| format!("{first}: {error}"))?;
                let network = Network::new(&file).map_err(|error| format!("{first}: {error}"))?;
                Ok(Player::Thinker { guide: Some(Arc::new(network)), deals })
            }
        }
    }

    /// The match says which stranger it is.
    fn choose(&self, view: &View, legal: u64, game: u64, random: &mut Random) -> Move {
        match self {
            Player::Random => {
                let skip = random.below(legal.count_ones().into()) as usize;
                each(legal).nth(skip).expect("someone has to move")
            }
            Player::Stranger => {
                Stranger::new([game, view.seat as u64, 0]).choose(view, legal, random)
            }
            Player::Thinker { guide, deals } => search::choose(view, legal, *deals, guide),
        }
    }
}

/// An average, and the distance that the true value stays within 19 times out of 20.
#[derive(Clone, Copy, Debug)]
pub struct Average {
    pub value: f64,
    pub margin: f64,
}

/// How the first player did.
#[derive(Debug)]
pub struct Report {
    /// The matches won, in percent. An equal player wins 25.
    pub wins: Average,
    /// How many points more than the average of the four players it got in a match.
    pub points: Average,
    /// The same for each contract.
    pub contracts: [Average; 5],
    pub time_per_move: Duration,
    pub longest: Duration,
}

/// How the first player did in one match.
#[derive(Default)]
struct Outcome {
    points: [f64; 5],
    /// 1 for winning the match. Players who share the first place share this 1 too.
    win: f64,
    moves: u32,
    time: Duration,
    longest: Duration,
}

/// Lets the first player play this many different matches, at least 2, against three of the other
/// kind.
pub fn compare(one: &Player, others: &Player, matches: u64) -> Report {
    let next = AtomicU64::new(0);
    let work = || {
        let games = std::iter::repeat_with(|| next.fetch_add(1, Ordering::Relaxed));
        let games = games.take_while(|&game| game < 4 * matches);
        games.map(|game| (game / 4, play(one, others, game / 4, game as usize % 4))).collect()
    };
    let outcomes: Vec<(u64, Outcome)> = std::thread::scope(|scope| {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        let finish = |thread: std::thread::ScopedJoinHandle<Vec<_>>| thread.join().unwrap();
        threads.into_iter().flat_map(finish).collect()
    });

    // The four seats of a match belong together, because they had the same cards.
    let per_match = |value: &dyn Fn(&Outcome) -> f64| {
        let mut values = vec![0.0; matches as usize];
        outcomes.iter().for_each(|(game, outcome)| values[*game as usize] += value(outcome) / 4.0);
        average(&values)
    };
    let time: Duration = outcomes.iter().map(|(_, outcome)| outcome.time).sum();
    let moves: u32 = outcomes.iter().map(|(_, outcome)| outcome.moves).sum();
    Report {
        wins: per_match(&|outcome| 100.0 * outcome.win),
        points: per_match(&|outcome| outcome.points.iter().sum()),
        contracts: [0, 1, 2, 3, 4].map(|contract| per_match(&|outcome| outcome.points[contract])),
        time_per_move: time / moves,
        longest: outcomes.iter().map(|(_, outcome)| outcome.longest).max().unwrap_or_default(),
    }
}

fn play(one: &Player, others: &Player, seed: u64, seat: usize) -> Outcome {
    let mut game = Match::new(Some(seed), Rules::default());
    let mut random = Random::new([seed, seat as u64, u64::MAX]);
    let mut outcome = Outcome::default();
    while game.state.phase != Phase::Over {
        let (view, legal) = (game.view(game.state.to_move), game.state.legal());
        let mv = if view.seat == seat {
            let start = Instant::now();
            let mv = one.choose(&view, legal, seed, &mut random);
            let time = start.elapsed();
            outcome.moves += 1;
            outcome.time += time;
            outcome.longest = outcome.longest.max(time);
            mv
        } else {
            others.choose(&view, legal, seed, &mut random)
        };
        game.play(mv).expect("players follow the rules");
    }
    for deal in &game.results {
        let average = f64::from(deal.points.iter().sum::<i32>()) / 4.0;
        outcome.points[deal.contract as usize] += f64::from(deal.points[seat]) - average;
    }
    let scores = game.state.scores;
    if scores.iter().all(|&score| score <= scores[seat]) {
        outcome.win = 1.0 / scores.iter().filter(|&&score| score == scores[seat]).count() as f64;
    }
    outcome
}

fn average(values: &[f64]) -> Average {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|value| (value - mean).powi(2)).sum();
    Average { value: mean, margin: 1.96 * (squares / (count - 1.0) / count).sqrt() }
}
