//! Finds out which of two players is better, and by how much.
//!
//! The first player sits down with three of the second kind and plays every match four times, once
//! from each seat. All of them get good and bad cards in this way, so luck cancels out better.
//!
//! ```sh
//! cargo run --release --bin arena -- search:200 simple 100
//! ```
//!
//! The players are `random`, `simple` and `search:` with the number of deals it plays out per
//! move. The last number says how many different matches to play.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use trix_bots::{search, simple};
use trix_engine::cards::each;
use trix_engine::moves::Move;
use trix_engine::{Contract, Match, Phase, Random, Rules, View};

#[derive(Clone, Copy)]
enum Player {
    Random,
    Simple,
    Search { deals: u32 },
}

impl Player {
    fn parse(name: &str) -> Option<Player> {
        match name {
            "random" => Some(Player::Random),
            "simple" => Some(Player::Simple),
            _ => {
                let deals = name.strip_prefix("search:")?.parse().ok()?;
                Some(Player::Search { deals })
            }
        }
    }

    fn choose(self, view: &View, legal: u64, random: &mut Random) -> Move {
        match self {
            Player::Random => {
                let skip = random.below(legal.count_ones().into()) as usize;
                each(legal).nth(skip).expect("someone has to move")
            }
            Player::Simple => simple::choose(view, legal),
            Player::Search { deals } => search::choose(view, legal, deals),
        }
    }
}

/// How the first player did in one match.
#[derive(Default)]
struct Outcome {
    /// How many points more than the average of the four players, for each contract.
    points: [f64; 5],
    /// 1 for winning the match. Players who share the first place share this 1 too.
    win: f64,
    moves: u32,
    time: Duration,
    longest: Duration,
}

fn play(one: Player, others: Player, seed: u64, seat: usize) -> Outcome {
    let mut game = Match::new(Some(seed), Rules::default());
    let mut random = Random::new([seed, seat as u64, u64::MAX]);
    let mut outcome = Outcome::default();
    while game.state.phase != Phase::Over {
        let (view, legal) = (game.view(game.state.to_move), game.state.legal());
        let mv = if view.seat == seat {
            let start = Instant::now();
            let mv = one.choose(&view, legal, &mut random);
            let time = start.elapsed();
            outcome.moves += 1;
            outcome.time += time;
            outcome.longest = outcome.longest.max(time);
            mv
        } else {
            others.choose(&view, legal, &mut random)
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

/// The average, and the distance that the true value stays within 19 times out of 20.
fn average(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|value| (value - mean).powi(2)).sum();
    (mean, 1.96 * (squares / (count - 1.0) / count).sqrt())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match &args[..] {
        [one, others, matches] => {
            Player::parse(one).zip(Player::parse(others)).zip(matches.parse::<u64>().ok())
        }
        _ => None,
    };
    let Some(((one, others), matches @ 2..)) = parsed else {
        eprintln!("Usage: arena <player> <player> <matches, at least 2>, for example");
        eprintln!("       arena search:200 simple 100");
        std::process::exit(2);
    };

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
    println!("{} among three {}: {} matches, each from all 4 seats", args[0], args[1], matches);
    let (wins, margin) = per_match(&|outcome| 100.0 * outcome.win);
    println!("{wins:9.1}% of the matches won, give or take {margin:.1}");
    let (points, margin) = per_match(&|outcome| outcome.points.iter().sum());
    println!("{points:+9.1} points a match, give or take {margin:.1}");
    for contract in Contract::ALL {
        let (points, margin) = per_match(&|outcome| outcome.points[contract as usize]);
        println!("{points:+9.1} in {}, give or take {margin:.1}", contract.name());
    }
    let time: Duration = outcomes.iter().map(|(_, outcome)| outcome.time).sum();
    let moves: u32 = outcomes.iter().map(|(_, outcome)| outcome.moves).sum();
    let longest = outcomes.iter().map(|(_, outcome)| outcome.longest).max().unwrap_or_default();
    println!("{:.1?} a move, {longest:.1?} at most", time / moves);
}
