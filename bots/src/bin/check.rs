//! Looks for the fault that made a training go wrong: check <folder of the training> <matches>
//!
//! It plays the same networks in four ways: the averaged weights, which play in the training, and
//! the newest ones, each with and without the overflow that their numbers may have had.

use std::sync::Arc;
use std::time::Duration;

use trix_bots::arena::{Player, compare};
use trix_bots::network::{FIRST, Network, PARTS, file, weights_per_part};
use trix_bots::practice::{Habits, Practice, Team};

const SCALES: [f32; PARTS] = [30.0, 20.0, 15.0, 25.0, 30.0, 30.0];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let folder = &args[0];
    let matches = args.get(1).map_or(300, |number| number.parse().expect("a number of matches"));
    let state = std::fs::read(format!("{folder}/state")).expect("a file called state");
    let last = std::fs::read(format!("{folder}/network.trix")).expect("a network");
    let later: Vec<f32> =
        last[24..152].chunks_exact(4).map(|n| f32::from_le_bytes(n.try_into().unwrap())).collect();
    let later: [f32; 32] = later.try_into().unwrap();
    let hours = f64::from_le_bytes(state[..8].try_into().unwrap()) / 3600.0;
    let count = weights_per_part();
    let part = |i: usize| &state[8 + i * (4 + 16 * count)..][..4 + 16 * count];
    let steps = u32::from_le_bytes(part(0)[..4].try_into().unwrap());
    println!("{hours:.1} hours, {steps} steps for the first network");

    // The state has four lists for each network: the weights, two for the steps, and the average.
    let build = |list: usize| {
        let weights = (0..PARTS).flat_map(|i| {
            let numbers = &part(i)[4 + 4 * count * list..][..4 * count];
            let scaled = move |(k, n): (usize, &[u8])| {
                let weight = f32::from_le_bytes(n.try_into().unwrap());
                if k < count - 64 * 65 { weight } else { weight * SCALES[i] }
            };
            numbers.chunks_exact(4).enumerate().map(scaled)
        });
        file(weights, &later)
    };
    look("averaged", &build(3), matches);
    look("newest", &build(0), matches);
    for i in 0.. {
        let name = format!("older-{i:02}");
        let Ok(data) = std::fs::read(format!("{folder}/{name}.trix")) else { break };
        look(&name, &data, matches);
    }
}

/// Prints how healthy these networks are, and how well they play with and without the overflow.
fn look(name: &str, data: &[u8], matches: u64) {
    let network = Arc::new(Network::new(data).unwrap());
    let team = Team { learner: Some(network.clone()), opponents: vec![network.clone()] };
    let habits = Habits { exercises: 0.5, random_moves: 0.03, older: 0.0 };
    let turns = Practice::start(4, 3, habits, team).take(60_000, Duration::from_secs(20));
    let mut over = String::new();
    let mut dead = String::new();
    for (i, turns) in turns.iter().enumerate() {
        let mut count = 0;
        let mut used = [false; FIRST];
        for turn in turns {
            let first = network.first(i, &turn.inputs);
            count += usize::from(first.iter().any(|number| number.abs() >= 32.0));
            used.iter_mut().zip(first).for_each(|(used, number)| *used |= number > 0.0);
        }
        over += &format!(" {:4.1}%", 100.0 * count as f64 / turns.len().max(1) as f64);
        dead += &format!(" {:3}", used.iter().filter(|used| !**used).count());
    }
    println!("{name:9} over the limit:{over}   never on:{dead}");
    let others = Player::new("simple").unwrap();
    for wide in [false, true] {
        let mut network = Network::new(data).unwrap();
        network.wide = wide;
        let player = Player::Thinker { guide: Some(Arc::new(network)), deals: 0 };
        let report = compare(&player, &others, matches);
        let how = if wide { "without overflow" } else { "as it played    " };
        print!("    {how}  {:+7.1} ± {:.1}:", report.points.value, report.points.margin);
        report.contracts.iter().for_each(|points| print!(" {:+6.1}", points.value));
        println!();
    }
}
