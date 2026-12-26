//! Lets two players compete and prints how the first one did.
//!
//! ```sh
//! cargo run --release --bin arena -- search:200 simple 100
//! ```
//!
//! [`Player::new`] says which players there are. The last number says how many different matches
//! to play. One player sits down with three of the other kind and plays each match from all four
//! seats.

use trix_bots::arena::{Player, compare};
use trix_engine::Contract;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (one, others, matches) = match &args[..] {
        [one, others, matches] => (one, others, matches.parse().unwrap_or(0)),
        _ => stop("three words are needed"),
    };
    if matches < 2 {
        stop("play at least 2 matches");
    }
    let [first, second] = [one, others].map(|name| Player::new(name).unwrap_or_else(|e| stop(&e)));
    let report = compare(&first, &second, matches);

    println!("{one} among three {others}: {matches} matches, each from all 4 seats");
    let wins = report.wins;
    println!("{:9.1}% of the matches won, give or take {:.1}", wins.value, wins.margin);
    let points = report.points;
    println!("{:+9.1} points a match, give or take {:.1}", points.value, points.margin);
    for (contract, points) in Contract::ALL.into_iter().zip(report.contracts) {
        let name = contract.name();
        println!("{:+9.1} in {name}, give or take {:.1}", points.value, points.margin);
    }
    println!("{:.1?} a move, {:.1?} at most", report.time_per_move, report.longest);
}

fn stop(reason: &str) -> ! {
    eprintln!("{reason}");
    eprintln!("Usage: arena <player> <player> <matches>, for example");
    eprintln!("       arena search:200 simple 100");
    eprintln!("The players are random, stranger, simple, search:<deals>, <file of a network> and");
    eprintln!("<file of a network>:<deals>. A stranger has other habits in every match.");
    std::process::exit(2);
}
