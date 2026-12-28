//! Recommends a move at a real table, from what one player can see there.
//!
//! ```sh
//! cargo run --release --bin advise -- network.trix:500 --contract queens --owner left \
//!     --hand "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS" --played "KC 3C 8C 7C 5D"
//! ```

use std::io::IsTerminal;

use trix_bots::arena::Player;
use trix_bots::search::{self, Search};
use trix_engine::cards::{self, Cards, bit};
use trix_engine::moves::{self, Move};
use trix_engine::{Contract, Phase, Position, View};

const SEATS: [&str; 4] = ["me", "right", "across", "left"];

const USAGE: &str = "\
Usage: advise <player> [what you see], for example

  advise network.trix:500 --contract queens --owner left \\
      --hand \"2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS\" --played \"KC 3C 8C 7C 5D\"

The player is simple, search:500, network.trix or network.trix:500. The number says how many
deals it imagines before it answers.

  --hand      the cards you still hold: 7H, TS or 10S, and so on
  --owner     whose kingdom it is: me, right, across or left. The player on your right comes next
  --contract  king, queens, diamonds, ltoosh or trix. Leave it out if you have to choose one now
  --played    all cards played in this deal, in order, yours too. In Trix, also every pass
  --doubled   the doubled cards and who has them, such as \"me QH left QC\"
  --kept      your cards that you decided not to double
  --used      the contracts already played in this kingdom
  --first     this is the first deal of the match, where the owner had 7H
  --rules     house rules that differ: no-doubling, no-redeal, free-heart-leads, forced-discard,
              own-double-costs-once, swapped-points or play-to-the-end

Without any of these, advise reads them from its input, one on each line: hand 2C 5C ...";

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| stop(USAGE));
    if ["-h", "--help", "help"].contains(&&*name) {
        return println!("{USAGE}");
    }
    let mut words: Vec<String> = args.collect();
    if words.is_empty() {
        if std::io::stdin().is_terminal() {
            stop(USAGE);
        }
        let text =
            std::io::read_to_string(std::io::stdin()).unwrap_or_else(|e| stop(&e.to_string()));
        let lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        words = lines.map(|line| format!("--{line}")).collect();
    }
    let position = read(&words.join(" ")).unwrap_or_else(|error| stop(&error));
    let (view, legal) = position.view().unwrap_or_else(|error| stop(&error));
    let player = Player::new(&name).unwrap_or_else(|error| stop(&error));
    let Player::Thinker { guide, deals } = player else {
        stop("this player gives no advice. Take simple, search:500 or the file of a network");
    };

    println!("{}", table(&view));
    if deals == 0 || legal.count_ones() == 1 || matches!(view.phase, Phase::Double | Phase::Redeal)
    {
        return println!("{}", advice(&view, search::choose(&view, legal, 0, &guide)));
    }
    // This is what `search::choose` does, but here the points count too.
    let mut search = Search::new(&view, legal, guide);
    search.think(deals);
    let best = search.best();
    println!("{}\n", advice(&view, best));
    println!(
        "{}",
        match view.phase {
            Phase::Choose => "Points compared with the average player:",
            _ => "Points you can expect from this deal:",
        }
    );
    let mut points: Vec<(Move, f64)> = search.points().collect();
    points.sort_by(|a, b| b.1.total_cmp(&a.1).then((b.0 == best).cmp(&(a.0 == best))));
    for (mv, points) in &points {
        let mark = if *mv == best { "  <" } else { "" };
        println!("  {:<9}{points:+7.1}{mark}", moves::name(*mv));
    }
    if points[0].0 != best {
        println!("The first one looks better, but that may be chance.");
    }
}

fn stop(reason: &str) -> ! {
    eprintln!("{reason}");
    if reason != USAGE {
        eprintln!("\nadvise --help says how to describe what you see.");
    }
    std::process::exit(2);
}

/// Reads what the player sees.
fn read(text: &str) -> Result<Position, String> {
    let mut position = Position::default();
    let mut owner = None;
    let mut parts = text.split("--");
    if parts.next().is_some_and(|before| !before.trim().is_empty()) {
        return Err("every part starts with its name, such as --hand".into());
    }
    let mut seen = Vec::new();
    for part in parts {
        let mut words = part.split(|c: char| c.is_whitespace() || ",;:=/|".contains(c));
        let name = words.next().unwrap_or_default();
        if seen.contains(&name) {
            return Err(format!("{name} is there twice"));
        }
        seen.push(name);
        let words = words.filter(|word| !word.is_empty()).map(str::to_lowercase);
        let words: Vec<String> = words.collect();
        match name {
            "hand" => position.hand = card_set(&words)?,
            "kept" => position.kept = card_set(&words)?,
            "owner" => owner = Some(seat(&words.concat())?),
            "contract" => position.contract = Some(contract(&words.concat())?),
            "used" => {
                for word in &words {
                    position.used |= 1 << contract(word)? as u8;
                }
            }
            "played" => {
                position.moves = words.iter().map(|word| played(word)).collect::<Result<_, _>>()?
            }
            "doubled" => {
                let mut holder = None;
                for word in &words {
                    match (seat(word), holder) {
                        (Ok(seat), _) => holder = Some(seat),
                        (_, Some(seat)) => position.doubled[seat] |= bit(card(word)?),
                        _ => return Err("say who doubled first, such as left QC".into()),
                    }
                }
            }
            "first" if words.is_empty() => position.first = true,
            "rules" => {
                for word in part.split_whitespace().skip(1) {
                    let rules = &mut position.rules;
                    match word {
                        "no-doubling" => rules.doubling = false,
                        "no-redeal" => rules.redeal = false,
                        "free-heart-leads" => rules.free_heart_leads = true,
                        "forced-discard" => rules.forced_discard = true,
                        "own-double-costs-once" => rules.own_double_pays_leader = false,
                        "swapped-points" => rules.swapped_points = true,
                        "play-to-the-end" => rules.stop_early = false,
                        _ => return Err(format!("there is no rule {word}")),
                    }
                }
            }
            _ => return Err(format!("there is nothing called {}", part.trim())),
        }
    }
    if position.hand == 0 {
        return Err("the hand is missing".into());
    }
    position.owner = match (owner, position.contract) {
        (Some(owner), _) => owner,
        (None, None) => 0,
        (None, Some(_)) => return Err("the owner is missing: whose kingdom is it?".into()),
    };
    Ok(position)
}

fn seat(word: &str) -> Result<usize, String> {
    let is_it = |&(_, name): &(usize, &&str)| *name == word || (word == "you" && *name == "me");
    let found = SEATS.iter().enumerate().find(is_it);
    found
        .map(|(seat, _)| seat)
        .ok_or(format!("there is no seat {word}: say me, right, across or left"))
}

fn contract(word: &str) -> Result<Contract, String> {
    let found = Contract::ALL.into_iter().find(|contract| contract.name() == word);
    found.ok_or(format!("there is no contract {word}: say king, queens, diamonds, ltoosh or trix"))
}

fn card(word: &str) -> Result<Move, String> {
    let signs = [("10", "T"), ("♣", "C"), ("♦", "D"), ("♥", "H"), ("♠", "S"), ("\u{fe0f}", "")];
    let plain = signs.iter().fold(word.to_uppercase(), |word, (from, to)| word.replace(from, to));
    cards::parse(&plain).ok_or(format!("{word} is not a card: write 7H for the seven of hearts"))
}

fn played(word: &str) -> Result<Move, String> {
    if word == "pass" { Ok(moves::PASS) } else { card(word) }
}

fn card_set(words: &[String]) -> Result<Cards, String> {
    words.iter().try_fold(0, |set, word| {
        let card = card(word)?;
        if set & bit(card) != 0 {
            return Err(format!("{} is there twice", cards::name(card)));
        }
        Ok(set | bit(card))
    })
}

/// What is on the table. Whoever made a typing mistake can see it here.
fn table(view: &View) -> String {
    let Some(contract) = view.contract else {
        return "You choose the contract.".into();
    };
    let whose = if view.owner == 0 { "your" } else { SEATS[view.owner] };
    let whose = if view.owner == 0 { whose.into() } else { format!("{whose}'s") };
    let start = format!("{} in {whose} kingdom.", capital(contract.name()));
    let cards = |cards: &[(usize, Move)]| {
        let one = |&(seat, card): &(usize, Move)| format!("{} {}", SEATS[seat], cards::name(card));
        cards.iter().map(one).collect::<Vec<_>>().join(", ")
    };
    match view.phase {
        Phase::Double | Phase::Redeal => start,
        Phase::Layout => {
            let left = [1, 2, 3].map(|seat| format!("{} {}", SEATS[seat], view.hand_sizes[seat]));
            format!("{start} Cards left: {}.", left.join(", "))
        }
        _ if view.trick.is_empty() => {
            format!("{start} You lead trick {}.", view.plays.len() / 4 + 1)
        }
        _ => format!("{start} Trick {}: {}.", view.plays.len() / 4 + 1, cards(&view.trick)),
    }
}

fn advice(view: &View, mv: Move) -> String {
    match (mv, view.asked) {
        (moves::PASS, Some(card)) => format!("Do not double {}.", cards::name(card)),
        (moves::PASS, None) if view.phase == Phase::Redeal => "Keep your cards.".into(),
        (moves::PASS, None) => "Pass: nothing fits.".into(),
        (moves::REDEAL, _) => "Demand new cards.".into(),
        (moves::CHOOSE..moves::DOUBLE, _) => format!("Choose {}.", moves::name(mv)),
        (moves::DOUBLE.., _) => format!("{}.", capital(&moves::name(mv))),
        _ => format!("Play {}.", cards::name(mv)),
    }
}

fn capital(text: &str) -> String {
    let (first, rest) = text.split_at(1);
    first.to_uppercase() + rest
}
