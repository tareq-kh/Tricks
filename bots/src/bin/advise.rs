//! Recommends a move at a real table, from what one player can see there.
//!
//! ```sh
//! cargo run --release --bin advise -- network.trix:500 --contract queens --owner left \
//!     --hand "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS" --played "KC 3C 8C 7C 5D"
//! ```
//!
//! The same words can stand in a file, one part on each line. `ASSISTANT.md` tells a voice assistant
//! how to keep such a file during a game.

use std::io::IsTerminal;

use trix_bots::arena::Player;
use trix_bots::search::{self, Search};
use trix_engine::cards::{self, Cards, bit};
use trix_engine::moves::{self, Move};
use trix_engine::{Contract, Phase, Position, View};

const SEATS: [&str; 4] = ["me", "right", "across", "left"];

const USAGE: &str = "\
Usage: advise <player> [what you see, or a file that says it], for example

  advise network.trix:500 --contract queens --owner left \\
      --hand \"2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS\" --played \"KC 3C 8C 7C 5D\"
  advise network.trix:500 game.txt

The player is simple, search:500, network.trix or network.trix:500. The number says how many
deals it imagines before it answers.

  --hand      the cards you still hold, or all 13 that you got: 7H, TS or 10S, and so on
  --owner     whose kingdom it is: me, right, across or left. The player on your right comes next
  --contract  king, queens, diamonds, ltoosh or trix. Leave it out if you have to choose one now
  --played    all cards played in this deal, in order, yours too. In Trix, also every pass
  --doubled   the doubled cards and who has them, such as \"me QH left QC\"
  --kept      your cards that you decided not to double
  --used      the contracts already played in this kingdom
  --first     this is the first deal of the match, where the owner had 7H
  --rules     house rules that differ: no-doubling, no-redeal, free-heart-leads, forced-discard,
              own-double-costs-once, swapped-points or play-to-the-end

In a file, each one is a line without the dashes: hand 2C 5C ... There can be several lines with
played, so every new card can go to the end. Without a file, advise reads its input.";

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| stop(USAGE));
    if ["-h", "--help", "help"].contains(&&*name) {
        return println!("{USAGE}");
    }
    let mut words: Vec<String> = args.collect();
    if words.first().is_none_or(|word| !word.starts_with("--")) {
        let text = match &words[..] {
            [] if std::io::stdin().is_terminal() => stop(USAGE),
            [] => std::io::read_to_string(std::io::stdin()).map_err(|error| error.to_string()),
            [file] => std::fs::read(file).map(decode).map_err(|error| format!("{file}: {error}")),
            _ => stop("every part starts with its name, such as --hand"),
        };
        let text = text.unwrap_or_else(|error| stop(&error));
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
    if legal == 0 {
        return;
    }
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

/// The text of a file. PowerShell writes two bytes for each letter.
fn decode(bytes: Vec<u8>) -> String {
    let text = match bytes.strip_prefix(&[0xff, 0xfe]) {
        Some(rest) => {
            let letters = rest.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]]));
            char::decode_utf16(letters).map(|letter| letter.unwrap_or('?')).collect()
        }
        None => String::from_utf8_lossy(&bytes).into_owned(),
    };
    text.trim_start_matches('\u{feff}').into()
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
        if seen.contains(&name) && ["hand", "owner", "contract"].contains(&name) {
            return Err(format!("{name} is there twice"));
        }
        seen.push(name);
        let words = words.filter(|word| !word.is_empty()).map(str::to_lowercase);
        let words: Vec<String> = words.collect();
        match name {
            "hand" => position.hand = card_set(&words)?,
            "kept" => position.kept |= card_set(&words)?,
            "owner" => owner = Some(seat(&words.concat())?),
            "contract" => position.contract = Some(contract(&words.concat())?),
            "used" => {
                for word in &words {
                    position.used |= 1 << contract(word)? as u8;
                }
            }
            "played" => {
                for word in &words {
                    position.moves.push(played(word)?);
                }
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
    if !seen.contains(&"hand") {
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

/// What is on the table and who is next. Whoever made a typing mistake can see it here.
fn table(view: &View) -> String {
    let who = SEATS[view.to_move];
    let Some(contract) = view.contract else {
        return if view.to_move == 0 {
            "You choose the contract.".into()
        } else {
            format!("{} chooses the contract.", capital(who))
        };
    };
    if view.phase == Phase::Deal {
        let points = [0, 1, 2, 3].map(|seat| format!("{} {:+}", SEATS[seat], view.points[seat]));
        return format!("This deal is over. Points: {}.", points.join(", "));
    }
    let whose = if view.owner == 0 { "your".into() } else { format!("{}'s", SEATS[view.owner]) };
    let start = format!("{} in {whose} kingdom.", capital(contract.name()));
    let next =
        if view.to_move == 0 { String::new() } else { format!(" {} is next.", capital(who)) };
    let number = view.plays.len() / 4 + 1;
    match view.phase {
        Phase::Double | Phase::Redeal => start,
        Phase::Layout => {
            let left = [1, 2, 3].map(|seat| format!("{} {}", SEATS[seat], view.hand_sizes[seat]));
            format!("{start}{} Cards left: {}.{next}", laid(view), left.join(", "))
        }
        _ if !view.trick.is_empty() => {
            let one =
                |&(seat, card): &(usize, Move)| format!("{} {}", SEATS[seat], cards::name(card));
            let trick: Vec<String> = view.trick.iter().map(one).collect();
            format!("{start} Trick {number}: {}.{next}", trick.join(", "))
        }
        _ if view.to_move == 0 => format!("{start} You lead trick {number}."),
        _ => format!("{start} {} leads trick {number}.", capital(who)),
    }
}

/// The rows on the table in Trix.
fn laid(view: &View) -> String {
    let rank = |card: Move| cards::name(card)[..1].to_string();
    let row = |(suit, name): (u8, &&str)| {
        let row = view.plays.iter().map(|play| play.1).filter(|&card| cards::suit(card) == suit);
        let (low, high) = (row.clone().min()?, row.max()?);
        let end = if low == high { String::new() } else { format!(" to {}", rank(high)) };
        Some(format!("{name} {}{end}", rank(low)))
    };
    let names = ["clubs", "diamonds", "hearts", "spades"];
    let rows: Vec<String> = (0..).zip(&names).filter_map(row).collect();
    if rows.is_empty() { String::new() } else { format!(" On the table: {}.", rows.join(", ")) }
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
