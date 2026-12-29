//! How cards, players and moves are written and said at a real table.

use trix_engine::cards::{self, Cards, bit};
use trix_engine::moves::{self, Move};
use trix_engine::{Contract, Phase, View};

/// The players as seat 0 sees them.
pub const SEATS: [&str; 4] = ["me", "right", "across", "left"];

pub fn seat(word: &str) -> Result<usize, String> {
    let is_it = |&(_, name): &(usize, &&str)| *name == word || (word == "you" && *name == "me");
    let found = SEATS.iter().enumerate().find(is_it);
    found
        .map(|(seat, _)| seat)
        .ok_or(format!("there is no seat {word}: say me, right, across or left"))
}

pub fn contract(word: &str) -> Result<Contract, String> {
    let found = Contract::ALL.into_iter().find(|contract| contract.name() == word);
    found.ok_or(format!("there is no contract {word}: say king, queens, diamonds, ltoosh or trix"))
}

pub fn card(word: &str) -> Result<Move, String> {
    let signs = [("10", "T"), ("♣", "C"), ("♦", "D"), ("♥", "H"), ("♠", "S"), ("\u{fe0f}", "")];
    let plain = signs.iter().fold(word.to_uppercase(), |word, (from, to)| word.replace(from, to));
    cards::parse(&plain).ok_or(format!("{word} is not a card: write 7H for the seven of hearts"))
}

pub fn played(word: &str) -> Result<Move, String> {
    if word == "pass" { Ok(moves::PASS) } else { card(word) }
}

pub fn card_set(words: &[String]) -> Result<Cards, String> {
    words.iter().try_fold(0, |set, word| {
        let card = card(word)?;
        if set & bit(card) != 0 {
            return Err(format!("{} is there twice", cards::name(card)));
        }
        Ok(set | bit(card))
    })
}

/// What is on the table and who is next. Whoever made a typing mistake can see it here.
pub fn table(view: &View) -> String {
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

/// The move in short words.
pub fn advice(view: &View, mv: Move) -> String {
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

pub fn capital(text: &str) -> String {
    let (first, rest) = text.split_at(1);
    first.to_uppercase() + rest
}

/// The move as someone says it aloud.
pub fn spoken(view: &View, mv: Move) -> String {
    let cards = |mut text: String| {
        for card in 0..52 {
            text = text.replace(&cards::name(card), &long_name(card));
        }
        text
    };
    cards(advice(view, mv))
}

/// Such as "the seven of hearts".
fn long_name(card: Move) -> String {
    let ranks = "two three four five six seven eight nine ten jack queen king ace";
    let rank = ranks.split(' ').nth(card as usize / 4).expect("there are 13 ranks");
    let suit = ["clubs", "diamonds", "hearts", "spades"][usize::from(cards::suit(card))];
    format!("the {rank} of {suit}")
}
