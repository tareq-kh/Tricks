//! The command `advise`, used as someone at a real table uses it.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use trix_bots::search;
use trix_engine::cards::{Cards, bit, each};
use trix_engine::moves::{self, Move, PASS};
use trix_engine::{Match, Phase, Rules, View};

const SEATS: [&str; 4] = ["me", "right", "across", "left"];

fn advise(args: &[&str], input: &str) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_advise"));
    command.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

fn names(cards: Cards) -> String {
    each(cards).map(|card| moves::name(card) + " ").collect()
}

/// What the player in seat 0 would type.
fn describe(view: &View, kept: Cards, played: &[Move]) -> String {
    let mut lines =
        vec![format!("hand {}", names(view.hand)), format!("owner {}", SEATS[view.owner])];
    lines.extend(view.contract.map(|contract| format!("contract {}", contract.name())));
    let played: Vec<String> = played.iter().map(|&mv| moves::name(mv)).collect();
    lines.push(format!("played {}", played.join(" ")));
    let doubled = SEATS.iter().zip(view.doubled).filter(|(_, cards)| *cards != 0);
    let doubled: String = doubled.map(|(seat, cards)| format!("{seat} {}", names(cards))).collect();
    lines.push(format!("doubled {doubled}"));
    lines.push(format!("kept {}", names(kept)));
    let used = trix_engine::Contract::ALL.into_iter().filter(|&c| view.used >> c as u8 & 1 != 0);
    lines.push(format!("used {}", used.map(|c| c.name()).collect::<Vec<_>>().join(" ")));
    if view.deal == 0 {
        lines.push("first".into());
    }
    lines.join("\n")
}

#[test]
fn it_says_what_the_bot_would_do() {
    let mut phases = Vec::new();
    for seed in 0..2 {
        let mut game = Match::new(Some(seed), Rules::default());
        let (mut kept, mut played) = (0, Vec::new());
        while game.state.phase != Phase::Over {
            let state = game.state;
            let (mut view, legal) = (game.view(state.to_move), state.legal());
            if state.phase == Phase::Choose {
                (kept, played) = (0, Vec::new());
            }
            if state.to_move == 0 {
                // The number of the deal only decides which hands the bot imagines.
                view.deal = if state.deal == 0 { 0 } else { 5 + state.used.count_ones() as u8 };
                let best = search::choose(&view, legal, 20, &None);
                let answer = advise(&["search:20"], &describe(&view, kept, &played));
                let text = String::from_utf8(answer.stdout).unwrap();
                let advice = text.lines().nth(1).unwrap_or_else(|| {
                    panic!("{}", String::from_utf8_lossy(&answer.stderr));
                });
                let name = moves::name(best);
                let expected = match (state.phase, best) {
                    (Phase::Double, PASS) => "Do not double".into(),
                    (_, PASS) => "Pass".into(),
                    (Phase::Double, _) => format!("D{}.", &name[1..]),
                    (Phase::Choose, _) => format!("Choose {name}."),
                    _ => format!("Play {name}."),
                };
                assert!(advice.starts_with(&expected), "{expected} but it says {text}");
                phases.push(state.phase as usize);
            }
            let mv = search::choose(&game.view(state.to_move), legal, 0, &None);
            match state.phase {
                Phase::Tricks | Phase::Layout => played.push(mv),
                Phase::Double if state.to_move == 0 && mv == PASS => {
                    kept |= bit(state.asked().unwrap())
                }
                _ => {}
            }
            game.play(mv).unwrap();
        }
    }
    let count = |phase: Phase| phases.iter().filter(|&&p| p == phase as usize).count();
    assert!(count(Phase::Choose) == 10 && count(Phase::Double) > 3, "{phases:?}");
    assert!(count(Phase::Tricks) > 200 && count(Phase::Layout) > 60, "{phases:?}");
}

/// A voice assistant names the 13 cards once and then adds every card to the end of a file.
#[test]
fn a_file_can_grow_card_by_card() {
    let file = std::env::temp_dir().join(format!("advise-{}.txt", std::process::id()));
    let ask = |lines: &str| {
        std::fs::write(&file, lines).unwrap();
        let answer = advise(&["simple", file.to_str().unwrap()], "");
        assert!(answer.status.success(), "{}{lines}", String::from_utf8_lossy(&answer.stderr));
        String::from_utf8(answer.stdout).unwrap()
    };
    let mut game = Match::new(Some(3), Rules::default());
    let mut lines = String::new();
    let mut asked = 0;
    while game.state.phase != Phase::Over {
        let state = game.state;
        let best = search::choose(&game.view(state.to_move), state.legal(), 0, &None);
        if state.phase == Phase::Choose {
            lines = format!("hand {}\nowner {}\n", names(state.hands[0]), SEATS[state.owner]);
            let used = trix_engine::Contract::ALL.into_iter();
            let used = used.filter(|&contract| state.used >> contract as u8 & 1 != 0);
            used.for_each(|contract| lines += &format!("used {}\n", contract.name()));
            if state.deal == 0 {
                lines += "first\n";
            }
        }
        // Nobody hears that the others think about doubling.
        if state.to_move == 0 || !matches!(state.phase, Phase::Double | Phase::Redeal) {
            let text = ask(&lines);
            let last = text.lines().last().unwrap();
            let who = SEATS[state.to_move];
            let next = ["is next.", "leads trick", "chooses the contract."];
            if state.to_move != 0 {
                let who = who[..1].to_uppercase() + &who[1..];
                let says = |what: &&str| last.contains(&format!("{who} {what}"));
                assert!(text.lines().count() == 1 && next.iter().any(says), "{who}: {text}");
            } else if best < PASS {
                assert_eq!(last, format!("Play {}.", moves::name(best)), "{lines}");
            }
            asked += 1;
        }
        let name = moves::name(best);
        match state.phase {
            Phase::Choose => lines += &format!("contract {name}\n"),
            Phase::Double if best != PASS => {
                lines += &format!("doubled {} {}\n", SEATS[state.to_move], &name[7..]);
            }
            Phase::Double if state.to_move == 0 => {
                lines += &format!("kept {}\n", moves::name(state.asked().unwrap()));
            }
            Phase::Tricks | Phase::Layout => lines += &format!("played {name}\n"),
            _ => {}
        }
        game.play(best).unwrap();
        if game.state.deal > state.deal {
            let [me, right, across, left] = game.results.last().unwrap().points;
            let points = format!("me {me:+}, right {right:+}, across {across:+}, left {left:+}");
            assert_eq!(ask(&lines), format!("This deal is over. Points: {points}.\n"));
        }
    }
    assert!(asked > 700, "{asked}");

    let lines = "hand 2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C\nowner left\ncontract trix\n\
                 played JD JC JH TH TD 9D\nplayed TC 8D\n";
    let table = "Trix in left's kingdom. On the table: clubs T to J, diamonds 8 to J, hearts T to J. \
                 Cards left: right 11, across 11, left 11. Left is next.\n";
    assert_eq!(ask(lines), table);

    // As PowerShell writes it, with two bytes for each letter.
    let text = "\u{feff}hand 2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C\r\nowner left\r\n";
    let bytes: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
    std::fs::write(&file, bytes).unwrap();
    let answer = advise(&["simple", file.to_str().unwrap()], "");
    assert_eq!(String::from_utf8(answer.stdout).unwrap(), "Left chooses the contract.\n");
    std::fs::remove_file(&file).unwrap();
}

#[test]
fn it_reads_cards_as_people_write_them() {
    let hand = "2♣ 5c, JC 3♦️ 9d KD 4♥ 8H qh 6S 10s AS";
    let args = ["simple", "--contract", "queens", "--owner", "left", "--hand", hand];
    let answer = advise(&[&args[..], &["--played", "KC 3C 8C 7C / 5D"]].concat(), "");
    let text = String::from_utf8(answer.stdout).unwrap();
    assert_eq!(text, "Queens in left's kingdom. Trick 2: left 5D.\nPlay 9D.\n");
}

#[test]
fn it_says_what_is_wrong() {
    let error = |text: &str| {
        let answer = advise(&["simple"], text);
        assert_eq!((answer.status.code(), answer.stdout.len()), (Some(2), 0));
        String::from_utf8(answer.stderr).unwrap().lines().next().unwrap().to_string()
    };
    assert_eq!(error("hand 1C"), "1c is not a card: write 7H for the seven of hearts");
    assert_eq!(error("hand 2C 2C"), "2C is there twice");
    assert_eq!(
        error("hand 2C\nowner left"),
        "your hand and the cards you played are 1 cards, not 13"
    );
    assert_eq!(error("contract queens\nhand 2C"), "the owner is missing: whose kingdom is it?");
    assert_eq!(
        error("contract hearts"),
        "there is no contract hearts: say king, queens, diamonds, ltoosh or trix"
    );
    assert_eq!(error("cards 2C"), "there is nothing called cards 2C");
}
