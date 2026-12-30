//! Another program follows whole matches with the server, as at a real table.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::sync::Arc;

use serde_json::{Value, json};
use trix_bots::network::Network;
use trix_bots::search;
use trix_engine::cards::each;
use trix_engine::moves::{self, PASS, REDEAL};
use trix_engine::{Match, Phase, Rules};
use trix_server::{Game, docs};

const SEATS: [&str; 4] = ["me", "right", "across", "left"];

fn hand(game: &Match) -> String {
    each(game.state.hands[0]).map(|card| moves::name(card) + " ").collect()
}

/// The program names the owner once. After that it sends only the 13 cards of every deal and what
/// happens, and plays what the server says.
#[test]
fn it_follows_whole_matches() {
    let (mut turns, mut thrown) = (0, 0);
    for seed in 0..25 {
        let mut game = Match::new(Some(seed), Rules::default());
        let mut server = Game::new(None, 20);
        let owner = SEATS[game.state.owner];
        let first = json!({ "hand": hand(&game), "owner": owner, "first": true });
        let mut answer = server.answer("/new", &first.to_string()).unwrap();
        while game.state.phase != Phase::Over {
            let state = game.state;
            let who = SEATS[state.to_move];
            let secret = matches!(state.phase, Phase::Double | Phase::Redeal);
            let mut view = game.view(state.to_move);
            view.deal = if state.deal == 0 && state.redeals == 0 {
                0
            } else {
                5 + state.used.count_ones() as u8
            };
            let deals = if state.to_move == 0 { 20 } else { 0 };
            let mv = search::choose(&view, state.legal(), deals, &None);
            let name = moves::name(mv);

            if state.to_move == 0 {
                turns += 1;
                assert_eq!(
                    (&answer["next"], &answer["play"]),
                    (&json!("me"), &json!(name)),
                    "{answer}"
                );
                assert!(answer["say"].is_string());
                let points = answer["points"].as_object().unwrap();
                assert!(points.is_empty() || points.contains_key(&name));
            } else if !secret {
                assert_eq!(
                    (&answer["next"], &answer["play"]),
                    (&json!(who), &Value::Null),
                    "{answer}"
                );
            }
            game.play(mv).unwrap();

            assert_eq!(answer.as_object().unwrap().len(), 9, "every answer has the same fields");

            // Nobody hears that someone else decides against doubling or new cards.
            if state.to_move == 0 {
                answer =
                    server.answer("/play", &json!({ "play": answer["play"] }).to_string()).unwrap();
            } else if !secret || mv != PASS {
                let news = json!({ "play": format!("{who} {name}") });
                answer = server.answer("/play", &news.to_string()).unwrap();
            }
            if game.state.deal > state.deal {
                assert_eq!((&answer["over"], &answer["next"]), (&json!(true), &Value::Null));
                for (seat, score) in SEATS.iter().zip(game.state.scores) {
                    assert_eq!(answer["scores"][seat], score);
                }
                if game.state.phase != Phase::Over {
                    assert_eq!(answer["owner"], SEATS[game.state.owner]);
                }
            }
            if mv == REDEAL {
                thrown += 1;
                assert_eq!(answer.as_object().unwrap().len(), 9);
                assert_eq!((&answer["next"], &answer["over"]), (&Value::Null, &json!(false)));
            }
            if game.state.phase != Phase::Over && (game.state.deal > state.deal || mv == REDEAL) {
                answer =
                    server.answer("/new", &json!({ "hand": hand(&game) }).to_string()).unwrap();
            }
        }
    }
    assert!(turns > 5000 && thrown > 3, "{turns} turns, {thrown} times new cards");
}

/// Sends every request in `README.md` and compares the answers.
#[test]
fn the_documentation_is_true() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../network.trix");
    let network = Network::new(&std::fs::read(file).unwrap()).unwrap();
    let mut game = Game::new(Some(Arc::new(network)), 500);
    let text = include_str!("../README.md").replace("\r\n", "\n");
    let mut requests = 0;
    for part in text.split("```http\nPOST ").skip(1) {
        let (request, rest) = part.split_once("\n```").unwrap();
        let (path, body) = request.split_once('\n').unwrap();
        let expected = rest.split_once("```json\n").unwrap().1.split_once("\n```").unwrap().0;
        let mut expected: Value = serde_json::from_str(expected).unwrap();
        let mut answer = game.answer(path, body).unwrap_or_else(|error| json!({ "error": error }));
        // Another processor may round the points in another way.
        for answer in [&mut expected, &mut answer] {
            if let Some(points) = answer.get_mut("points") {
                let mut moves: Vec<String> = points.as_object().unwrap().keys().cloned().collect();
                moves.sort();
                *points = json!(moves);
            }
        }
        assert_eq!(answer, expected, "{request}");
        requests += 1;
    }
    assert_eq!(requests, 8);
}

#[test]
fn the_documentation_needs_nothing_else() {
    let page = |path: &str| docs::page(path, "127.0.0.1:1234");
    for path in ["/docs", "/rules"] {
        let (kind, html) = page(path).unwrap();
        assert_eq!(kind, "text/html; charset=utf-8");
        let links: Vec<&str> =
            html.split("href=\"").skip(1).map(|rest| rest.split('"').next().unwrap()).collect();
        assert!(!links.is_empty());
        for link in links {
            let found = match link.strip_prefix('#') {
                Some(name) => html.contains(&format!("id=\"{name}\"")),
                None => link.starts_with("https://") || page(link).is_some(),
            };
            assert!(found, "{path} has a link to {link}");
        }
        let (kind, text) = page(&format!("{path}.md")).unwrap();
        assert_eq!(kind, "text/markdown; charset=utf-8");
        assert!(text.starts_with("# ") && !text.contains("(../"));
    }
    assert_eq!(page("/play"), None);
}

/// A game in which left has led the king of clubs to queens.
fn started() -> Game {
    let mut game = Game::new(None, 0);
    let hand = "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C";
    game.answer("/new", &json!({ "hand": hand, "owner": "left" }).to_string()).unwrap();
    game.answer("/play", r#"{"play": ["left queens", "me pass", "left KC"]}"#).unwrap();
    game
}

#[test]
fn a_mistake_changes_nothing() {
    let mut game = started();
    let before = game.answer("/", "").unwrap();
    assert_eq!(before["table"], "Queens in left's kingdom. Trick 1: left KC.");
    let mut error = |path: &str, body: &str| {
        let error = game.answer(path, body).unwrap_err();
        assert_eq!(game.answer("/", "").unwrap(), before);
        error
    };
    assert_eq!(error("/play", r#"{"play": "left 3C"}"#), "me is next, not left");
    assert_eq!(error("/play", r#"{"play": "5H"}"#), "you never had 5H");
    assert_eq!(error("/play", r#"{"play": "8H"}"#), "you could not play 8H");
    assert_eq!(error("/play", r#"{"play": "me 5C, right KC"}"#), "KC is there twice");
    assert_eq!(
        error("/play", r#"{"play": "right double QS"}"#),
        "nobody can double after the first card"
    );
    assert_eq!(error("/play", r#"{"play": "right"}"#), "the card is missing at the end");
    assert_eq!(error("/new", r#"{"hand": "2C 3C"}"#), "the hand has 2 cards, not 13");
    assert!(error("/play", "left KC").starts_with("bad JSON"));
    assert!(error("/play", r#"{"card": "KC"}"#).starts_with("say what was played"));
    assert!(error("/hello", "{}").starts_with("there is no /hello"));
}

#[test]
fn doubling_is_one_turn() {
    let hand = "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C";
    let new = json!({ "hand": hand, "owner": "left" }).to_string();
    let after = |requests: &[&str]| {
        let mut game = Game::new(None, 0);
        let mut answer = game.answer("/new", &new).unwrap();
        for request in requests {
            answer = game.answer("/play", &json!({ "play": request }).to_string()).unwrap();
        }
        answer
    };
    let one_by_one =
        after(&["left queens", "left double QC", "me pass", "right double QS", "left KC"]);
    assert_eq!(one_by_one["next"], "me");
    for doubles in [
        "left double QC, me pass, right double QS",
        "right double QS, left double QC, me pass",
        "across pass, right double QS, me pass, left double QC",
    ] {
        assert_eq!(after(&["left queens", doubles, "left KC"]), one_by_one);
        assert_eq!(after(&["left queens", &format!("{doubles}, left KC")]), one_by_one);
        assert_eq!(after(&[&format!("left queens, {doubles}, left KC")]), one_by_one);
    }
    // In Trix, the order of the passes counts.
    let passes = after(&["left trix", "left JD, me JC, right pass, across pass, left TD"]);
    assert_eq!(passes["next"], "me");
}

#[test]
fn undo_takes_back_the_last_request() {
    let mut game = started();
    let before = game.answer("/", "").unwrap();
    let after = game.answer("/play", r#"{"play": "me 7C, right 3C, across 8C, left 5D"}"#).unwrap();
    assert_eq!(after["table"], "Queens in left's kingdom. Trick 2: left 5D.");
    assert_eq!(game.answer("/undo", "").unwrap(), before);
    game.answer("/undo", "").unwrap();
    assert_eq!(game.answer("/", "").unwrap()["table"], "Left chooses the contract.");
    game.answer("/undo", "").unwrap();
    assert_eq!(game.answer("/undo", "").unwrap_err(), "there is nothing to take back");
}

#[test]
fn it_answers_over_http() {
    let mut command = Command::new(env!("CARGO_BIN_EXE_server"));
    let mut server = command.args(["simple", "0"]).stdout(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(server.stdout.as_mut().unwrap()).read_line(&mut line).unwrap();
    let address = line.split(['/', ' ']).find(|word| word.starts_with("127.0.0.1:")).unwrap();
    let address = address.trim_end_matches('.').to_string();
    let send = |method: &str, path: &str, body: &str| -> (String, Value) {
        let mut stream = TcpStream::connect(&address).unwrap();
        let length = body.len();
        let head = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n");
        write!(stream, "{head}Content-Length: {length}\r\n\r\n{body}").unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().into(), serde_json::from_str(body).unwrap())
    };
    let new = r#"{"hand": "2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C", "owner": "left"}"#;
    let (nothing, chooses) = (send("GET", "/", ""), send("POST", "/new", new));
    let wrong = send("POST", "/play", r#"{"play": "KC"}"#);
    let asked = send("POST", "/play", r#"{"play": "queens"}"#);
    let turn = send("POST", "/play", r#"{"play": "left KC"}"#);
    let get = send("GET", "/play", "");
    let unknown = send("GET", "/help", "");
    let mut stream = TcpStream::connect(&address).unwrap();
    write!(stream, "GET /docs HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
    let mut page = String::new();
    stream.read_to_string(&mut page).unwrap();
    server.kill().unwrap();
    server.wait().unwrap();
    assert_eq!((nothing.0.as_str(), &nothing.1["next"]), ("200", &Value::Null));
    assert_eq!((chooses.0.as_str(), &chooses.1["next"]), ("200", &json!("left")));
    assert_eq!((wrong.0.as_str(), wrong.1["error"].is_string()), ("400", true));
    assert_eq!((asked.0.as_str(), &asked.1["play"]), ("200", &json!("double QH")));
    assert_eq!(asked.1["say"], "Double the queen of hearts.");
    assert_eq!((turn.0.as_str(), &turn.1["next"]), ("200", &json!("me")));
    assert_eq!(get.0, "400");
    assert_eq!(unknown.0, "400");
    for answer in [&get.1, &unknown.1] {
        assert!(answer["error"].as_str().unwrap().contains("/docs"), "{answer}");
    }
    assert!(page.starts_with("HTTP/1.1 200") && page.contains("Content-Type: text/html"));
    assert!(page.contains(&address));
    assert!(!page.contains("127.0.0.1:8000"), "the examples name the port of this server");
}
