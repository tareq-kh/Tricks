//! Follows a game at a real table and says what to play.
//!
//! Other programs send the player's hand once per deal, and then only what is new. [`Game`]
//! remembers the rest: who is next, what has been played, whose kingdom it is and the scores.

#![forbid(unsafe_code)]

pub mod docs;

use serde_json::{Map, Value, json};
use trix_bots::search::{self, Guide, Search};
use trix_bots::words::{self, SEATS};
use trix_engine::cards::{TWOS, bit};
use trix_engine::moves::{self, Move};
use trix_engine::{Contract, Phase, Position, View};

pub struct Game {
    guide: Guide,
    /// How many deals it imagines before it answers.
    deals: u32,
    now: Table,
    /// How it was before each request, to go back.
    past: Vec<Table>,
}

#[derive(Clone, Default)]
struct Table {
    /// The owner of this deal, or of the next one after it is over.
    owner: Option<usize>,
    /// The contracts played in the owner's kingdom, one bit each.
    used: u8,
    scores: [i32; 4],
    /// None while the player has no cards.
    position: Option<Position>,
}

impl Game {
    pub fn new(guide: Guide, deals: u32) -> Game {
        Game { guide, deals, now: Table::default(), past: Vec::new() }
    }

    /// Answers a request. The error says what is wrong, and then nothing has changed.
    pub fn answer(&mut self, path: &str, body: &str) -> Result<Value, String> {
        let body: Value = match body.trim() {
            "" => json!({}),
            text => serde_json::from_str(text).map_err(|error| format!("bad JSON: {error}"))?,
        };
        let table = match path {
            "/" => return self.look(&self.now),
            "/new" => self.now.start(&body)?,
            "/play" => self.now.play(&body)?,
            "/undo" => {
                self.now = self.past.pop().ok_or("there is nothing to take back")?;
                return self.look(&self.now);
            }
            _ => {
                return Err(format!(
                    "there is no {path}: use /, /new, /play or /undo. /docs explains them"
                ));
            }
        };
        let answer = self.look(&table)?;
        self.past.push(std::mem::replace(&mut self.now, table));
        Ok(answer)
    }

    /// Where the game is, and what to play if it is the player's turn.
    fn look(&self, table: &Table) -> Result<Value, String> {
        let scores: Map<String, Value> = SEATS
            .iter()
            .zip(table.scores)
            .map(|(seat, score)| (seat.to_string(), score.into()))
            .collect();
        // Every answer has the same fields. Without a next player, the server needs a new hand.
        let mut answer = json!({
            "next": null,
            "play": null,
            "say": null,
            "points": {},
            "table": "Send your 13 cards to /new. /docs explains how.",
            "hand": [],
            "over": false,
            "owner": table.owner.map(|owner| SEATS[owner]),
            "scores": scores,
        });
        let Some(position) = &table.position else {
            return Ok(answer);
        };
        let (view, legal) = position.view()?;
        answer["table"] = words::table(&view).into();
        answer["hand"] = trix_engine::cards::each(view.hand).map(moves::name).collect();
        answer["over"] = (view.phase == Phase::Deal).into();
        if view.phase != Phase::Deal {
            answer["next"] = SEATS[view.to_move].into();
        }
        if legal != 0 {
            let (best, points) = self.think(&view, legal);
            answer["play"] = moves::name(best).into();
            answer["say"] = words::spoken(&view, best).into();
            answer["points"] = points.into();
        }
        Ok(answer)
    }

    /// The best move, and the points to expect from each one, the best first.
    fn think(&self, view: &View, legal: u64) -> (Move, Map<String, Value>) {
        let asked = matches!(view.phase, Phase::Double | Phase::Redeal);
        if self.deals == 0 || legal.count_ones() == 1 || asked {
            return (search::choose(view, legal, 0, &self.guide), Map::new());
        }
        let mut search = Search::new(view, legal, self.guide.clone());
        search.think(self.deals);
        let mut points: Vec<(Move, f64)> = search.points().collect();
        points.sort_by(|a, b| b.1.total_cmp(&a.1));
        let round = |points: f64| (points * 10.0).round() / 10.0;
        let points = points.into_iter().map(|(mv, value)| (moves::name(mv), round(value).into()));
        (search.best(), points.collect())
    }
}

impl Table {
    /// A new deal. Whoever has sent the last one too needs only the hand.
    fn start(&self, body: &Value) -> Result<Table, String> {
        let mut table = self.clone();
        let first = body["first"].as_bool().unwrap_or(false);
        if first {
            table = Table::default();
        }
        let owner = texts(&body["owner"])?;
        if !owner.is_empty() {
            let owner = Some(words::seat(&owner.concat())?);
            if owner != table.owner {
                (table.owner, table.used) = (owner, 0);
            }
        }
        if !body["used"].is_null() {
            let used = texts(&body["used"])?;
            let bits = used.iter().map(|word| Ok(1 << words::contract(word)? as u8));
            table.used = bits.collect::<Result<Vec<u8>, String>>()?.iter().fold(0, |a, b| a | b);
        }
        let hand = words::card_set(&texts(&body["hand"])?)?;
        if hand.count_ones() != 13 {
            return Err(format!("the hand has {} cards, not 13", hand.count_ones()));
        }
        let owner = table.owner.ok_or("the owner is missing: whose kingdom is it?")?;
        table.position =
            Some(Position { first, owner, used: table.used, hand, ..Position::default() });
        Ok(table)
    }

    /// One or more things that happened, such as `left KC` or `queens`.
    fn play(&self, body: &Value) -> Result<Table, String> {
        let mut table = self.clone();
        let words = texts(&body["play"])?;
        if words.is_empty() {
            return Err("say what was played, such as {\"play\": \"left KC\"}".into());
        }
        let mut events: Vec<(Option<usize>, &str, bool)> = Vec::new();
        let (mut who, mut double) = (None, false);
        for word in &words {
            if let Ok(seat) = words::seat(word) {
                (who, double) = (Some(seat), false);
            } else if word.starts_with("double") {
                double = true;
            } else {
                events.push((who, word, double));
                (who, double) = (None, false);
            }
        }
        if who.is_some() || double {
            return Err("the card is missing at the end".into());
        }
        // Doubling is one turn, so its order makes no difference. What the player does comes first,
        // because the others may only have doubled after that.
        let doubling = |event: &(_, &str, bool)| event.2 || event.1 == "pass";
        for turn in events.chunk_by_mut(|a, b| doubling(a) == doubling(b)) {
            if turn.iter().any(|event| event.2) {
                turn.sort_by_key(|event| event.0.unwrap_or(0) != 0);
            }
        }
        for (who, word, double) in events {
            table.happen(who, word, double)?;
        }
        Ok(table)
    }

    fn happen(&mut self, who: Option<usize>, word: &str, double: bool) -> Result<(), String> {
        let position = self.position.as_mut().ok_or("send your 13 cards to /new first")?;
        let mut view = position.view()?.0;
        if view.phase == Phase::Deal {
            return Err("this deal is over: send your next 13 cards to /new".into());
        }
        let asked = matches!(view.phase, Phase::Double | Phase::Redeal);
        if position.contract.is_none() {
            wait_for(who, view.to_move)?;
            position.contract = Some(words::contract(word)?);
        } else if double {
            if !position.moves.is_empty() {
                return Err("nobody can double after the first card".into());
            }
            position.doubled[who.unwrap_or(0)] |= bit(words::card(word)?);
        } else if word == "redeal" {
            if position.contract != Some(Contract::Trix) || !position.moves.is_empty() {
                return Err("new cards are only for the start of trix".into());
            }
            self.position = None;
            return Ok(());
        } else if word == "pass" && asked && who.unwrap_or(0) == 0 {
            position.kept |= view.asked.map_or(TWOS, bit);
        } else if word == "pass"
            && position.moves.is_empty()
            && position.contract != Some(Contract::Trix)
        {
            // Someone else says that they do not double.
        } else {
            let card = words::played(word)?;
            if asked {
                // The game goes on, so the player has not doubled.
                position.kept = position.hand;
                view = position.view()?.0;
            }
            wait_for(who, view.to_move)?;
            position.moves.push(card);
        }

        let view = position.view()?.0;
        if view.phase == Phase::Deal {
            (0..4).for_each(|seat| self.scores[seat] += view.points[seat]);
            self.used |= position.contract.map_or(0, |contract| 1 << contract as u8);
            if self.used == 0b11111 {
                (self.owner, self.used) = (self.owner.map(|owner| (owner + 1) % 4), 0);
            }
        }
        Ok(())
    }
}

/// Whether both sides agree on who is next.
fn wait_for(who: Option<usize>, next: usize) -> Result<(), String> {
    match who {
        Some(who) if who != next => Err(format!("{} is next, not {}", SEATS[next], SEATS[who])),
        _ => Ok(()),
    }
}

/// The words of a text or of a list of texts.
fn texts(value: &Value) -> Result<Vec<String>, String> {
    let split = |text: &str| -> Vec<String> {
        let words = text.split(|c: char| c.is_whitespace() || ",;:".contains(c));
        words.filter(|word| !word.is_empty()).map(str::to_lowercase).collect()
    };
    match value {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(split(text)),
        Value::Array(list) => {
            let words = list.iter().map(texts).collect::<Result<Vec<_>, _>>()?;
            Ok(words.concat())
        }
        _ => Err(format!("{value} should be a text or a list of texts")),
    }
}
