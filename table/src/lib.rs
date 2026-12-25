//! The game behind the page: one match, played with numbers and read back as JSON.
//!
//! The page deals by hand, so a finished deal stays on the table until the next one starts.
//! Everything is visible here. The page decides what to show, and the bots see only their view.

use std::cell::RefCell;

use trix_bots::search::Search;
use trix_bots::simple;
use trix_engine::cards::{Card, Cards, bit, each};
use trix_engine::moves::{self, Move};
use trix_engine::{Contract, DealResult, Match, Rules, shuffle};

struct Table {
    seed: u64,
    game: Match,
    /// For every move: who made it, in which deal, and out of how many legal ones.
    turns: Vec<[u32; 3]>,
    /// What the search bot found out about this turn, if it has started to think.
    search: Option<Search>,
    /// What `look` wrote last.
    text: String,
}

thread_local! {
    static TABLE: RefCell<Option<Table>> = const { RefCell::new(None) };
}

fn with<T>(act: impl FnOnce(&mut Table) -> T) -> T {
    TABLE.with_borrow_mut(|table| act(table.as_mut().expect("`start` comes first")))
}

/// Starts a match and waits for `deal`.
///
/// The switches are one bit each, in the order below. `order` is 0 for any order of contracts, or
/// has three bits for each of the five: its number plus one, the first contract lowest.
#[unsafe(no_mangle)]
pub extern "C" fn start(seed: u64, switches: u32, order: u32) {
    let on = |bit: u32| switches >> bit & 1 == 1;
    let nth = |i: usize| Contract::ALL[(order >> (3 * i) & 7) as usize - 1];
    let rules = Rules {
        doubling: on(0),
        contract_order: (order != 0).then(|| std::array::from_fn(nth)),
        free_heart_leads: on(1),
        forced_discard: on(2),
        own_double_pays_leader: on(3),
        swapped_points: on(4),
        redeal: on(5),
        stop_early: on(6),
    };
    let game = Match::new(None, rules);
    TABLE.set(Some(Table { seed, game, turns: vec![], search: None, text: String::new() }));
}

/// Deals the next cards. Says no if the match is not waiting for them.
#[unsafe(no_mangle)]
pub extern "C" fn deal() -> bool {
    with(|table| {
        let state = &table.game.state;
        let hands = shuffle(table.seed, state.deal, state.redeals);
        table.game.deal(hands).is_ok()
    })
}

/// Plays a move for the seat to move. Says no if it is not legal.
#[unsafe(no_mangle)]
pub extern "C" fn play(mv: Move) -> bool {
    with(|table| {
        let state = &table.game.state;
        let turn = [state.to_move as u32, state.deal.into(), state.legal().count_ones()];
        let legal = table.game.play(mv).is_ok();
        if legal {
            table.turns.push(turn);
            table.search = None;
        }
        legal
    })
}

/// What the rule-based player would do for the seat to move. Someone has to be to move.
#[unsafe(no_mangle)]
pub extern "C" fn simple_move() -> Move {
    with(|table| {
        let state = &table.game.state;
        simple::choose(&table.game.view(state.to_move), state.legal())
    })
}

/// Lets the search bot play out this many more deals for the seat to move, and returns what it
/// would do by now.
#[unsafe(no_mangle)]
pub extern "C" fn think(deals: u32) -> Move {
    with(|table| {
        let state = &table.game.state;
        let begin = || Search::new(&table.game.view(state.to_move), state.legal(), None);
        let search = table.search.get_or_insert_with(begin);
        search.think(deals);
        search.best()
    })
}

/// The points that the search bot expects from a legal move. `think` comes first.
#[unsafe(no_mangle)]
pub extern "C" fn expected(mv: Move) -> f64 {
    with(|table| {
        let mut points = table.search.iter().flat_map(Search::points);
        points.find(|&(other, _)| other == mv).map_or(f64::NAN, |(_, points)| points)
    })
}

/// Writes the match down as JSON and says where it starts. `length` says how long it is.
#[unsafe(no_mangle)]
pub extern "C" fn look() -> *const u8 {
    with(|table| {
        table.text = describe(table);
        table.text.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn length() -> usize {
    with(|table| table.text.len())
}

// Lists of numbers and of plain names look the same in Rust's debug format and in JSON.
fn describe(table: &Table) -> String {
    let game = &table.game;
    let state = &game.state;
    let played: Cards = game.plays.iter().map(|&(_, card)| bit(card)).sum();
    let hands = game.deals.last().map_or([0; 4], |hands| hands.map(|hand| hand & !played));
    let used = Contract::ALL.into_iter().filter(|&contract| state.used >> contract as u8 & 1 == 1);
    let number = |card: Option<Card>| card.map_or("null".into(), |card| card.to_string());
    let name = |contract: Option<Contract>| {
        contract.map_or("null".into(), |contract| format!("{:?}", contract.name()))
    };
    let fields = [
        ("phase", format!("{:?}", state.phase.name())),
        ("to_move", state.to_move.to_string()),
        ("legal", list(state.legal())),
        ("asked", number(state.asked())),
        ("deal", state.deal.to_string()),
        ("owner", state.owner.to_string()),
        ("contract", name(state.contract)),
        ("used", format!("{:?}", used.map(Contract::name).collect::<Vec<_>>())),
        ("scores", format!("{:?}", state.scores)),
        ("points", format!("{:?}", state.points)),
        ("hands", lists(hands)),
        ("doubled", lists(state.doubled)),
        ("captured", lists(state.captured)),
        (
            "plays",
            format!("{:?}", game.plays.iter().map(|&(s, c)| [s, c.into()]).collect::<Vec<_>>()),
        ),
        ("results", format!("[{}]", game.results.iter().map(line).collect::<Vec<_>>().join(","))),
        (
            "moves",
            format!("{:?}", game.moves.iter().map(|&mv| moves::name(mv)).collect::<Vec<_>>()),
        ),
        ("turns", format!("{:?}", table.turns)),
    ];
    object(&fields)
}

/// One line of the score sheet.
fn line(result: &DealResult) -> String {
    object(&[
        ("owner", result.owner.to_string()),
        ("contract", format!("{:?}", result.contract.name())),
        ("doubled", lists(result.doubled)),
        ("points", format!("{:?}", result.points)),
    ])
}

fn object(fields: &[(&str, String)]) -> String {
    let fields = fields.iter().map(|(name, value)| format!("{name:?}:{value}"));
    format!("{{{}}}", fields.collect::<Vec<_>>().join(","))
}

/// A set of cards or moves, as a list of their numbers.
fn list(set: u64) -> String {
    format!("{:?}", each(set).collect::<Vec<_>>())
}

fn lists(sets: [Cards; 4]) -> String {
    format!("[{}]", sets.map(list).join(","))
}
