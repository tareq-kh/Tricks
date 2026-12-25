//! Four players who can play a deal to its end.

use trix_engine::moves::Move;
use trix_engine::{Phase, State, View};

use crate::inputs::History;
use crate::network::{Memory, Network};
use crate::simple;

/// Who sits in each seat: a network, or the rule-based player where there is none.
pub type Players<'a> = [Option<&'a Network>; 4];

/// What the seat to move does.
pub fn choose(players: &Players, state: &State, history: &History, memory: &mut Memory) -> Move {
    let legal = state.legal();
    if legal.count_ones() == 1 {
        return legal.trailing_zeros() as Move;
    }
    let view = View::new(state, state.to_move, &[]);
    match players[state.to_move] {
        Some(network) => network.best(&view, history, legal, memory),
        None => simple::choose(&view, legal),
    }
}

/// The points of the four seats at the end of the deal, if the seat to move makes this move and
/// everyone plays on.
pub fn finish(
    players: &Players,
    mut state: State,
    mut history: History,
    memory: &mut Memory,
    mut mv: Move,
) -> [i32; 4] {
    loop {
        history.add(&state, mv);
        state.play(mv).expect("players follow the rules");
        if matches!(state.phase, Phase::Deal | Phase::Over) {
            return state.points;
        }
        mv = choose(players, &state, &history, memory);
    }
}
