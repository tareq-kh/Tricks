//! The rules of Trix, exactly as written in `RULES.md`.
//!
//! [`State`] is the whole game at one moment and can be copied cheaply. [`Match`] adds dealing
//! from a seed, a record of every move and the score sheet. [`View`] is what one player may know.
//! [`Position`] gives that view at a real table, where nobody sees the other hands.

#![forbid(unsafe_code)]

pub mod cards;
pub mod moves;

mod dealer;
mod game;
mod position;
mod rules;
mod state;
mod view;

pub use dealer::{Random, shuffle};
pub use game::{DealResult, Match};
pub use position::Position;
pub use rules::{Contract, Rules};
pub use state::{DEALS, Error, Phase, State};
pub use view::View;
