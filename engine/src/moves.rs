//! The 64 moves of the game, numbered so that a set of moves fits in one `u64`.
//!
//! | Moves | Meaning |
//! | --- | --- |
//! | 0 to 51 | play or lay that card |
//! | 52 | pass: nothing to lay, or no to a double or to new cards |
//! | 53 to 57 | choose a contract |
//! | 58 to 62 | double K♥, Q♣, Q♦, Q♥ or Q♠ |
//! | 63 | demand new cards |

use crate::cards::{self, Card, KING_OF_HEARTS};
use crate::rules::Contract;

pub type Move = u8;

pub const PASS: Move = 52;
pub const CHOOSE: Move = 53;
pub const DOUBLE: Move = 58;
pub const REDEAL: Move = 63;

/// The cards that can be doubled, in the order of their moves.
const CAN_DOUBLE: [Card; 5] = [KING_OF_HEARTS, 40, 41, 42, 43];

/// The move that doubles this card, which must be K♥ or a queen.
pub fn double(card: Card) -> Move {
    if card == KING_OF_HEARTS { DOUBLE } else { DOUBLE + 1 + (card - 40) }
}

/// A move's name, such as `7H`, `pass`, `trix`, `double KH` or `redeal`.
pub fn name(mv: Move) -> String {
    match mv {
        0..PASS => cards::name(mv),
        PASS => "pass".into(),
        CHOOSE..DOUBLE => Contract::ALL[(mv - CHOOSE) as usize].name().into(),
        DOUBLE..REDEAL => format!("double {}", cards::name(CAN_DOUBLE[(mv - DOUBLE) as usize])),
        _ => "redeal".into(),
    }
}

/// The move with this name.
pub fn parse(text: &str) -> Option<Move> {
    (0..64).find(|&mv| name(mv) == text)
}
