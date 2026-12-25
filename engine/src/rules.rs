use crate::cards::{Cards, DIAMONDS, KING_OF_HEARTS, QUEENS, bit};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Contract {
    King,
    Queens,
    Diamonds,
    Ltoosh,
    Trix,
}

impl Contract {
    pub const ALL: [Contract; 5] =
        [Contract::King, Contract::Queens, Contract::Diamonds, Contract::Ltoosh, Contract::Trix];

    pub fn name(self) -> &'static str {
        match self {
            Contract::King => "king",
            Contract::Queens => "queens",
            Contract::Diamonds => "diamonds",
            Contract::Ltoosh => "ltoosh",
            Contract::Trix => "trix",
        }
    }

    /// The cards that cost points. None in Ltoosh, where tricks do, and none in Trix.
    pub fn penalty_cards(self) -> Cards {
        match self {
            Contract::King => bit(KING_OF_HEARTS),
            Contract::Queens => QUEENS,
            Contract::Diamonds => DIAMONDS,
            Contract::Ltoosh | Contract::Trix => 0,
        }
    }

    /// The cards that may be doubled.
    pub fn doubling_cards(self) -> Cards {
        match self {
            Contract::King | Contract::Queens => self.penalty_cards(),
            _ => 0,
        }
    }
}

/// House rules. `RULES.md` explains each switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// K♥ and queens can be doubled.
    pub doubling: bool,
    /// The same order of contracts in every kingdom, or `None` to let the owner pick.
    pub contract_order: Option<[Contract; 5]>,
    /// In King of Hearts, hearts may be led at any time.
    pub free_heart_leads: bool,
    /// A player who cannot follow suit must throw a penalty card if they hold one.
    pub forced_discard: bool,
    /// Winning your own doubled card on someone else's lead costs double and pays that leader.
    pub own_double_pays_leader: bool,
    /// Diamonds cost 15 each and tricks 10 each, instead of 10 and 15.
    pub swapped_points: bool,
    /// A player with a terrible hand may demand new cards in Trix.
    pub redeal: bool,
    /// A deal ends as soon as no points are left to win.
    pub stop_early: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Rules {
            doubling: true,
            contract_order: None,
            free_heart_leads: false,
            forced_discard: false,
            own_double_pays_leader: true,
            swapped_points: false,
            redeal: true,
            stop_early: true,
        }
    }
}
