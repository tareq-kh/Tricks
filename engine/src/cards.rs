//! Cards and sets of cards.

/// A card is `rank * 4 + suit`: ranks 0 to 12 are 2 to ace, suits 0 to 3 are clubs, diamonds,
/// hearts and spades. OpenSpiel numbers its cards the same way.
pub type Card = u8;

/// A set of cards. Bit `c` is set when card `c` is in the set.
pub type Cards = u64;

pub const DECK: Cards = (1 << 52) - 1;
pub const CLUBS: Cards = 0x1_1111_1111_1111;
pub const DIAMONDS: Cards = CLUBS << 1;
pub const HEARTS: Cards = CLUBS << 2;
pub const SPADES: Cards = CLUBS << 3;
pub const TWOS: Cards = 0xF;
pub const JACKS: Cards = 0xF << 36;
pub const QUEENS: Cards = 0xF << 40;
pub const SEVEN_OF_HEARTS: Card = 22;
pub const KING_OF_HEARTS: Card = 46;

const RANK_NAMES: &[u8; 13] = b"23456789TJQKA";
const SUIT_NAMES: &[u8; 4] = b"CDHS";

pub const fn suit(card: Card) -> u8 {
    card & 3
}

pub const fn bit(card: Card) -> Cards {
    1 << card
}

/// Every card of a suit.
pub const fn suit_cards(suit: u8) -> Cards {
    CLUBS << suit
}

/// The cards of a set, lowest first.
pub fn each(mut cards: Cards) -> impl Iterator<Item = Card> {
    std::iter::from_fn(move || {
        let card = cards.trailing_zeros() as Card;
        (cards != 0).then(|| {
            cards &= cards - 1;
            card
        })
    })
}

/// The short name of a card, such as `7H`, `TS` or `KD`.
pub fn name(card: Card) -> String {
    let rank = RANK_NAMES[(card >> 2) as usize] as char;
    let suit = SUIT_NAMES[suit(card) as usize] as char;
    format!("{rank}{suit}")
}

/// The card with this short name.
pub fn parse(name: &str) -> Option<Card> {
    let &[rank, suit] = name.as_bytes() else {
        return None;
    };
    let rank = RANK_NAMES.iter().position(|&r| r == rank)?;
    let suit = SUIT_NAMES.iter().position(|&s| s == suit)?;
    Some((rank * 4 + suit) as Card)
}
