//! Players that no other player here was built for.
//!
//! Each one has its own habits, drawn at random. It looks only at its hand and at the table, does
//! not count cards, and may be careless. They show how someone does against people it has never met.
//! That works only as long as nobody learns from them, or is tuned to beat them.

use trix_engine::cards::{Card, bit, each, suit, suit_cards};
use trix_engine::moves::{CHOOSE, DOUBLE, Move, PASS, REDEAL};
use trix_engine::{Contract, Random, View};

/// The habits. The larger one of these numbers is, the more it matters to this player.
pub struct Stranger {
    /// How much it likes each card, suit and contract, for no good reason.
    cards: [f64; 52],
    suits: [f64; 4],
    contracts: [f64; 5],
    /// Leading high cards, or low ones below zero.
    lead_high: f64,
    /// Leading from short suits, or from long ones below zero.
    lead_short: f64,
    /// Not taking a trick.
    duck: f64,
    /// Not taking the penalties in it.
    save: f64,
    /// Taking a trick with a high card, if it has to be.
    take_high: f64,
    /// Getting rid of high cards, of penalties, and of short suits.
    drop_high: f64,
    drop_penalty: f64,
    drop_short: f64,
    /// In Trix: making room for its own cards, and not for those of others.
    open_own: f64,
    open_others: f64,
    /// Laying aces and twos early, and jacks.
    ends: f64,
    jacks: f64,
    /// How many lower cards of the suit it needs to double a card.
    guards: u32,
    /// How often it makes any legal move.
    careless: f64,
}

impl Stranger {
    /// The same seed always leads to the same habits.
    pub fn new(seed: [u64; 3]) -> Stranger {
        let mut random = Random::new(seed);
        let mut between = |low: f64, high: f64| low + (high - low) * random.unit();
        let taste = between(0.0, 0.6);
        Stranger {
            cards: std::array::from_fn(|_| taste * between(-1.0, 1.0)),
            suits: std::array::from_fn(|_| taste * between(-1.0, 1.0)),
            contracts: std::array::from_fn(|_| between(-1.0, 1.0)),
            lead_high: between(-3.0, 1.0),
            lead_short: between(-1.0, 2.0),
            duck: between(0.5, 3.0),
            save: between(0.5, 3.0),
            take_high: between(-1.0, 3.0),
            drop_high: between(0.0, 3.0),
            drop_penalty: between(1.0, 5.0),
            drop_short: between(-0.5, 2.0),
            open_own: between(0.3, 2.0),
            open_others: between(0.0, 1.0),
            ends: between(-0.5, 1.5),
            jacks: between(-1.5, 1.5),
            guards: between(0.0, 5.0) as u32,
            careless: between(-0.1, 0.2).max(0.0),
        }
    }

    pub fn choose(&self, view: &View, legal: u64, random: &mut Random) -> Move {
        if random.unit() < self.careless {
            let skip = random.below(legal.count_ones().into()) as usize;
            return each(legal).nth(skip).expect("someone has to move");
        }
        let likes = |mv: Move| self.likes(view, mv);
        each(legal).max_by(|&a, &b| likes(a).total_cmp(&likes(b))).expect("someone has to move")
    }

    /// How much it likes a move.
    fn likes(&self, view: &View, mv: Move) -> f64 {
        match (mv, view.contract) {
            (PASS, _) => 0.0,
            (REDEAL, _) => 1.0,
            (DOUBLE..REDEAL, _) => {
                let card = view.asked.expect("only this card can be doubled");
                let lower = view.hand & suit_cards(suit(card)) & (bit(card) - 1);
                if lower.count_ones() >= self.guards { 1.0 } else { -1.0 }
            }
            (_, None) => self.contract(view, Contract::ALL[usize::from(mv - CHOOSE)]),
            (_, Some(Contract::Trix)) => self.lay(view, mv),
            (_, Some(contract)) => self.play(view, mv, contract),
        }
    }

    fn contract(&self, view: &View, contract: Contract) -> f64 {
        let cards = match contract {
            Contract::King => view.hand & suit_cards(2),
            Contract::Diamonds => view.hand & suit_cards(1),
            _ => view.hand,
        };
        let hand: f64 = match contract {
            // The closer to the jacks, the better.
            Contract::Trix => {
                each(cards).map(|card| 0.5 - (height(card) - 0.75).abs()).sum::<f64>() - 2.0
            }
            _ => each(cards).map(|card| 0.5 - height(card)).sum(),
        };
        self.contracts[contract as usize] + hand
    }

    /// A card for a trick.
    fn play(&self, view: &View, card: Card, contract: Contract) -> f64 {
        let penalties = contract.penalty_cards();
        let penalty = f64::from(u8::from(penalties & bit(card) != 0));
        let short = 1.0 / f64::from((view.hand & suit_cards(suit(card))).count_ones());
        let Some(&(_, first)) = view.trick.first() else {
            return self.taste(card) + self.lead_high * height(card) + self.lead_short * short
                - self.drop_penalty * penalty;
        };
        let follows = |card: Card| suit(card) == suit(first);
        let trick = || view.trick.iter().map(|&(_, card)| card);
        let best = trick().filter(|&card| follows(card)).max();
        if follows(card) && best < Some(card) {
            // It takes the trick for now. The last player knows that it stays so.
            let caught = trick().filter(|&card| penalties & bit(card) != 0).count() as f64;
            let price = self.duck + self.save * (caught + penalty);
            let (sure, matters) =
                if view.trick.len() == 3 { (1.0, 1.0) } else { (0.4 + 0.6 * height(card), 0.3) };
            return self.taste(card) - price * sure + self.take_high * height(card) * matters;
        }
        let short = if follows(card) { 0.0 } else { short };
        self.taste(card)
            + self.drop_high * height(card)
            + self.drop_penalty * penalty
            + self.drop_short * short
    }

    /// A card for the layout of Trix.
    fn lay(&self, view: &View, card: Card) -> f64 {
        const JACK: Card = 9;
        let rank = card / 4;
        if rank == 0 || rank == 12 {
            return self.taste(card) + self.ends;
        }
        let mut likes = self.taste(card) + if rank == JACK { self.jacks } else { 0.0 };
        // The cards that wait behind this one. Behind a jack, there are two ways to go.
        let down = (suit(card)..card).step_by(4).rev().collect::<Vec<Card>>();
        let up = (card + 4..52).step_by(4).collect::<Vec<Card>>();
        for (way, open) in [(down, rank <= JACK), (up, rank >= JACK)] {
            if open {
                let own = |card: &&Card| view.hand & bit(**card) != 0;
                likes += self.open_own * way.iter().filter(own).count() as f64;
                likes -=
                    if way.first().is_some_and(|card| own(&card)) { 0.0 } else { self.open_others };
            }
        }
        likes
    }

    fn taste(&self, card: Card) -> f64 {
        self.cards[usize::from(card)] + self.suits[usize::from(suit(card))]
    }
}

/// From 0 for a two to 1 for an ace.
fn height(card: Card) -> f64 {
    f64::from(card / 4) / 12.0
}
