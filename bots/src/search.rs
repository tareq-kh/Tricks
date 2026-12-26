//! A player that thinks ahead.
//!
//! It deals the cards it cannot see, so that they fit what it knows and explain what the others
//! did. Then it plays that deal to its end once for each of its moves. After many such deals, it
//! makes the move that brought the most points on average.
//!
//! A guide plays these deals: the rule-based player or a network. With a network, the others play
//! like whichever of the two they have played like so far.

use std::sync::Arc;

use trix_engine::cards::{bit, each, suit_cards};
use trix_engine::moves::Move;
use trix_engine::{Phase, View};

use crate::belief::Belief;
use crate::inputs::History;
use crate::network::{Memory, Network};
use crate::simple;
use crate::table::finish;

/// The guide's move stands unless another one is better by this many standard errors. After few
/// deals, the guide knows better.
const DOUBT: f64 = 0.5;

/// Who plays the deals to their end: a network, or the rule-based player without one.
pub type Guide = Option<Arc<Network>>;

/// The move this player makes after playing out this many deals. Without any, it is the guide's.
///
/// Questions about doubling and new cards get the guide's answer at once. That is just as good,
/// and a pause would tell the others who is being asked.
pub fn choose(view: &View, legal: u64, deals: u32, guide: &Guide) -> Move {
    if deals == 0 || matches!(view.phase, Phase::Double | Phase::Redeal) {
        return ask(guide, view, legal);
    }
    let mut search = Search::new(view, legal, guide.clone());
    if search.candidates.len() > 1 {
        search.think(deals);
    }
    search.best()
}

fn ask(guide: &Guide, view: &View, legal: u64) -> Move {
    match guide {
        Some(network) => network.choose(view, legal),
        None => simple::choose(view, legal),
    }
}

/// What a player finds out about its moves in one turn. The same turn always gives the same result.
pub struct Search {
    view: View,
    legal: u64,
    guide: Guide,
    history: History,
    memory: Memory,
    belief: Belief,
    /// The first one holds the guide's move.
    candidates: Vec<Candidate>,
    /// How many deals have been played out.
    deals: u32,
}

/// Moves that amount to the same, and how they did.
struct Candidate {
    moves: u64,
    /// The points of all deals together.
    points: f64,
    /// How far each deal was from the first candidate's, squared, all deals together.
    squares: f64,
}

impl Search {
    pub fn new(view: &View, legal: u64, guide: Guide) -> Search {
        let favourite = bit(ask(&guide, view, legal));
        let mut groups = alike(view, legal);
        groups.sort_by_key(|moves| moves & favourite == 0);
        let candidate = |moves| Candidate { moves, points: 0.0, squares: 0.0 };
        Search {
            view: view.clone(),
            legal,
            guide: guide.clone(),
            history: History::new(view),
            memory: Memory::default(),
            belief: Belief::new(view, guide),
            candidates: groups.into_iter().map(candidate).collect(),
            deals: 0,
        }
    }

    /// Plays out this many more deals.
    pub fn think(&mut self, deals: u32) {
        let network = self.guide.as_deref();
        let compare = matches!(self.view.phase, Phase::Choose | Phase::Redeal);
        for _ in 0..deals {
            let (hands, networks) = self.belief.deal();
            let start = self.view.state(hands);
            let players = networks.map(|is_network| network.filter(|_| is_network));
            let mut first = None;
            for candidate in &mut self.candidates {
                let mv = lowest(candidate.moves);
                let end = finish(&players, start, self.history, &mut self.memory, mv);
                let mut points = f64::from(end[self.view.seat]);
                if compare {
                    // Everyone has 0 points in a deal that is thrown in, so it counts as average.
                    points -= f64::from(end.iter().sum::<i32>()) / 4.0;
                }
                if let (Phase::Choose, Some(network)) = (self.view.phase, network) {
                    points += f64::from(network.later(self.legal, mv));
                }
                let lead = points - *first.get_or_insert(points);
                candidate.points += points;
                candidate.squares += lead * lead;
            }
        }
        self.deals += deals;
    }

    /// The best move so far.
    pub fn best(&self) -> Move {
        let deals = f64::from(self.deals.max(1));
        let first = &self.candidates[0];
        let is_better = |candidate: &&Candidate| {
            let gain = (candidate.points - first.points) / deals;
            let variance = (candidate.squares / deals - gain * gain).max(0.0);
            gain > DOUBT * (variance / deals).sqrt()
        };
        let better = self.candidates[1..].iter().filter(is_better);
        lowest(better.max_by(|a, b| a.points.total_cmp(&b.points)).unwrap_or(first).moves)
    }

    /// The legal moves, and the points that each one brought on average.
    ///
    /// For a card or a double, these are this player's points in the whole deal. For a contract or
    /// new cards, they say how much better than the average of all four players it went, because
    /// the owner has to play every contract sooner or later.
    pub fn points(&self) -> impl Iterator<Item = (Move, f64)> {
        let deals = f64::from(self.deals.max(1));
        self.candidates.iter().flat_map(move |candidate| {
            each(candidate.moves).map(move |mv| (mv, candidate.points / deals))
        })
    }
}

/// Sorts the legal moves into groups that amount to the same. In a trick, those are the cards of a
/// suit that no other card comes between. K♥ and queens stay alone where they cost points.
pub(crate) fn alike(view: &View, legal: u64) -> Vec<u64> {
    let Some(contract) = view.contract.filter(|_| view.phase == Phase::Tricks) else {
        return each(legal).map(bit).collect();
    };
    let trick = view.trick.iter().fold(0, |all, &(_, card)| all | bit(card));
    let apart = view.unseen() | trick | contract.doubling_cards();
    let mut groups = Vec::new();
    for suit in 0..4 {
        let mut group = 0;
        for card in each(suit_cards(suit)) {
            if apart & bit(card) != 0 {
                groups.extend([group, legal & bit(card)]);
                group = 0;
            } else {
                group |= legal & bit(card);
            }
        }
        groups.push(group);
    }
    groups.retain(|&group| group != 0);
    groups
}

fn lowest(set: u64) -> u8 {
    set.trailing_zeros() as u8
}

#[cfg(test)]
mod tests {
    use trix_engine::cards::Card;
    use trix_engine::{Match, Random, Rules, State};

    use super::*;

    #[test]
    fn cards_in_one_group_are_the_same() {
        let mut random = Random::new([7, 8, 9]);
        let mut pairs = 0;
        for seed in 0..30 {
            let mut game = Match::new(Some(seed), Rules::default());
            while game.state.phase != Phase::Over {
                let (view, legal) = (game.view(game.state.to_move), game.state.legal());
                for group in alike(&view, legal) {
                    let (one, two) = (lowest(group), 63 - group.leading_zeros() as Card);
                    if one != two {
                        play_mirrored(game.state, one, two, &mut random);
                        pairs += 1;
                    }
                }
                game.play(simple::choose(&view, legal)).unwrap();
            }
        }
        assert!(pairs > 5000, "only {pairs}");
    }

    /// Plays one card here and the other one there. Whatever happens next, the two games must stay
    /// the same, except that these two cards have changed places.
    fn play_mirrored(start: State, one: Card, two: Card, random: &mut Random) {
        let swap = |mv| {
            if mv == one {
                two
            } else if mv == two {
                one
            } else {
                mv
            }
        };
        let (mut here, mut there) = (start, start);
        let mut mv = one;
        while !matches!(here.phase, Phase::Deal | Phase::Over) {
            here.play(mv).unwrap();
            there.play(swap(mv)).unwrap();
            let legal = here.legal();
            if legal != 0 {
                mv = each(legal).nth(random.below(legal.count_ones().into()) as usize).unwrap();
            }
        }
        assert_eq!(here.points, there.points);
    }
}
