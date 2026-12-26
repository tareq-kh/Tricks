//! What the other players probably hold.
//!
//! A player knows some things for certain, such as who cannot follow a suit. Everything else that
//! the others do is a hint: the contract they pick, a queen they do not double, the card they
//! throw away. [`Belief`] deals the hidden cards so that they fit what is certain, and it comes up
//! with each deal as often as that deal explains the hints.
//!
//! What a hint means depends on who gives it. So it also finds out how each of the others plays:
//! like the rule-based player or like a network, and how strictly.

use trix_engine::cards::{Card, Cards, bit, each};
use trix_engine::moves::{self, CHOOSE, Move, PASS};
use trix_engine::{Contract, Phase, Random, State, View};

use crate::inputs::History;
use crate::network::Memory;
use crate::search::Guide;
use crate::simple;

/// How many steps the walk takes from one deal to the next.
const STEPS: usize = 10;

/// A way to play.
struct Kind {
    /// Whether a network rates the moves. Otherwise, the rule-based player does.
    network: bool,
    /// A move that is rated this much worse than the best one is half as likely. A network counts
    /// in points. For the rule-based player, 1 is a usual difference between two moves.
    half: f64,
}

/// The ways to play that the others could have. The strict ones fit players who do not think ahead,
/// and the loose ones fit those who do. Without a network, everyone counts as the first kind.
const KINDS: [Kind; 4] = [
    Kind { network: false, half: 1.0 },
    Kind { network: false, half: 0.05 },
    Kind { network: true, half: 0.7 },
    Kind { network: true, half: 0.1 },
];

/// How likely something is for each kind of player.
type Chances = [f64; KINDS.len()];

/// Deals of the hidden cards that explain what the others did.
///
/// This is a walk from deal to deal, by the Metropolis method. Each step changes the last deal a
/// little and accepts the change if the others' choices are likely enough with it. In the long
/// run, the walk is at every deal as often as it should be.
pub struct Belief {
    view: View,
    guide: Guide,
    random: Random,
    dealer: Dealer,
    /// The match just before this deal.
    before: State,
    /// The cards each player has played in this deal.
    played: [Cards; 4],
    choices: Vec<Choice>,
    /// Where the walk is, and how likely the others' choices are with these hands.
    hands: [Cards; 4],
    likelihood: Likelihood,
}

/// For each player and each kind.
#[derive(Clone, Copy, Default)]
struct Likelihood {
    /// What they did before the first card.
    opening: [Chances; 4],
    /// The cards that they chose. This depends on no hidden hand but their own.
    cards: [Chances; 4],
}

/// A card that another player chose, and the table just before.
struct Choice {
    seat: usize,
    /// Everything except the hands.
    table: State,
    history: History,
    /// The cards that each player has played since then.
    since: [Cards; 4],
    card: Card,
    /// What a network remembers from the last hand that it looked at.
    memory: Memory,
}

impl Belief {
    /// What the player to move believes. The same view always leads to the same deals.
    pub fn new(view: &View, guide: Guide) -> Belief {
        let mut played = [0; 4];
        view.plays.iter().for_each(|&(seat, card)| played[seat] |= bit(card));

        let mut before = State::new(view.rules);
        before.deal = view.deal;
        before.redeals = view.redeals;
        before.owner = view.owner;
        before.used = view.used;
        before.scores = view.scores;

        let mut belief = Belief {
            view: view.clone(),
            guide,
            random: Random::new([view.hand, played.iter().sum(), view.deal.into()]),
            dealer: Dealer::new(view),
            before,
            played,
            choices: Vec::new(),
            // The first real deal is new to every player, and likelier than this.
            hands: [Cards::MAX; 4],
            likelihood: Likelihood::default(),
        };
        belief.choices = belief.follow_the_cards();
        // Start at the best of 50 deals, and walk on until it hardly matters where that was.
        for _ in 0..50 {
            let hands = belief.dealer.deal(&mut belief.random);
            belief.consider(hands, belief.likelihood.all());
        }
        (0..100).for_each(|_| belief.step());
        belief
    }

    /// The next deal: all four hands as they could be now, and who would play them like a network.
    pub fn deal(&mut self) -> ([Cards; 4], [bool; 4]) {
        (0..STEPS).for_each(|_| self.step());
        let networks = std::array::from_fn(|seat| match seat == self.view.seat {
            true => self.guide.is_some(),
            false => self.kind(seat).network,
        });
        (self.hands, networks)
    }

    /// How this player could play. Each kind comes up as often as it explains what they did.
    fn kind(&mut self, seat: usize) -> &'static Kind {
        let chances = self.likelihood.of(seat);
        let mut left = self.random.unit() * chances.iter().sum::<f64>();
        let found = chances.iter().position(|chance| {
            left -= chance;
            left < 0.0
        });
        &KINDS[found.unwrap_or(0)]
    }

    /// Goes through this deal again, card by card, and keeps what the others saw when they chose.
    fn follow_the_cards(&mut self) -> Vec<Choice> {
        let mut choices = Vec::new();
        let hands = self.dealer.deal(&mut self.random);
        let (_, mut table) = self.opening(&hands);
        let mut history = History::default();
        let mut since = self.played;
        for &(seat, card) in &self.view.plays {
            while table.to_move != seat {
                table.play(PASS).expect("whoever is skipped in Trix has passed");
            }
            if seat != self.view.seat {
                let memory = Memory::default();
                choices.push(Choice { seat, table, history, since, card, memory });
            }
            history.add(&table, card);
            table.play(card).expect("it was legal");
            since[seat] &= !bit(card);
        }
        choices
    }

    /// Swaps two hidden cards, or deals them all again now and then, and moves there if the
    /// others' choices explain it.
    fn step(&mut self) {
        let mut hands = self.hands;
        if self.random.below(4) == 0 {
            hands = self.dealer.deal(&mut self.random);
        } else {
            let first = self.random.below(3) as usize;
            let [one, two] = [first, (first + 1) % 3].map(|i| self.dealer.others[i]);
            if hands[one] == 0 || hands[two] == 0 {
                return;
            }
            let [given, taken] = [one, two].map(|seat| self.any_card(hands[seat]));
            let could_hold = |seat: usize, card| self.view.could_hold[seat] & card != 0;
            if !could_hold(one, taken) || !could_hold(two, given) {
                return;
            }
            hands[one] ^= given | taken;
            hands[two] ^= given | taken;
        }
        let limit = self.likelihood.all() * self.random.unit();
        self.consider(hands, limit);
    }

    /// Moves to these hands if the others' choices are more likely with them than this limit.
    fn consider(&mut self, hands: [Cards; 4], limit: f64) {
        let likelihood = self.likelihood(&hands, limit);
        if likelihood.all() > limit {
            (self.hands, self.likelihood) = (hands, likelihood);
        }
    }

    /// How likely the others' choices are with these hands. Stops as soon as that is not above the
    /// limit.
    fn likelihood(&mut self, hands: &[Cards; 4], limit: f64) -> Likelihood {
        let (opening, _) = self.opening(hands);
        let mut likelihood = Likelihood { opening, cards: self.likelihood.cards };
        let is_new = |seat: usize| hands[seat] != self.hands[seat];
        (0..4).filter(|&seat| is_new(seat)).for_each(|seat| likelihood.cards[seat] = CERTAIN);
        for choice in self.choices.iter_mut().filter(|choice| is_new(choice.seat)) {
            if likelihood.all() <= limit {
                break;
            }
            let mut table = choice.table;
            table.hands = join(hands, &choice.since);
            let chances =
                chances(&self.guide, &table, &choice.history, choice.card, &mut choice.memory);
            multiply(&mut likelihood.cards[choice.seat], &chances);
        }
        likelihood
    }

    /// Goes through the contract and the questions before the first card, with these hands.
    /// Returns how likely the others' answers are, and the table after them.
    fn opening(&self, hands: &[Cards; 4]) -> ([Chances; 4], State) {
        let mut table = self.before;
        table.deal(join(hands, &self.played)).expect("these are all the cards");
        // Without a network, there is only one kind of player.
        let start = match self.guide {
            Some(_) => CERTAIN,
            None => std::array::from_fn(|kind| if kind == 0 { 1.0 } else { 0.0 }),
        };
        let mut likelihood = [start; 4];
        while let Some(answer) = self.answer(&table) {
            let seat = table.to_move;
            if seat != self.view.seat {
                let (history, mut memory) = Default::default();
                let chances = chances(&self.guide, &table, &history, answer, &mut memory);
                multiply(&mut likelihood[seat], &chances);
            }
            table.play(answer).expect("it was legal");
        }
        (likelihood, table)
    }

    /// What the player to move did before the first card. Nothing if it is a question that this
    /// player has to answer now, or if there are no more questions.
    fn answer(&self, table: &State) -> Option<Move> {
        let view = &self.view;
        if (table.phase, table.to_move, table.asked()) == (view.phase, view.seat, view.asked) {
            return None;
        }
        match table.phase {
            Phase::Choose => view.contract.map(|contract| CHOOSE + contract as Move),
            Phase::Redeal => Some(PASS),
            Phase::Double => {
                let card = table.asked().expect("someone is asked in this phase");
                let is_doubled = view.doubled[table.to_move] & bit(card) != 0;
                Some(if is_doubled { moves::double(card) } else { PASS })
            }
            _ => None,
        }
    }

    fn any_card(&mut self, hand: Cards) -> Cards {
        let skip = self.random.below(hand.count_ones().into()) as usize;
        bit(each(hand).nth(skip).expect("the hand has this many cards"))
    }
}

impl Likelihood {
    /// How likely everything is that this player did.
    fn of(&self, seat: usize) -> Chances {
        let mut chances = self.opening[seat];
        multiply(&mut chances, &self.cards[seat]);
        chances
    }

    /// How likely everything is that the others did, whatever kinds of players they are.
    fn all(&self) -> f64 {
        (0..4).map(|seat| self.of(seat).iter().sum::<f64>()).product()
    }
}

const CERTAIN: Chances = [1.0; KINDS.len()];

fn multiply(chances: &mut Chances, more: &Chances) {
    chances.iter_mut().zip(more).for_each(|(chance, more)| *chance *= more);
}

/// The chances that the player to move does this: the better a player of a kind rates a move, the
/// likelier it is.
fn chances(
    guide: &Guide,
    table: &State,
    history: &History,
    mv: Move,
    memory: &mut Memory,
) -> Chances {
    let legal = table.legal();
    if legal.count_ones() == 1 {
        return CERTAIN;
    }
    let view = View::new(table, table.to_move, &[]);
    let mut ratings = [[0.0; 64]; 2];
    // What a usual difference between two moves is, for the rule-based player.
    let usual = match (table.phase, table.contract) {
        (Phase::Choose, _) => 2.0,
        (Phase::Redeal | Phase::Double, _) => 0.1,
        (_, Some(Contract::Trix)) => 0.2,
        _ => 0.6,
    };
    for (mv, rating) in simple::rate(&view, legal) {
        ratings[0][usize::from(mv)] = rating / usual;
    }
    match guide {
        // The networks ask the rule-based player about new cards.
        Some(network) if table.phase != Phase::Redeal => {
            for (mv, points) in network.values(&view, history, legal, memory) {
                ratings[1][usize::from(mv)] = points.into();
            }
        }
        _ => ratings[1] = ratings[0],
    }
    KINDS.map(|Kind { network, half }| {
        let ratings = |mv: Move| ratings[usize::from(network)][usize::from(mv)];
        let best = each(legal).map(ratings).fold(f64::MIN, f64::max);
        let weight = |mv: Move| half / (half + best - ratings(mv));
        weight(mv) / each(legal).map(weight).sum::<f64>()
    })
}

fn join(hands: &[Cards; 4], more: &[Cards; 4]) -> [Cards; 4] {
    std::array::from_fn(|seat| hands[seat] | more[seat])
}

/// Deals the cards that a player cannot see. Every deal that fits what is certain is equally
/// likely.
struct Dealer {
    /// The player's own hand. The other three are empty.
    hands: [Cards; 4],
    others: [usize; 3],
    /// How many cards the first two of the others hold. The third one gets the rest.
    room: [usize; 2],
    /// The cards to deal, and which of the others could hold each.
    cards: Vec<(Card, [bool; 3])>,
    /// `ways[i][a][b]` is how many ways there are to deal the cards from `i` on when the first two
    /// still need `a` and `b` of them. At most 39 cards are dealt, so this fits.
    ways: Vec<[[u64; 14]; 14]>,
}

impl Dealer {
    fn new(view: &View) -> Dealer {
        let mut hands = [0; 4];
        hands[view.seat] = view.hand;
        let others = [1, 2, 3].map(|i| (view.seat + i) % 4);
        let could_hold = |card| others.map(|seat| view.could_hold[seat] & bit(card) != 0);
        let cards: Vec<_> = each(view.unseen()).map(|card| (card, could_hold(card))).collect();
        let room = [0, 1].map(|i| view.hand_sizes[others[i]] as usize);

        let mut ways = vec![[[0; 14]; 14]; cards.len() + 1];
        ways[cards.len()][0][0] = 1;
        let mut dealer = Dealer { hands, others, room, cards, ways };
        for i in (0..dealer.cards.len()).rev() {
            for a in 0..=room[0] {
                for b in 0..=room[1] {
                    dealer.ways[i][a][b] = dealer.split(i, [a, b]).iter().sum();
                }
            }
        }
        dealer
    }

    /// The ways that are left when card `i` goes to the first, the second or the third player.
    fn split(&self, i: usize, [a, b]: [usize; 2]) -> [u64; 3] {
        let ways = &self.ways[i + 1];
        let could_hold = self.cards[i].1;
        [
            if could_hold[0] && a > 0 { ways[a - 1][b] } else { 0 },
            if could_hold[1] && b > 0 { ways[a][b - 1] } else { 0 },
            if could_hold[2] { ways[a][b] } else { 0 },
        ]
    }

    /// The four hands of one such deal.
    fn deal(&self, random: &mut Random) -> [Cards; 4] {
        let mut hands = self.hands;
        let mut room = self.room;
        for (i, &(card, _)) in self.cards.iter().enumerate() {
            let ways = self.split(i, room);
            let mut pick = random.below(ways.iter().sum());
            let mut player = 0;
            while pick >= ways[player] {
                pick -= ways[player];
                player += 1;
            }
            hands[self.others[player]] |= bit(card);
            if player < 2 {
                room[player] -= 1;
            }
        }
        hands
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use trix_engine::{Match, Rules};

    use super::*;
    use crate::network::{Network, PARTS, Size, file};

    /// The views of whoever is to move, all through these matches of rule-based players.
    fn views(seeds: std::ops::Range<u64>) -> impl Iterator<Item = View> {
        seeds.flat_map(|seed| {
            let mut game = Match::new(Some(seed), Rules::default());
            let mut views = Vec::new();
            while game.state.phase != Phase::Over {
                let view = game.view(game.state.to_move);
                game.play(simple::choose(&view, game.state.legal())).unwrap();
                views.push(view);
            }
            views
        })
    }

    /// Every way to deal the unseen cards that fits what is certain.
    fn every_deal(view: &View) -> Vec<[Cards; 4]> {
        let mut hands = [0; 4];
        hands[view.seat] = view.hand;
        let mut deals = vec![hands];
        for card in each(view.unseen()) {
            let give = |hands: [Cards; 4]| {
                let has_room =
                    move |seat: &usize| hands[*seat].count_ones() < view.hand_sizes[*seat];
                let could_hold = |seat: &usize| view.could_hold[*seat] & bit(card) != 0;
                (0..4).filter(has_room).filter(could_hold).map(move |seat| {
                    let mut hands = hands;
                    hands[seat] |= bit(card);
                    hands
                })
            };
            deals = deals.into_iter().flat_map(give).collect();
        }
        deals
    }

    /// Small enough to try every deal, but with a few of them.
    fn small_views(seeds: std::ops::Range<u64>) -> impl Iterator<Item = (View, Vec<[Cards; 4]>)> {
        let small = views(seeds).filter(|view| view.unseen().count_ones() <= 8);
        let with_deals = small.map(|view| (view.clone(), every_deal(&view)));
        with_deals.filter(|(_, deals)| (2..=40).contains(&deals.len()))
    }

    #[test]
    fn every_deal_that_fits_is_equally_likely() {
        let mut random = Random::new([1, 2, 3]);
        let mut positions = 0;
        for (view, deals) in small_views(0..40) {
            let dealer = Dealer::new(&view);
            let mut counts: HashMap<_, i32> = deals.into_iter().map(|hands| (hands, 0)).collect();
            let expected = 400;
            for _ in 0..expected * counts.len() {
                *counts.get_mut(&dealer.deal(&mut random)).expect("it fits") += 1;
            }
            // 6 standard deviations.
            assert!(counts.values().all(|n| (n - expected as i32).abs() < 120), "{counts:?}");
            positions += 1;
        }
        assert!(positions > 500, "only {positions}");
    }

    /// A network that has learned nothing, but still likes some moves better than others.
    fn any_network() -> Guide {
        let mut random = Random::new([7, 8, 9]);
        let size = Size::ALL[0];
        let weights = (0..PARTS * size.weights()).map(|_| random.unit() as f32 - 0.5);
        Some(Arc::new(Network::new(&file(size, weights, &[0.0; 32])).unwrap()))
    }

    #[test]
    fn choices_are_judged_by_what_each_player_saw() {
        for (guide, seeds) in [(None, 0..40), (any_network(), 40..44)] {
            let mut random = Random::new([4, 5, 6]);
            let mut kept = 0;
            for seed in seeds {
                let mut game = Match::new(Some(seed), Rules::default());
                let mut past: Vec<(State, History, Move)> = Vec::new();
                while game.state.phase != Phase::Over {
                    let (state, view) = (game.state, game.view(game.state.to_move));
                    past.retain(|(then, ..)| {
                        (then.deal, then.redeals) == (state.deal, state.redeals)
                    });
                    if random.below(8) == 0 {
                        let mut belief = Belief::new(&view, guide.clone());
                        let found = belief.likelihood(&state.hands, 0.0);
                        let mut real = [CERTAIN; 4];
                        for (then, history, mv) in &past {
                            let mut memory = Memory::default();
                            let chances = chances(&guide, then, history, *mv, &mut memory);
                            multiply(&mut real[then.to_move], &chances);
                            kept += u32::from(then.phase == Phase::Redeal);
                        }
                        let kinds = if guide.is_some() { KINDS.len() } else { 1 };
                        for seat in (0..4).filter(|&seat| seat != view.seat) {
                            for (found, real) in found.of(seat).iter().zip(real[seat]).take(kinds) {
                                assert!(
                                    (found / real - 1.0).abs() < 1e-9,
                                    "{found} {real} {view:?}"
                                );
                            }
                        }
                    }
                    let skip = random.below(state.legal().count_ones().into()) as usize;
                    let mv = each(state.legal()).nth(skip).unwrap();
                    past.push((state, History::new(&view), mv));
                    game.play(mv).unwrap();
                }
            }
            assert!(kept > 0 || guide.is_some(), "nobody kept a terrible hand");
        }
    }

    #[test]
    fn it_finds_out_who_plays_how() {
        let network = any_network();
        // Whether a network plays in each seat.
        let networks = [false, true, true, false];
        let (mut right, mut all) = (0, 0);
        for seed in 0..4 {
            let mut game = Match::new(Some(seed), Rules::default());
            while game.state.phase != Phase::Over {
                let (view, legal) = (game.view(game.state.to_move), game.state.legal());
                if view.plays.len() == 40 {
                    let mut belief = Belief::new(&view, network.clone());
                    for _ in 0..20 {
                        let (_, found) = belief.deal();
                        let others = (0..4).filter(|&seat| seat != view.seat);
                        right += others.filter(|&seat| found[seat] == networks[seat]).count();
                        all += 3;
                    }
                }
                let guide = network.as_ref().filter(|_| networks[view.seat]);
                game.play(match guide {
                    Some(network) => network.choose(&view, legal),
                    None => simple::choose(&view, legal),
                })
                .unwrap();
            }
        }
        let share = right as f64 / f64::from(all);
        assert!(all > 1000 && share > 0.95, "right in {share:.3} of {all}");
    }

    #[test]
    fn each_deal_comes_up_as_often_as_it_explains_the_choices() {
        let share = |counts: Vec<f64>| -> Vec<f64> {
            let all: f64 = counts.iter().sum();
            counts.iter().map(|count| count / all).collect()
        };
        // Half the sum of the differences: 0 for equal shares, 1 for completely different ones.
        let distance = |one: &[f64], two: &[f64]| -> f64 {
            one.iter().zip(two).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0
        };
        let (mut walk, mut chance, mut positions) = (0.0, 0.0, 0.0);
        for (view, deals) in small_views(0..40).step_by(80) {
            let mut belief = Belief::new(&view, None);
            let expected = deals.iter().map(|hands| belief.likelihood(hands, 0.0).all()).collect();
            let expected = share(expected);
            let mut counts = vec![0.0; deals.len()];
            for _ in 0..500 {
                let (hands, _) = belief.deal();
                counts[deals.iter().position(|deal| *deal == hands).expect("it fits")] += 1.0;
            }
            let counts = share(counts);
            assert!(distance(&counts, &expected) < 0.2, "{view:?} {counts:?} {expected:?}");
            walk += distance(&counts, &expected);
            chance += distance(&vec![1.0 / deals.len() as f64; deals.len()], &expected);
            positions += 1.0;
        }
        let (walk, chance) = (walk / positions, chance / positions);
        println!(
            "{positions} positions, off by {walk:.3}, equal shares would be off by {chance:.3}"
        );
        assert!(positions > 30.0 && walk < 0.04 && chance > 0.3);
    }
}
