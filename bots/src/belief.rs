//! What the other players probably hold.
//!
//! A player knows some things for certain, such as who cannot follow a suit. Everything else that
//! the others do is a hint: the contract they pick, a queen they do not double, the card they
//! throw away. [`Belief`] deals the hidden cards so that they fit what is certain, and it comes up
//! with each deal as often as that deal explains the hints.

use trix_engine::cards::{Card, Cards, bit, each};
use trix_engine::moves::{self, CHOOSE, Move, PASS};
use trix_engine::{Contract, Phase, Random, State, View};

use crate::simple;

/// How many steps the walk takes from one deal to the next.
const STEPS: usize = 10;

/// Deals of the hidden cards that explain what the others did.
///
/// This is a walk from deal to deal, by the Metropolis method. Each step changes the last deal a
/// little and accepts the change if the others' choices are likely enough with it. In the long
/// run, the walk is at every deal as often as it should be.
pub struct Belief {
    view: View,
    random: Random,
    dealer: Dealer,
    /// The match just before this deal.
    before: State,
    /// The cards each player has played in this deal.
    played: [Cards; 4],
    choices: Vec<Choice>,
    /// Where the walk is, and how likely the others' choices are with these hands.
    hands: [Cards; 4],
    likelihood: f64,
}

/// A card that another player chose, and the table just before.
struct Choice {
    /// Everything except the hands.
    table: State,
    /// The cards that each player has played since then.
    since: [Cards; 4],
    card: Card,
}

impl Belief {
    /// What the player to move believes. The same view always leads to the same deals.
    pub fn new(view: &View) -> Belief {
        let mut played = [0; 4];
        view.plays.iter().for_each(|&(seat, card)| played[seat] |= bit(card));
        let mut random = Random::new([view.hand, played.iter().sum(), view.deal.into()]);
        let dealer = Dealer::new(view);
        let hands = dealer.deal(&mut random);

        let mut before = State::new(view.rules);
        before.deal = view.deal;
        before.redeals = view.redeals;
        before.owner = view.owner;
        before.used = view.used;
        before.scores = view.scores;

        let view = view.clone();
        let choices = Vec::new();
        let mut belief =
            Belief { view, random, dealer, before, played, choices, hands, likelihood: 0.0 };
        belief.choices = belief.follow_the_cards();
        // Start at the best of 50 deals, and walk on until it hardly matters where that was.
        for _ in 0..50 {
            let hands = belief.dealer.deal(&mut belief.random);
            belief.consider(hands, belief.likelihood);
        }
        (0..100).for_each(|_| belief.step());
        belief
    }

    /// The next deal: all four hands as they could be now.
    pub fn deal(&mut self) -> [Cards; 4] {
        (0..STEPS).for_each(|_| self.step());
        self.hands
    }

    /// Goes through this deal again, card by card, and keeps what the others saw when they chose.
    fn follow_the_cards(&self) -> Vec<Choice> {
        let mut choices = Vec::new();
        let (_, mut table) = self.opening(&self.hands);
        let mut since = self.played;
        for &(seat, card) in &self.view.plays {
            while table.to_move != seat {
                table.play(PASS).expect("whoever is skipped in Trix has passed");
            }
            if seat != self.view.seat {
                choices.push(Choice { table, since, card });
            }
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
        let limit = self.likelihood * self.random.unit();
        self.consider(hands, limit);
    }

    /// Moves to these hands if the others' choices are more likely with them than this limit.
    fn consider(&mut self, hands: [Cards; 4], limit: f64) {
        let likelihood = self.likelihood(&hands, limit);
        if likelihood > limit {
            (self.hands, self.likelihood) = (hands, likelihood);
        }
    }

    /// How likely the others' choices are with these hands. Stops as soon as that is not above the
    /// limit.
    fn likelihood(&self, hands: &[Cards; 4], limit: f64) -> f64 {
        let (mut likelihood, _) = self.opening(hands);
        for choice in &self.choices {
            if likelihood <= limit {
                break;
            }
            let mut table = choice.table;
            table.hands = join(hands, &choice.since);
            likelihood *= self.chance(&table, choice.card);
        }
        likelihood
    }

    /// Goes through the contract and the questions before the first card, with these hands.
    /// Returns how likely the others' answers are, and the table after them.
    fn opening(&self, hands: &[Cards; 4]) -> (f64, State) {
        let mut table = self.before;
        table.deal(join(hands, &self.played)).expect("these are all the cards");
        let mut likelihood = 1.0;
        while let Some(answer) = self.answer(&table) {
            likelihood *= self.chance(&table, answer);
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

    /// The chance that the player to move does this: the better the rule-based player rates a move,
    /// the likelier it is.
    fn chance(&self, table: &State, mv: Move) -> f64 {
        let legal = table.legal();
        if table.to_move == self.view.seat || legal.count_ones() == 1 {
            return 1.0;
        }
        // A move that is rated this much worse than the best one is half as likely.
        let half = match (table.phase, table.contract) {
            (Phase::Choose, _) => 2.0,
            (Phase::Redeal | Phase::Double, _) => 0.1,
            (_, Some(Contract::Trix)) => 0.2,
            _ => 0.6,
        };
        let mut ratings = [0.0; 64];
        for (mv, rating) in simple::rate(&View::new(table, table.to_move, &[]), legal) {
            ratings[mv as usize] = rating;
        }
        let best = each(legal).map(|mv| ratings[mv as usize]).fold(f64::MIN, f64::max);
        let weight = |mv: Move| half / (half + best - ratings[mv as usize]);
        weight(mv) / each(legal).map(weight).sum::<f64>()
    }

    fn any_card(&mut self, hand: Cards) -> Cards {
        let skip = self.random.below(hand.count_ones().into()) as usize;
        bit(each(hand).nth(skip).expect("the hand has this many cards"))
    }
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

    use trix_engine::{Match, Rules};

    use super::*;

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

    #[test]
    fn choices_are_judged_by_what_each_player_saw() {
        let mut random = Random::new([4, 5, 6]);
        let mut kept = 0;
        for seed in 0..40 {
            let mut game = Match::new(Some(seed), Rules::default());
            let mut history: Vec<(State, Move)> = Vec::new();
            while game.state.phase != Phase::Over {
                let state = game.state;
                history
                    .retain(|(past, _)| (past.deal, past.redeals) == (state.deal, state.redeals));
                if random.below(8) == 0 {
                    let belief = Belief::new(&game.view(state.to_move));
                    let real = history.iter().map(|(past, mv)| belief.chance(past, *mv));
                    let real: f64 = real.product();
                    let found = belief.likelihood(&state.hands, 0.0);
                    assert!((found / real - 1.0).abs() < 1e-9, "{found} {real} {:?}", game.moves);
                    kept += history.iter().filter(|(past, _)| past.phase == Phase::Redeal).count();
                }
                let skip = random.below(state.legal().count_ones().into()) as usize;
                let mv = each(state.legal()).nth(skip).unwrap();
                history.push((state, mv));
                game.play(mv).unwrap();
            }
        }
        assert!(kept > 0, "nobody kept a terrible hand");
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
            let mut belief = Belief::new(&view);
            let expected = share(deals.iter().map(|hands| belief.likelihood(hands, 0.0)).collect());
            let mut counts = vec![0.0; deals.len()];
            for _ in 0..500 {
                let hands = belief.deal();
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
