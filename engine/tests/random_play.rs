//! Whole matches of random moves, under every house rule.

use trix_engine::cards::{Cards, DECK, each};
use trix_engine::moves::{self, CHOOSE, Move, PASS};
use trix_engine::{Contract, Match, Phase, Rules, View, shuffle};

/// A small random number generator, enough to pick moves.
struct Random(u64);

impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (((self.0 >> 32) * u64::from(n)) >> 32) as u32
    }

    /// One of the moves in a set of legal moves.
    fn pick(&mut self, mut legal: u64) -> Move {
        for _ in 0..self.below(legal.count_ones()) {
            legal &= legal - 1;
        }
        legal.trailing_zeros() as Move
    }
}

/// The usual rules, then each switch turned on its own.
fn house_rules() -> [Rules; 9] {
    use Contract::*;
    let usual = Rules::default();
    [
        usual,
        Rules { doubling: false, ..usual },
        Rules { contract_order: Some([Trix, Queens, King, Diamonds, Ltoosh]), ..usual },
        Rules { free_heart_leads: true, ..usual },
        Rules { forced_discard: true, ..usual },
        Rules { own_double_pays_leader: false, ..usual },
        Rules { swapped_points: true, ..usual },
        Rules { redeal: false, ..usual },
        Rules { stop_early: false, ..usual },
    ]
}

/// The cards the other players hold, which this seat cannot see.
fn unseen(game: &Match, seat: usize) -> Cards {
    (0..4).filter(|&s| s != seat).map(|s| game.state.hands[s]).sum()
}

#[test]
fn whole_matches_keep_every_promise() {
    let mut random = Random(1);
    for rules in house_rules() {
        for seed in 0..150 {
            let mut game = Match::new(Some(seed), rules);
            while game.state.phase != Phase::Over {
                let state = game.state;
                let legal = state.legal();
                assert_ne!(legal, 0, "somebody can always move");
                assert_eq!(legal & DECK & !state.hands[state.to_move], 0, "only your own cards");
                for seat in 0..4 {
                    let mut hands = state.hands.iter().zip(state.could_hold(seat));
                    assert!(hands.all(|(hand, could)| hand & !could == 0), "the truth is possible");
                }
                game.play(random.pick(legal)).unwrap();
            }

            let (diamonds, tricks) = if rules.swapped_points { (195, 130) } else { (130, 195) };
            for (deal, result) in game.results.iter().enumerate() {
                let total = match result.contract {
                    Contract::King => -75,
                    Contract::Queens => -100,
                    Contract::Diamonds => -diamonds,
                    Contract::Ltoosh => -tricks,
                    Contract::Trix => 500,
                };
                assert_eq!(result.points.iter().sum::<i32>(), total, "{:?}", result.contract);
                assert_eq!(result.owner, (game.results[0].owner + deal / 5) % 4);
            }
            for kingdom in game.results.chunks(5) {
                let mut contracts: Vec<_> = kingdom.iter().map(|r| r.contract as u8).collect();
                contracts.sort();
                assert_eq!(contracts, [0, 1, 2, 3, 4]);
            }
            for seat in 0..4 {
                let sum: i32 = game.results.iter().map(|result| result.points[seat]).sum();
                assert_eq!(game.state.scores[seat], sum);
            }
            assert_eq!((game.results.len(), game.state.scores.iter().sum::<i32>()), (20, 0));

            // The seed, the rules and the moves rebuild the whole match.
            let mut again = Match::new(Some(seed), rules);
            game.moves.iter().for_each(|&mv| again.play(mv).unwrap());
            assert_eq!(again, game);
        }
    }
}

#[test]
fn a_view_and_the_hands_rebuild_the_game() {
    let mut random = Random(5);
    for rules in house_rules() {
        for seed in 0..100 {
            let mut game = Match::new(Some(seed), rules);
            while game.state.phase != Phase::Over {
                if random.below(8) == 0 {
                    let mut real = game.state;
                    let mut rebuilt = game.view(real.to_move).state(real.hands);
                    // Both go on in the same way until the deal is over or thrown in.
                    while !matches!(real.phase, Phase::Deal | Phase::Over) {
                        let mv = random.pick(real.legal());
                        real.play(mv).unwrap();
                        rebuilt.play(mv).unwrap();
                        for seat in 0..4 {
                            assert_eq!(View::new(&rebuilt, seat, &[]), View::new(&real, seat, &[]));
                        }
                        assert_eq!(rebuilt.legal(), real.legal());
                    }
                }
                game.play(random.pick(game.state.legal())).unwrap();
            }
        }
    }
}

/// Is a player deciding in secret about new cards or a double?
fn is_asking(game: &Match) -> bool {
    matches!(game.state.phase, Phase::Redeal | Phase::Double)
}

/// Answers a secret question so that the same cards get doubled as in the real match.
fn answer_like(real: &Match, other: &mut Match) {
    let doubled = real.state.doubled[other.state.to_move];
    let yes = other.state.asked().filter(|&card| doubled >> card & 1 == 1);
    other.play(yes.map_or(PASS, moves::double)).unwrap();
}

/// Plays the current deal of `real` again with other hidden cards. Returns nothing if the
/// players would have seen something different.
///
/// `before` is the match just before this deal, and `start` counts the moves made before its
/// first card. Declining to double or to demand new cards is secret, so it may differ.
fn same_table(before: &Match, real: &Match, start: usize, hands: [Cards; 4]) -> Option<Match> {
    let mut other = before.clone();
    other.deal(hands).unwrap();
    if other.state.owner != real.state.owner {
        return None;
    }
    other.play(CHOOSE + real.state.contract? as Move).unwrap();
    while is_asking(&other) {
        answer_like(real, &mut other);
    }
    if other.state.doubled != real.state.doubled {
        return None;
    }
    for &mv in &real.moves[start..] {
        other.play(mv).ok()?;
    }
    Some(other)
}

/// Every way to split these cards into hands of the sizes in `room`.
fn splits(cards: &[u8], room: [u32; 4], hands: [Cards; 4], found: &mut Vec<[Cards; 4]>) {
    let Some((&card, rest)) = cards.split_first() else {
        found.push(hands);
        return;
    };
    for seat in (0..4).filter(|&seat| room[seat] > 0) {
        let (mut room, mut hands) = (room, hands);
        room[seat] -= 1;
        hands[seat] |= 1 << card;
        splits(rest, room, hands, found);
    }
}

#[test]
fn each_players_knowledge_is_exact() {
    let mut random = Random(2);
    let (mut positions, mut informative) = (0, 0);
    for rules in house_rules() {
        for seed in 1000..1025 {
            let mut game = Match::new(None, rules);
            while game.state.phase != Phase::Over {
                let before = game.clone();
                game.deal(shuffle(seed, game.state.deal, game.state.redeals)).unwrap();
                let mut start = None;
                while !matches!(game.state.phase, Phase::Deal | Phase::Over) {
                    if matches!(game.state.phase, Phase::Tricks | Phase::Layout) {
                        let start = *start.get_or_insert(game.moves.len());
                        let seat = random.below(4) as usize;
                        let hidden = unseen(&game, seat);
                        if (1..=9).contains(&hidden.count_ones()) && random.below(4) == 0 {
                            let could = brute_force(&before, &game, start, seat, hidden);
                            assert_eq!(game.state.could_hold(seat), could);
                            positions += 1;
                            informative += (0..4)
                                .any(|s| s != seat && could[s] != hidden && could[s] != 0)
                                as i32;
                        }
                    }
                    game.play(random.pick(game.state.legal())).unwrap();
                }
            }
        }
    }
    assert!(positions > 10_000 && informative > 5_000, "{positions} {informative}");
}

/// What each player could hold, found by trying every split of the hidden cards. Also checks that
/// this seat's view is the same in all of them, so the view gives nothing away.
fn brute_force(
    before: &Match,
    game: &Match,
    start: usize,
    seat: usize,
    hidden: Cards,
) -> [Cards; 4] {
    let mut room = game.state.hands.map(Cards::count_ones);
    room[seat] = 0;
    let mut now = [0; 4];
    now[seat] = game.state.hands[seat];
    let mut found = Vec::new();
    splits(&each(hidden).collect::<Vec<_>>(), room, now, &mut found);

    let mut dealt = [0; 4];
    game.plays.iter().for_each(|&(player, card)| dealt[player] |= 1 << card);
    let mut could = [0; 4];
    for hands in found {
        let full = std::array::from_fn(|s| hands[s] | dealt[s]);
        if let Some(other) = same_table(before, game, start, full) {
            assert_eq!(other.view(seat), game.view(seat));
            (0..4).for_each(|s| could[s] |= hands[s]);
        }
    }
    could
}

/// Deals the cards this seat cannot see again, at random, but keeps what everyone knows. Returns
/// nothing if the last cards fit nowhere.
fn deal_unseen_again(game: &Match, seat: usize, random: &mut Random) -> Option<[Cards; 4]> {
    let mut hands = [0; 4];
    hands[seat] = game.state.hands[seat];
    for card in each(unseen(game, seat)) {
        let has_room = |s: &usize| *s != seat && hands[*s].count_ones() < 13;
        let may_hold = |s: &usize| game.state.excluded[*s] >> card & 1 == 0;
        let seats: Vec<_> = (0..4).filter(has_room).filter(may_hold).collect();
        let choice = random.below(seats.len() as u32) as usize;
        hands[*seats.get(choice)?] |= 1 << card;
    }
    Some(hands)
}

#[test]
fn nobody_learns_who_is_asked_in_secret() {
    let mut random = Random(3);
    let (mut somebody_else, mut nobody) = (0, 0);
    for seed in 0..3000 {
        let mut game = Match::new(None, Rules::default());
        let before = game.clone();
        let contract = [Contract::King, Contract::Queens, Contract::Trix][seed as usize % 3];
        game.deal(shuffle(seed, 0, 0)).unwrap();
        game.play(CHOOSE + contract as Move).unwrap();
        while is_asking(&game) {
            for seat in (0..4).filter(|&seat| seat != game.state.to_move) {
                let view = game.view(seat);
                assert_eq!((view.to_move, view.asked), (game.state.owner, None));

                // With other hidden cards, somebody else is asked, or nobody. This seat must not
                // notice, as long as the same cards have been doubled.
                let Some(hands) = deal_unseen_again(&game, seat, &mut random) else { continue };
                let mut other = before.clone();
                other.deal(hands).unwrap();
                other.play(CHOOSE + contract as Move).unwrap();
                loop {
                    let asked = is_asking(&other).then_some(other.state.to_move);
                    if other.state.doubled == game.state.doubled && asked != Some(seat) {
                        assert_eq!(other.view(seat), view);
                        nobody += asked.is_none() as i32;
                        somebody_else += asked.is_some_and(|s| s != game.state.to_move) as i32;
                    }
                    if asked.is_none() {
                        break;
                    }
                    answer_like(&game, &mut other);
                }
            }
            game.play(random.pick(game.state.legal())).unwrap();
        }
    }
    assert!(somebody_else > 1000 && nobody > 1000, "{somebody_else} {nobody}");
}

#[test]
fn shuffles_are_fair_and_never_change() {
    // A saved match is a seed and its moves, so these hands must stay the same forever.
    let first = shuffle(7, 0, 0);
    let pinned = [565770742432067, 39995445351436, 3465682134247600, 432151305339392];
    assert_eq!(first, pinned);
    assert!(shuffle(7, 1, 0) != first && shuffle(7, 0, 1) != first && shuffle(8, 0, 0) != first);

    let deals = 52_000;
    let mut seat_counts = [[0i64; 4]; 52];
    let mut together = [[0i64; 52]; 52];
    for seed in 0..deals {
        let hands = shuffle(seed, (seed % 20) as u8, 0);
        assert_eq!(hands.iter().fold(0, |all, hand| all | hand), DECK);
        for (seat, &hand) in hands.iter().enumerate() {
            assert_eq!(hand.count_ones(), 13);
            for card in each(hand) {
                seat_counts[card as usize][seat] += 1;
                each(hand).for_each(|other| together[card as usize][other as usize] += 1);
            }
        }
    }
    // 5.5 standard deviations: about 99 cards for one seat and 97 for a pair.
    for card in 0..52 {
        assert!(seat_counts[card].iter().all(|n| (n - 13_000).abs() < 543));
        for other in (0..52).filter(|&other| other != card) {
            assert!((together[card][other] - 52_000 * 12 / 51).abs() < 532);
        }
    }
}
