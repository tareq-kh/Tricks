//! Whether the networks see the right things, and whether practice deals tell the truth.

use std::sync::Arc;

use trix_bots::inputs::{History, Inputs, Swap, WORDS, inputs, swaps};
use trix_bots::network::{Memory, Network, PARTS, Size};
use trix_bots::practice::{Habits, Team, play_match};
use trix_bots::{search, simple};
use trix_engine::cards::{DIAMONDS, HEARTS, bit, each};
use trix_engine::moves::{CHOOSE, Move, PASS, double};
use trix_engine::{Contract, Match, Phase, Random, Rules, State, View, shuffle};

/// The file of a network of this size with random weights.
fn random_file(size: Size, seed: u64) -> Vec<u8> {
    let mut random = Random::new([seed, 0, 0]);
    let mut file = b"trixnet1".to_vec();
    size.layers().into_iter().for_each(|size| file.extend((size as u32).to_le_bytes()));
    (0..32).for_each(|_| file.extend((random.unit() as f32).to_le_bytes()));
    for _ in 0..PARTS * size.weights() {
        // 16-bit floats between 1/32 and 1/4, half of them negative.
        let bits = 10 << 10 | random.below(3 << 10) | random.below(2) << 15;
        file.extend((bits as u16).to_le_bytes());
    }
    file
}

fn random_network(seed: u64) -> Arc<Network> {
    Arc::new(Network::new(&random_file(Size::ALL[0], seed)).unwrap())
}

fn any(legal: u64, random: &mut Random) -> Move {
    each(legal).nth(random.below(legal.count_ones().into()) as usize).unwrap()
}

#[test]
fn a_damaged_file_is_refused() {
    for size in Size::ALL {
        let file = random_file(size, 1);
        assert!(Network::new(&file).is_ok());
        assert!(Network::new(&file[..file.len() - 2]).is_err());
        assert!(Network::new(&[&file[..], &[0, 0]].concat()).is_err());
        assert!(Network::new(&[b"trixnet0", &file[8..]].concat()).is_err());
        let other = [&file[..12], &[7], &file[13..]].concat();
        assert!(Network::new(&other).is_err(), "there is no such size");
    }
    assert!(Network::new(b"").is_err());
}

/// The inputs or the moves after the suits have changed places.
fn swapped(words: &[u64], to: &[usize]) -> Vec<u64> {
    let mut new = vec![0; words.len()];
    for (word, &set) in words.iter().enumerate() {
        for bit in each(set) {
            let to = to[word * 64 + usize::from(bit)];
            new[to / 64] |= 1 << (to % 64);
        }
    }
    new
}

#[test]
fn games_with_other_suits_look_the_same() {
    let start = |hands, contract: Contract| {
        let mut state = State::new(Rules::default());
        (state.deal, state.owner) = (7, 2); // the first deal would look for 7♥
        state.deal(hands).unwrap();
        state.play(CHOOSE + contract as Move).unwrap();
        state
    };
    let swaps = swaps();
    assert_eq!(swaps.len(), 24);
    let mut turns = 0;
    for (number, swap) in swaps.iter().cycle().take(24 * 15).enumerate() {
        let contract = Contract::ALL[number % 5];
        let special = match contract {
            Contract::King => HEARTS,
            Contract::Diamonds => DIAMONDS,
            _ => 0,
        };
        let card = |set: u64| swapped(&[set], &swap.moves)[0];
        if card(special) != special {
            continue;
        }
        let mut random = Random::new([number as u64, 1, 2]);
        let hands = shuffle(number as u64, 3, 0);
        let doubled = random.below(1 << 52);
        let mut here = (start(hands, contract), History::default());
        let mut there = (start(hands.map(card), contract), History::default());
        while !matches!(here.0.phase, Phase::Deal | Phase::Over) {
            if here.0.phase == Phase::Double {
                // The queens are asked about in another order, so there is nothing to compare.
                for ((state, _), doubled) in [(&mut here, doubled), (&mut there, card(doubled))] {
                    while let Some(card) = state.asked() {
                        let mv = if doubled & bit(card) == 0 { PASS } else { double(card) };
                        state.play(mv).unwrap();
                    }
                }
                continue;
            }
            assert_eq!(swapped(&seen(&here), &swap.inputs), seen(&there));
            let mv = any(here.0.legal(), &mut random);
            let moves = [mv, swap.moves[usize::from(mv)] as Move];
            for ((state, history), mv) in [&mut here, &mut there].into_iter().zip(moves) {
                history.add(state, mv);
                state.play(mv).unwrap();
            }
            turns += 1;
        }
    }
    assert!(turns > 5000, "only {turns}");
}

fn seen((state, history): &(State, History)) -> Inputs {
    inputs(&View::new(state, state.to_move, &[]), history, state.legal())
}

#[test]
fn every_swap_only_moves_things_around() {
    for Swap { suits, inputs, moves } in swaps() {
        let sorted = |list: &[usize]| {
            let mut list = list.to_vec();
            list.sort();
            list
        };
        assert_eq!(sorted(&inputs), (0..64 * WORDS).collect::<Vec<_>>(), "{suits:?}");
        assert_eq!(sorted(&moves), (0..64).collect::<Vec<_>>(), "{suits:?}");
    }
}

#[test]
fn remembering_changes_nothing() {
    let mut random = Random::new([3, 4, 5]);
    for (seed, size) in Size::ALL.into_iter().enumerate() {
        let network = Network::new(&random_file(size, 2)).unwrap();
        let mut game = Match::new(Some(seed as u64), Rules::default());
        let (mut memory, mut history, mut deal) = (Memory::default(), History::default(), 0);
        while game.state.phase != Phase::Over {
            let (state, legal) = (game.state, game.state.legal());
            if game.plays.is_empty() && state.deal != deal {
                (history, deal) = (History::default(), state.deal);
            }
            let view = game.view(state.to_move);
            let values = |history: &History, memory: &mut Memory| -> Vec<(Move, f32)> {
                network.values(&view, history, legal, memory).collect()
            };
            let fresh = values(&History::new(&view), &mut Memory::default());
            assert_eq!(values(&history, &mut memory), fresh);
            assert_eq!(fresh.len(), legal.count_ones() as usize);
            let mv = any(legal, &mut random);
            history.add(&state, mv);
            game.play(mv).unwrap();
        }
    }
}

/// A long training can make the numbers of the first layer very large. They must never flow over.
#[test]
fn large_numbers_change_nothing() {
    let size = Size::ALL[1];
    let file = random_file(size, 4);
    // The first layer 256 times as large and the second one smaller, which comes to the same. Eight
    // more in the exponent of a 16-bit float.
    let mut loud = file.clone();
    let [inputs, first, second, _] = size.layers();
    let (weights, end) = (loud.len() - 2 * PARTS * size.weights(), (inputs + 1) * first);
    for part in loud[weights..].chunks_exact_mut(2 * size.weights()) {
        for (i, weight) in part.chunks_exact_mut(2).take(end + first * second).enumerate() {
            let bits = u16::from_le_bytes([weight[0], weight[1]]);
            let bits = if i < end { bits + (8 << 10) } else { bits - (8 << 10) };
            weight.copy_from_slice(&bits.to_le_bytes());
        }
    }
    let networks = [file, loud].map(|file| Network::new(&file).unwrap());
    let mut game = Match::new(Some(8), Rules::default());
    let mut random = Random::new([8, 8, 8]);
    let mut memories = [const { None }; 2].map(|empty: Option<Memory>| empty.unwrap_or_default());
    let (mut history, mut deal) = (History::default(), 0);
    while game.state.phase != Phase::Over {
        if game.state.deal != deal {
            (history, deal) = (History::default(), game.state.deal);
        }
        let (view, legal) = (game.view(game.state.to_move), game.state.legal());
        let [quiet, loud] = [0, 1].map(|i: usize| -> Vec<(Move, f32)> {
            networks[i].values(&view, &history, legal, &mut memories[i]).collect()
        });
        assert_eq!(quiet, loud);
        let mv = any(legal, &mut random);
        history.add(&game.state, mv);
        game.play(mv).unwrap();
    }
}

/// Without random moves, everyone goes on in the same way after an exercise. So the move they
/// make must have brought exactly what they get at the end of the deal.
#[test]
fn exercises_tell_what_happens() {
    for learner in [None, Some(random_network(6))] {
        let habits = Habits { exercises: 1.0, random_moves: 0.0, older: 0.5, rules: 0.0 };
        let opponents = learner.iter().chain(&learner).cloned().collect();
        let team = Team { learner: learner.clone(), opponents };
        let exercises = play_match(&team, &habits, &mut Random::new([7, 8, 9]));
        let mut exercises = exercises.into_iter();
        let seed = Random::new([7, 8, 9]).below(u64::MAX);
        let mut game = Match::new(Some(seed), Rules::default());
        let mut open = Vec::new();
        let mut checked = 0;
        while game.state.phase != Phase::Over {
            let (view, legal) = (game.view(game.state.to_move), game.state.legal());
            let mv = match &learner {
                Some(network) => network.choose(&view, legal),
                None => simple::choose(&view, legal),
            };
            let asked = inputs(&view, &History::new(&view), legal);
            if let Some((part, exercise)) = exercises.as_slice().first()
                && (exercise.inputs, exercise.legal) == (asked, legal)
            {
                assert_eq!(*part, view.contract.map_or(5, |contract| contract as usize));
                open.push((view.seat, view.phase, view.points, exercise.points[usize::from(mv)]));
                exercises.next();
            }
            let deals = game.results.len();
            game.play(mv).unwrap();
            if let Some(result) = game.results.get(deals) {
                for (seat, phase, before, points) in open.drain(..) {
                    let average = result.points.iter().sum::<i32>() / 4;
                    let less = if phase == Phase::Choose { average } else { before[seat] };
                    assert_eq!(result.points[seat] - less, i32::from(points));
                    checked += 1;
                }
            } else if game.plays.is_empty() && game.state.phase == Phase::Choose {
                open.clear(); // new cards
            }
        }
        assert_eq!(exercises.len(), 0, "every exercise is a turn of this match");
        assert!(checked > 100, "only {checked}");
    }
}

#[test]
fn rule_based_players_take_the_place_of_networks() {
    let exercises = |opponents, rules| {
        let habits = Habits { exercises: 1.0, random_moves: 0.0, older: 0.0, rules };
        let team = Team { learner: Some(random_network(10)), opponents };
        let exercises = play_match(&team, &habits, &mut Random::new([1, 1, 1]));
        exercises.into_iter().map(|(_, one)| (one.inputs, one.points)).collect::<Vec<_>>()
    };
    // Without any network, the opponents are rule-based players anyway.
    let expected = exercises(vec![], 0.0);
    assert_eq!(exercises(vec![random_network(11)], 1.0), expected);
    assert_ne!(exercises(vec![random_network(11)], 0.0), expected);
}

#[test]
fn it_thinks_ahead_under_every_house_rule() {
    let guide = Some(random_network(9));
    for switches in 0..64 {
        let on = |i: u32| switches >> i & 1 == 1;
        let rules = Rules {
            doubling: on(0),
            contract_order: on(1).then_some(Contract::ALL),
            free_heart_leads: on(2),
            forced_discard: on(3),
            own_double_pays_leader: on(4),
            swapped_points: on(5),
            redeal: on(0),
            stop_early: on(1),
        };
        let mut game = Match::new(Some(switches), rules);
        while game.state.deal < 5 {
            let (view, legal) = (game.view(game.state.to_move), game.state.legal());
            let deals = u32::from(view.seat == 0);
            game.play(search::choose(&view, legal, deals, &guide)).unwrap();
        }
    }
}
