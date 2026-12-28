//! A position at a real table must give exactly what the engine says that a player knows.

use trix_engine::cards::{self, Cards, DECK, bit};
use trix_engine::moves::{self, Move, PASS};
use trix_engine::{Contract, Match, Phase, Position, Random, Rules};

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

/// Plays random matches and calls this before every move and after every deal, with what seat 0
/// has seen. It misses only the time in which the others decide about doubling and new cards.
fn watch(rules: Rules, seeds: std::ops::Range<u64>, mut look: impl FnMut(&Match, &Position)) {
    for seed in seeds {
        let mut random = Random::new([seed, 1, 2]);
        let mut game = Match::new(Some(seed), rules);
        let (mut kept, mut moves): (Cards, Vec<Move>) = (0, Vec::new());
        while game.state.phase != Phase::Over {
            let state = game.state;
            let legal = state.legal();
            if state.phase == Phase::Choose {
                (kept, moves) = (0, Vec::new());
            }
            let position = Position {
                rules,
                first: state.deal == 0 && state.redeals == 0,
                owner: state.owner,
                used: state.used,
                contract: state.contract,
                hand: state.hands[0],
                doubled: state.doubled,
                kept,
                moves: moves.clone(),
            };
            if state.to_move == 0 || !matches!(state.phase, Phase::Double | Phase::Redeal) {
                look(&game, &position);
            }
            let skip = random.below(legal.count_ones().into()) as usize;
            let mv = cards::each(legal).nth(skip).unwrap();
            match state.phase {
                Phase::Tricks | Phase::Layout => moves.push(mv),
                Phase::Double if state.to_move == 0 && mv == PASS => {
                    kept |= bit(state.asked().unwrap());
                }
                Phase::Redeal if state.to_move == 0 => kept |= cards::TWOS & state.hands[0],
                _ => {}
            }
            game.play(mv).unwrap();
            if game.state.deal > state.deal {
                let hand = state.hands[0] & !(if state.to_move == 0 { bit(mv) } else { 0 });
                look(&game, &Position { hand, moves: moves.clone(), ..position });
            }
        }
    }
}

#[test]
fn a_player_at_a_real_table_knows_the_same() {
    let mut phases = [0; 7];
    for rules in house_rules() {
        watch(rules, 0..150, |game, position| {
            // Someone can also name the cards that they got, and leave them there.
            let own: Cards =
                position.moves.iter().filter(|&&mv| mv < PASS).map(|&mv| bit(mv)).sum();
            let known = position.view().unwrap_or_else(|error| panic!("{error}: {position:?}"));
            let own =
                own & !known.0.plays.iter().filter(|p| p.0 != 0).map(|p| bit(p.1)).sum::<Cards>();
            let whole = Position { hand: position.hand | own, ..position.clone() };
            assert_eq!(whole.hand.count_ones(), 13);
            assert_eq!(whole.view().as_ref(), Ok(&known));

            phases[known.0.phase as usize] += 1;
            if known.0.phase == Phase::Deal {
                let points = game.results.last().unwrap().points;
                return assert_eq!((known.0.points, known.1), (points, 0));
            }
            let mut view = game.view(0);
            // At the table, nobody asks for these. No player looks at them.
            view.scores = [0; 4];
            view.redeals = 0;
            view.deal = if position.first { 0 } else { 5 + position.used.count_ones() as u8 };
            let legal = if game.state.to_move == 0 { game.state.legal() } else { 0 };
            assert_eq!(known, (view, legal), "{position:?}");
        });
    }
    let [deal, choose, redeal, double, tricks, layout, over] = phases;
    assert_eq!((deal, over), (9 * 150 * 20, 0));
    assert!(choose > 20_000 && redeal > 50 && double > 1000, "{phases:?}");
    assert!(tricks > 400_000 && layout > 150_000, "{phases:?}");
}

/// Mistakes happen when someone types a position. They lead to an error or to another position
/// that is possible, but never to a crash.
#[test]
fn mistakes_do_no_harm() {
    let mut random = Random::new([5, 6, 7]);
    let (mut errors, mut fine) = (0, 0);
    for rules in house_rules() {
        watch(rules, 0..20, |_, position| {
            let mut wrong = position.clone();
            let card = random.below(52) as Move;
            let place = random.below(wrong.moves.len() as u64 + 1) as usize;
            match random.below(9) {
                0 => wrong.hand ^= bit(card),
                1 => wrong.owner = random.below(4) as usize,
                2 => wrong.contract = Some(Contract::ALL[random.below(5) as usize]),
                3 => wrong.doubled[random.below(4) as usize] ^= bit(card),
                4 => wrong.moves.insert(place, random.below(64) as Move),
                5 if place > 0 => drop(wrong.moves.remove(place - 1)),
                6 if place > 1 => wrong.moves.swap(place - 1, place - 2),
                7 => wrong.used = random.below(32) as u8,
                _ => wrong.first = !wrong.first,
            }
            match wrong.view() {
                Err(error) => errors += usize::from(!error.is_empty()),
                Ok((view, legal)) => {
                    fine += 1;
                    let mine = view.to_move == 0 && view.phase != Phase::Deal;
                    assert_eq!(legal != 0, mine);
                    assert_eq!(legal & DECK & !view.hand, 0);
                    let hidden: u32 = view.hand_sizes[1..].iter().sum();
                    assert_eq!(view.unseen().count_ones(), hidden);
                }
            }
        });
    }
    assert!(errors > 5000 && fine > 1000, "{errors} errors, {fine} fine");
}

fn set(names: &str) -> Cards {
    names.split(' ').map(|name| bit(cards::parse(name).unwrap())).sum()
}

#[test]
fn the_errors_say_what_is_wrong() {
    let position = Position {
        owner: 3,
        contract: Some(Contract::Queens),
        hand: set("2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS"),
        kept: set("QH"),
        moves: ["KC", "3C", "8C", "7C", "5D"].map(|name| moves::parse(name).unwrap()).to_vec(),
        ..Position::default()
    };
    // Left led KC and won the trick, so 5D is theirs too.
    let (view, legal) = position.view().unwrap();
    assert_eq!((view.trick, legal), (vec![(3, cards::parse("5D").unwrap())], set("3D 9D KD")));
    let error = |change: &dyn Fn(&mut Position)| {
        let mut wrong = position.clone();
        change(&mut wrong);
        wrong.view().unwrap_err()
    };
    assert_eq!(
        error(&|p| p.hand &= !set("AS")),
        "your hand and the cards you played are 12 cards, not 13"
    );
    assert_eq!(error(&|p| p.hand ^= set("AS KC")), "KC is there twice");
    assert_eq!(error(&|p| p.hand |= set("4C")), "you never had 3C");
    assert_eq!(error(&|p| p.contract = None), "the contract is missing");
    assert_eq!(error(&|p| p.doubled[1] = set("QH")), "right cannot have QH");
    assert_eq!(
        error(&|p| p.doubled[1] = set("KH")),
        "a card is doubled that cannot be doubled here"
    );
}
