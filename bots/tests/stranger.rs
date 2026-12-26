//! Whether the strangers follow the rules, and whether each of them has its own way to play.

use trix_bots::arena::{Player, compare};
use trix_bots::stranger::Stranger;
use trix_engine::cards::each;
use trix_engine::{Contract, Match, Phase, Random, Rules};

#[test]
fn they_play_under_every_house_rule() {
    for switches in 0..256u64 {
        let on = |i: u32| switches >> i & 1 == 1;
        let rules = Rules {
            doubling: on(0),
            contract_order: on(1).then_some(Contract::ALL),
            free_heart_leads: on(2),
            forced_discard: on(3),
            own_double_pays_leader: on(4),
            swapped_points: on(5),
            redeal: on(6),
            stop_early: on(7),
        };
        let players = [0, 1, 2, 3].map(|seat| Stranger::new([switches, seat, 0]));
        let mut random = Random::new([switches, 0, 1]);
        let mut game = Match::new(Some(switches), rules);
        while game.state.phase != Phase::Over {
            let (view, legal) = (game.view(game.state.to_move), game.state.legal());
            game.play(players[view.seat].choose(&view, legal, &mut random)).unwrap();
        }
    }
}

/// In the same places, one stranger always does the same, unless it is careless, and others often
/// do something else.
#[test]
fn each_one_has_its_own_habits() {
    let choices = |seed| {
        let player = Stranger::new([seed, 0, 0]);
        let mut random = Random::new([5, 5, 5]);
        let mut game = Match::new(Some(1), Rules::default());
        let mut choices = vec![];
        while game.state.phase != Phase::Over {
            let (view, legal) = (game.view(game.state.to_move), game.state.legal());
            if legal.count_ones() > 1 {
                choices.push(player.choose(&view, legal, &mut Random::new([1, 1, 1])));
            }
            let skip = random.below(legal.count_ones().into()) as usize;
            game.play(each(legal).nth(skip).unwrap()).unwrap();
        }
        choices
    };
    let same = |one: &[u8], other: &[u8]| {
        one.iter().zip(other).filter(|(a, b)| a == b).count() as f64 / one.len() as f64
    };
    let players: Vec<_> = (0..20).map(choices).collect();
    assert_eq!(players[3], choices(3));
    for (i, one) in players.iter().enumerate() {
        for other in &players[..i] {
            let same = same(one, other);
            assert!((0.2..0.9).contains(&same), "{:.0}% of the moves are the same", 100.0 * same);
        }
    }
}

/// They know what the game is about, but whoever plays by good rules is much better.
#[test]
fn they_are_amateurs() {
    let points = |one, others| {
        let [one, others] = [one, others].map(|name| Player::new(name).unwrap());
        compare(&one, &others, 200).points.value
    };
    let [amateur, expert] = [points("stranger", "random"), points("simple", "stranger")];
    println!("{amateur:+.0} points among random players, and {expert:+.0} for the rule-based one");
    assert!(amateur > 100.0 && expert > 100.0, "{amateur:+.0} and {expert:+.0}");
}
