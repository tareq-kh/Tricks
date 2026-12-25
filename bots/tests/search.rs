//! Whether the search bot plays by the rules, always decides in the same way, and is strong.

use trix_bots::search::{self, Search};
use trix_bots::simple;
use trix_engine::cards::each;
use trix_engine::{Contract, Match, Phase, Rules};

/// The points of the search bot in this seat, in a match against three rule-based players.
fn points(seed: u64, bot: usize, rules: Rules, deals: u32) -> i32 {
    let mut game = Match::new(Some(seed), rules);
    while game.state.phase != Phase::Over {
        let (view, legal) = (game.view(game.state.to_move), game.state.legal());
        let mv = match view.seat == bot {
            true => search::choose(&view, legal, deals, &None),
            false => simple::choose(&view, legal),
        };
        game.play(mv).unwrap();
    }
    game.state.scores[bot]
}

/// Works on these numbers in four threads.
fn at_once<T: Send>(
    numbers: impl Iterator<Item = u64> + Clone + Send,
    work: impl Fn(u64) -> T + Sync,
) -> Vec<T> {
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|first| {
                let (numbers, work) = (numbers.clone().skip(first).step_by(4), &work);
                scope.spawn(move || numbers.map(work).collect::<Vec<_>>())
            })
            .collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
    })
}

#[test]
fn it_plays_under_every_house_rule() {
    // Every third combination has each pair of switches in all four positions.
    at_once((0..256).step_by(3), |switches| {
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
        points(switches, switches as usize % 4, rules, 2)
    });
}

#[test]
fn the_same_turn_always_gets_the_same_answer() {
    let mut game = Match::new(Some(3), Rules::default());
    while game.state.phase != Phase::Over {
        let (view, legal) = (game.view(game.state.to_move), game.state.legal());
        let think = || {
            let mut search = Search::new(&view, legal, None);
            search.think(5);
            search
        };
        let (one, two) = (think(), think());
        assert!(one.points().eq(two.points()));
        let mut moves: Vec<_> = one.points().map(|(mv, _)| mv).collect();
        moves.sort();
        assert!(each(legal).eq(moves));
        game.play(simple::choose(&view, legal)).unwrap();
    }
}

#[test]
fn it_wins_150_points_a_match_against_rule_based_players() {
    let points = at_once(0..48, |game| points(game / 4, game as usize % 4, Rules::default(), 40));
    let average = points.iter().sum::<i32>() / 48;
    assert!(average > 150, "only {average}");
}
