//! What the rule-based player does when the right move is clear, and how strong it is.

use trix_bots::simple::choose;
use trix_engine::cards::{self, Cards, DECK, bit};
use trix_engine::moves;
use trix_engine::{Contract, Match, Phase, Rules};

/// The set of cards in a text such as "AS KS 7H".
fn set(text: &str) -> Cards {
    let card = |name| cards::parse(name).unwrap_or_else(|| panic!("no card {name}"));
    text.split_whitespace().map(|name| bit(card(name))).sum()
}

/// What it plays after these moves, separated by commas. Seat 0 owns the kingdom and holds 7♥.
/// The hands are filled up with the rest of the deck, lowest cards first.
fn answer(rules: Rules, given: [&str; 4], before: &str) -> String {
    let mut hands = given.map(set);
    let mut rest = cards::each(DECK & !hands.iter().fold(0, |all, hand| all | hand));
    for hand in &mut hands {
        while hand.count_ones() < 13 {
            *hand |= bit(rest.next().expect("too many cards given"));
        }
    }
    let mut game = Match::new(None, rules);
    game.deal(hands).unwrap();
    for name in before.split(", ").filter(|name| !name.is_empty()) {
        let mv = moves::parse(name).unwrap_or_else(|| panic!("no move {name}"));
        game.play(mv).unwrap_or_else(|error| panic!("{name}: {error}"));
    }
    moves::name(choose(&game.view(game.state.to_move), game.state.legal()))
}

/// Nobody is asked anything before the first card.
fn no_questions() -> Rules {
    Rules { doubling: false, redeal: false, ..Rules::default() }
}

#[test]
fn it_picks_the_contract_its_hand_is_good_for() {
    let low = "2C 3C 4C 5C 2D 3D 4D 2S 3S 4S 5S 7H 3H";
    assert_eq!(answer(Rules::default(), [low, "", "", ""], ""), "ltoosh");
    assert_eq!(
        answer(Rules::default(), ["KH QH TH 9H 8H 7H 3H 2H 4C 5C 6S 7S 8D", "", "", ""], ""),
        "king"
    );
    let middle = "7H 8H 9H TH JH QH 9C TC JC QC 9S TS JS";
    assert_eq!(answer(Rules::default(), [middle, "", "", ""], ""), "trix");
}

#[test]
fn it_doubles_cards_it_can_get_rid_of() {
    let safe = "KH 2H 3H 4H 7H 2C 3C 4C 5C 6C 2S 3S 4S";
    assert_eq!(answer(Rules::default(), [safe, "", "", ""], "king"), "double KH");
    let hidden = "7H QS 2S 3S 4S 2C 3C 4C 5C 6C 2D 3D 4D";
    assert_eq!(answer(Rules::default(), [hidden, "", "", ""], "queens"), "double QS");
    let alone = "7H 8H 9H QS KS AS 9C TC JC KC 9D TD JD";
    assert_eq!(answer(Rules::default(), [alone, "", "", ""], "queens"), "pass");
}

#[test]
fn it_demands_new_cards_when_it_can() {
    assert_eq!(answer(Rules::default(), ["7H 2C 2D 2H 2S", "", "", ""], "trix"), "redeal");
}

#[test]
fn it_throws_the_worst_card_when_it_cannot_follow() {
    let throws = |contract: &str, no_clubs: &str| {
        answer(no_questions(), ["7H 4C", no_clubs, "", ""], &format!("{contract}, 4C"))
    };
    assert_eq!(throws("king", "KH 2H 3H 4H AS 5S 4S 3S 2D 3D 4D 5D AD"), "KH");
    assert_eq!(throws("queens", "QD 2D 3D 2S 3S 4S 5S 6S 7S 3H 4H 5H 6H"), "QD");
    assert_eq!(throws("diamonds", "AD 2D 3D 2S 3S 4S 5S 6S 7S 3H 4H 5H 6H"), "AD");
    assert_eq!(throws("ltoosh", "AS KH 2H 3H 2S 3S 4S 5S 2D 3D 4D 5D 6D"), "KH");
}

#[test]
fn it_stays_just_under_the_best_card() {
    let given = ["7H 9C 3C 4C 5C", "2C 7C KC", "6C 8C", ""];
    assert_eq!(answer(no_questions(), given, "ltoosh, 9C"), "7C");
}

#[test]
fn it_wins_with_the_highest_card_when_it_has_to_win() {
    let given = ["7H 2C JC QC KC", "3C", "4C", "TC AC"];
    assert_eq!(answer(no_questions(), given, "ltoosh, 2C, 3C, 4C"), "AC");
}

#[test]
fn it_opens_its_own_long_suit_in_trix() {
    let hand = "7H JC JD TD 9D 8D 7D 6D 5D 3S 4S AS KS";
    assert_eq!(answer(no_questions(), [hand, "", "", ""], "trix"), "JD");
}

/// Plays a match of the rule-based player in one seat against a player who picks at random.
fn against_random(seed: u64, bot: usize, rules: Rules) -> Match {
    let mut random = seed + 1;
    let mut game = Match::new(Some(seed), rules);
    while game.state.phase != Phase::Over {
        let legal = game.state.legal();
        let mv = if game.state.to_move == bot {
            choose(&game.view(bot), legal)
        } else {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let skip = (random >> 33) as usize % legal.count_ones() as usize;
            cards::each(legal).nth(skip).unwrap()
        };
        game.play(mv).unwrap();
    }
    game
}

#[test]
fn it_plays_under_every_house_rule() {
    for switches in 0..256u32 {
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
        let game = against_random(switches.into(), switches as usize % 4, rules);
        assert!(game.state.scores[switches as usize % 4] > 0, "{rules:?} {:?}", game.state.scores);
    }
}

#[test]
fn it_wins_600_points_a_match_against_random_players() {
    let matches = 400;
    let score = |seed| {
        against_random(seed, seed as usize % 4, Rules::default()).state.scores[seed as usize % 4]
    };
    let total: i32 = (0..matches).map(score).sum();
    assert!(total / matches as i32 > 600, "only {}", total / matches as i32);
}
