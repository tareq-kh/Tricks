//! One or more tests for every rule in `RULES.md`, each on a hand-made deal.

use trix_engine::cards::{self, CLUBS, Cards, DECK, DIAMONDS, HEARTS, QUEENS, SPADES, bit};
use trix_engine::moves::{self, PASS};
use trix_engine::{Contract, Error, Phase, Rules, State};

/// The set of cards in a text such as "AS KS 7H".
fn set(text: &str) -> Cards {
    let card = |name| cards::parse(name).unwrap_or_else(|| panic!("no card {name}"));
    text.split_whitespace().map(|name| bit(card(name))).sum()
}

/// Four full hands: these cards, then the rest of the deck to the first seats with room.
fn hands(given: [&str; 4]) -> [Cards; 4] {
    let mut hands = given.map(set);
    let mut rest = cards::each(DECK & !hands.iter().fold(0, |all, hand| all | hand));
    for hand in &mut hands {
        while hand.count_ones() < 13 {
            *hand |= bit(rest.next().expect("too many cards given"));
        }
    }
    hands
}

/// The first deal of a match under these rules.
fn start(rules: Rules, given: [&str; 4]) -> State {
    let mut state = State::new(rules);
    state.deal(hands(given)).unwrap();
    state
}

/// Plays moves given by name, separated by commas.
fn play(state: &mut State, names: &str) {
    for name in names.split(',').map(str::trim) {
        let mv = moves::parse(name).unwrap_or_else(|| panic!("no move {name}"));
        state.play(mv).unwrap_or_else(|error| panic!("{error}"));
    }
}

/// Plays the lowest legal move this many times.
fn play_lowest(state: &mut State, times: usize) {
    for _ in 0..times {
        state.play(state.legal().trailing_zeros() as u8).unwrap();
    }
}

/// Plays the lowest legal move until the deal is over.
fn finish(state: &mut State) {
    while !matches!(state.phase, Phase::Deal | Phase::Over) {
        play_lowest(state, 1);
    }
}

/// Answers every question about doubling: yes for these cards, no for the others.
fn double_only(state: &mut State, yes: &str) {
    while let Some(card) = state.asked() {
        let double = set(yes) & bit(card) != 0;
        state.play(if double { moves::double(card) } else { PASS }).unwrap();
    }
}

fn legal(state: &State) -> String {
    let moves = (0..64).filter(|mv| state.legal() >> mv & 1 == 1);
    moves.map(moves::name).collect::<Vec<_>>().join(", ")
}

fn no_doubling() -> Rules {
    Rules { doubling: false, ..Rules::default() }
}

fn no_redeal() -> Rules {
    Rules { redeal: false, ..Rules::default() }
}

// The match

#[test]
fn the_seven_of_hearts_decides_the_first_owner() {
    for owner in 0..4 {
        let mut given = [""; 4];
        given[owner] = "7H";
        let state = start(Rules::default(), given);
        assert_eq!((state.phase, state.owner, state.to_move), (Phase::Choose, owner, owner));
        for seat in 0..4 {
            let known = if seat == owner { 0 } else { set("7H") };
            assert_eq!(state.excluded[seat], known, "everyone knows who holds it");
        }
    }
}

#[test]
fn a_match_is_four_kingdoms_of_five_contracts() {
    let mut state = State::new(Rules::default());
    let mut played = Vec::new();
    while state.phase != Phase::Over {
        state.deal(hands(["", "", "7H", ""])).unwrap();
        let owner = state.owner;
        // Always the last contract still allowed.
        state.play(63 - state.legal().leading_zeros() as u8).unwrap();
        let contract = state.contract.unwrap();
        while matches!(state.phase, Phase::Double | Phase::Redeal) {
            state.play(PASS).unwrap();
        }
        assert_eq!(state.to_move, owner, "the owner plays first");
        finish(&mut state);
        played.push((owner, contract));
    }
    let kingdom = |owner| Contract::ALL.into_iter().rev().map(move |contract| (owner, contract));
    let expected: Vec<_> = [2, 3, 0, 1].into_iter().flat_map(kingdom).collect();
    assert_eq!(played, expected);
    assert_eq!(state.scores.iter().sum::<i32>(), 0);
    assert_eq!((state.legal(), state.deal, state.owner), (0, 20, 1), "nothing comes after it");
}

#[test]
fn the_owner_picks_any_contract_not_used_yet() {
    let mut state = start(Rules::default(), ["7H", "", "", ""]);
    assert_eq!(legal(&state), "king, queens, diamonds, ltoosh, trix");
    play(&mut state, "diamonds");
    finish(&mut state);
    state.deal(hands([""; 4])).unwrap();
    assert_eq!(legal(&state), "king, queens, ltoosh, trix");
}

#[test]
fn a_fixed_contract_order_leaves_no_choice() {
    use Contract::*;
    let order = [Trix, Queens, King, Diamonds, Ltoosh];
    let mut state = State::new(Rules { contract_order: Some(order), ..Rules::default() });
    for contract in order.into_iter().chain(order) {
        state.deal(hands([""; 4])).unwrap();
        assert_eq!(legal(&state), contract.name());
        play(&mut state, contract.name());
        while matches!(state.phase, Phase::Double | Phase::Redeal) {
            state.play(PASS).unwrap();
        }
        finish(&mut state);
    }
}

// Tricks

const CLUBS_BUT_THE_TWO: &str = "7H 3C 4C 5C 6C 7C 8C 9C TC JC QC KC AC";

#[test]
fn players_follow_suit_and_the_highest_card_of_that_suit_wins() {
    let given = ["7H 2C 3C 4C 5C 6C 7C 9C", "8C JC AC", "AS KS QS", "TC QC KC"];
    let mut state = start(no_doubling(), given);
    play(&mut state, "ltoosh, 5C");
    assert_eq!(legal(&state), "8C, JC, AC", "seat 1 has clubs, so it must follow");
    play(&mut state, "8C");
    assert_eq!(state.legal(), state.hands[2], "seat 2 has none, so anything goes");
    play(&mut state, "AS");
    assert_eq!(state.excluded[2] & CLUBS, CLUBS, "everyone saw that");
    let trick: Vec<_> = state.trick().iter().map(|&card| cards::name(card)).collect();
    assert_eq!(trick, ["5C", "8C", "AS"], "in the order they were played");
    play(&mut state, "TC");
    // The ten of clubs beats the ace of spades, which is not of the suit led.
    assert_eq!((state.leader, state.to_move), (3, 3), "the winner leads");
    assert_eq!(state.points, [0, 0, 0, -15]);
    assert_eq!(state.captured, [0, 0, 0, set("5C 8C AS TC")]);
}

#[test]
fn penalties_go_to_whoever_wins_the_trick() {
    // Seat 0 holds every club but the two, so it wins whatever the others throw.
    let given = [CLUBS_BUT_THE_TWO, "KH QH 2D", "QS 4D 5D", "2C QD 6D"];
    let score = |rules: Rules, contract: &str| {
        let mut state = start(rules, given);
        play(&mut state, contract);
        for name in "3C, KH, QS, 2C, 4C, QH, 4D, QD, 5C, 2D, 5D, 6D".split(", ") {
            if state.phase == Phase::Tricks {
                play(&mut state, name);
            }
        }
        assert_eq!(state.points[1..], [0; 3]);
        state.points[0]
    };
    assert_eq!(score(no_doubling(), "king"), -75);
    assert_eq!(score(no_doubling(), "queens"), -75, "three queens at 25 each");
    assert_eq!(score(no_doubling(), "diamonds"), -50, "five diamonds");
    assert_eq!(score(no_doubling(), "ltoosh"), -45, "three tricks");
    let swapped = Rules { swapped_points: true, ..no_doubling() };
    assert_eq!(score(swapped, "diamonds"), -75);
    assert_eq!(score(swapped, "ltoosh"), -30);
}

#[test]
fn hearts_are_led_in_king_of_hearts_only_from_a_hand_of_hearts() {
    let given = ["7H 8H 2C", "3C KC", "4C", "5C"];
    let free = Rules { free_heart_leads: true, ..no_doubling() };
    for (rules, contract, barred) in [
        (no_doubling(), "king", HEARTS),
        (free, "king", 0),
        (no_doubling(), "queens", 0),
        (no_doubling(), "diamonds", 0),
        (no_doubling(), "ltoosh", 0),
    ] {
        let mut state = start(rules, given);
        play(&mut state, contract);
        assert_eq!(state.legal(), state.hands[0] & !barred, "{contract}");
    }

    let hearts = "2H 3H 4H 5H 6H 7H 8H 9H TH JH QH AH AC";
    let mut state = start(no_doubling(), [hearts, "KH 2C", "3C", "4C"]);
    play(&mut state, "king, AC, 2C, 3C, 4C");
    assert_eq!(state.legal(), state.hands[0], "only hearts are left, so they may be led");
    play(&mut state, "2H");
    assert_eq!(state.excluded[0], DECK & !HEARTS, "everyone knows the rest is hearts");
}

#[test]
fn a_forced_discard_must_be_a_penalty_card() {
    let given = [CLUBS_BUT_THE_TWO, "KH QH 2D 5D QS AS", "3D 2C", "4D"];
    let forced = Rules { forced_discard: true, ..no_doubling() };
    for (contract, must) in
        [("king", set("KH")), ("queens", QUEENS), ("diamonds", DIAMONDS), ("ltoosh", DECK)]
    {
        let mut state = start(forced, given);
        play(&mut state, &format!("{contract}, 3C"));
        assert_eq!(state.legal(), state.hands[1] & must, "{contract}");
        let mut state = start(no_doubling(), given);
        play(&mut state, &format!("{contract}, 3C"));
        assert_eq!(state.legal(), state.hands[1], "without the rule, anything goes");
    }

    // Seat 3 has no clubs and no queen, so it may throw anything, and everyone learns that.
    let mut state = start(forced, [CLUBS_BUT_THE_TWO, "KH QH QD QS", "2C", "4D"]);
    play(&mut state, "queens, 3C, QH, 2C");
    assert_eq!(state.legal(), state.hands[3]);
    play(&mut state, "4D");
    assert_eq!(state.excluded[3] & QUEENS, QUEENS);
}

// Doubling

/// Seat 0 owns the kingdom. Seat 1 has no spade but the queen, seat 2 only the two, seat 3 none.
const LONE_QUEEN: [&str; 4] = ["7H 3S 4S 5S 6S 7S 8S 9S TS JS KS AS 2C", "QS", "2S", "3C"];

/// The same, except that seat 1 owns the kingdom.
const LONE_QUEEN_LEADS: [&str; 4] = ["8H 3S 4S 5S 6S 7S 8S 9S TS JS KS AS 2C", "7H QS", "2S", "3C"];

/// The points after one trick of Queens in which only Q♠ falls.
fn queen_trick(rules: Rules, given: [&str; 4], double: &str, plays: &str) -> [i32; 4] {
    let mut state = start(rules, given);
    play(&mut state, "queens");
    double_only(&mut state, double);
    for name in plays.split(", ") {
        match name {
            "lowest" => play_lowest(&mut state, 1),
            _ => play(&mut state, name),
        }
    }
    assert!(state.trick().is_empty(), "the trick is complete");
    assert_eq!(state.captured.iter().sum::<Cards>() & QUEENS, set("QS"));
    state.points
}

#[test]
fn a_doubled_queen() {
    let rules = Rules::default();
    let taken = "KS, QS, 2S, lowest";
    assert_eq!(queen_trick(rules, LONE_QUEEN, "", taken), [-25, 0, 0, 0]);
    assert_eq!(queen_trick(rules, LONE_QUEEN, "QS", taken), [-50, 25, 0, 0]);

    // Seat 0 leads a low spade and draws the queen out, so seat 1 wins it.
    let drawn = "3S, QS, 2S, lowest";
    assert_eq!(queen_trick(rules, LONE_QUEEN, "", drawn), [0, -25, 0, 0]);
    assert_eq!(queen_trick(rules, LONE_QUEEN, "QS", drawn), [25, -50, 0, 0]);

    // Seat 1 leads the queen itself and wins.
    let led = "QS, 2S, lowest, 3S";
    assert_eq!(queen_trick(rules, LONE_QUEEN_LEADS, "", led), [0, -25, 0, 0]);
    assert_eq!(queen_trick(rules, LONE_QUEEN_LEADS, "QS", led), [0, -25, 0, 0]);

    // Under the milder house rule, winning your own queen never costs more than 25.
    let mild = Rules { own_double_pays_leader: false, ..rules };
    assert_eq!(queen_trick(mild, LONE_QUEEN, "QS", taken), [-50, 25, 0, 0]);
    assert_eq!(queen_trick(mild, LONE_QUEEN, "QS", drawn), [0, -25, 0, 0]);
    assert_eq!(queen_trick(mild, LONE_QUEEN_LEADS, "QS", led), [0, -25, 0, 0]);
}

#[test]
fn a_doubled_king_of_hearts() {
    // Seat 0 runs out of other suits at once and can then lead hearts at the lone king.
    let hearts = "2H 3H 4H 5H 6H 7H 8H 9H TH JH QH AH AC";
    let after = |double: &str, leads: &str| {
        let mut state = start(Rules::default(), [hearts, "KH 2C", "3C", "4C"]);
        play(&mut state, "king");
        double_only(&mut state, double);
        play(&mut state, "AC, 2C, 3C, 4C");
        play(&mut state, leads);
        play_lowest(&mut state, 2);
        assert_eq!(state.phase, Phase::Deal, "the king is gone, so the deal is over");
        state.points
    };
    assert_eq!(after("", "AH, KH"), [-75, 0, 0, 0]);
    assert_eq!(after("KH", "AH, KH"), [-150, 75, 0, 0], "another player takes it");
    assert_eq!(after("", "2H, KH"), [0, -75, 0, 0]);
    assert_eq!(after("KH", "2H, KH"), [75, -150, 0, 0], "its holder wins it on seat 0's lead");

    let all_hearts = "2H 3H 4H 5H 6H 7H 8H 9H TH JH QH AH KH";
    let mut state = start(Rules::default(), [all_hearts, "", "", ""]);
    play(&mut state, "king, double KH, KH");
    play_lowest(&mut state, 3);
    assert_eq!(state.points, [-75, 0, 0, 0], "its holder leads it and wins");
}

#[test]
fn doubling_is_asked_once_around_from_the_owner() {
    let given = ["QC", "KH QD", "7H QH", "QS"];
    let mut state = start(Rules::default(), given);
    play(&mut state, "queens");
    let mut asked = Vec::new();
    while let Some(card) = state.asked() {
        assert_eq!(state.legal(), 1 << PASS | 1 << moves::double(card));
        asked.push((state.to_move, cards::name(card)));
        play(&mut state, if asked.len() == 2 { "double QS" } else { "pass" });
    }
    let expected = [(2, "QH"), (3, "QS"), (0, "QC"), (1, "QD")];
    assert_eq!(asked, expected.map(|(seat, card)| (seat, card.to_string())));
    assert_eq!(state.doubled, [0, 0, 0, set("QS")]);
    assert_eq!(state.excluded.map(|cards| cards & set("QS") != 0), [true, true, true, false]);
    assert_eq!((state.phase, state.to_move), (Phase::Tricks, 2));

    // One player with several queens answers for each.
    let mut state = start(Rules::default(), ["7H", "QC QD QH QS", "", ""]);
    play(&mut state, "queens, double QC, pass, double QH, double QS");
    assert_eq!((state.doubled[1], state.phase), (set("QC QH QS"), Phase::Tricks));
}

#[test]
fn only_the_king_of_hearts_and_queens_can_be_doubled() {
    let given = ["QC", "KH QD", "7H QH", "QS"];
    let mut state = start(Rules::default(), given);
    play(&mut state, "king");
    assert_eq!((state.to_move, legal(&state).as_str()), (1, "pass, double KH"));
    for contract in ["diamonds", "ltoosh"] {
        let mut state = start(Rules::default(), given);
        play(&mut state, contract);
        assert_eq!(state.phase, Phase::Tricks, "{contract}");
    }
    for contract in ["king", "queens"] {
        let mut state = start(no_doubling(), given);
        play(&mut state, contract);
        assert_eq!(state.phase, Phase::Tricks, "{contract} with doubling switched off");
    }
}

// Trix

#[test]
fn trix_is_built_up_and_down_from_the_jacks() {
    let given = ["7H JC TC QC JD", "JH 9C KC", "AC 2C", "JS 8C"];
    let mut state = start(no_redeal(), given);
    play(&mut state, "trix");
    assert_eq!(legal(&state), "JC, JD", "only jacks fit an empty table");
    play(&mut state, "JC");
    assert_eq!(legal(&state), "JH", "the 9 and the king of clubs do not fit yet");
    play(&mut state, "JH");
    play_lowest(&mut state, 2);
    play(&mut state, "QC");
    assert!(legal(&state).contains("KC"), "the king fits on the queen");
    assert!(!legal(&state).contains("9C"), "the 9 still waits for the 10");
}

#[test]
fn you_pass_in_trix_only_with_nothing_to_lay() {
    // Seat 0 holds every card that fits next to the jack of clubs, and all the jacks.
    let mut state = start(no_redeal(), ["7H JC JD JH JS TC QC", "", "", ""]);
    play(&mut state, "trix");
    assert_eq!(legal(&state), "JC, JD, JH, JS", "with a card to lay, passing is not allowed");
    play(&mut state, "JC");
    for seat in 1..4 {
        assert_eq!((state.to_move, legal(&state).as_str()), (seat, "pass"));
        play(&mut state, "pass");
        assert_eq!(state.excluded[seat] & set("TC QC JD JH JS"), set("TC QC JD JH JS"));
    }
    assert_eq!((state.to_move, state.legal()), (0, set("JD JH JS TC QC")));
}

#[test]
fn trix_pays_in_the_order_players_run_out() {
    // One suit each: every player lays their own suit, one card per turn.
    let suit = |suit: u8| {
        cards::each(cards::suit_cards(suit)).map(cards::name).collect::<Vec<_>>().join(" ")
    };
    let given = [suit(2), suit(0), suit(1), suit(3)];
    let mut state = start(Rules::default(), given.each_ref().map(String::as_str));
    play(&mut state, "trix");
    let mut turns = Vec::new();
    while state.phase == Phase::Layout {
        turns.push(state.to_move);
        play_lowest(&mut state, 1);
    }
    assert_eq!(state.points, [200, 150, 100, 50]);
    assert_eq!(turns.len(), 51, "the last card never needs to be laid");
    assert!(turns.iter().enumerate().all(|(i, &seat)| seat == i % 4));
}

#[test]
fn a_player_who_is_out_is_skipped() {
    let mut state = start(no_redeal(), [""; 4]);
    play(&mut state, "trix");
    while state.phase == Phase::Layout {
        assert_ne!(state.hands[state.to_move], 0);
        state.play(63 - state.legal().leading_zeros() as u8).unwrap();
    }
    let mut points = state.points;
    points.sort();
    assert_eq!(points, [50, 100, 150, 200]);
}

// New cards in Trix

#[test]
fn a_terrible_hand_may_demand_new_cards() {
    for (seat_2, seat_3, terrible) in [
        ("2C 2D 2H 2S", "3C 3D 3H 3S", true),
        ("2C 2D 2H 3S", "2S 3C 3D 3H", true),
        ("2D 2H 2S 3C", "2C 3D 3H 3S", true),
        ("2C 2D 2H 3H", "2S 3C 3D 3S", false),
        ("2C 2D 3H 3S", "2H 2S 3C 3D", false),
    ] {
        let mut state = start(Rules::default(), ["7H", "", seat_2, seat_3]);
        play(&mut state, "trix");
        let expected = if terrible { (Phase::Redeal, 2) } else { (Phase::Layout, 0) };
        assert_eq!((state.phase, state.to_move), expected, "{seat_2}");
        for contract in ["king", "queens", "diamonds", "ltoosh"] {
            let mut state = start(Rules::default(), ["7H", "", seat_2, seat_3]);
            play(&mut state, contract);
            assert_ne!(state.phase, Phase::Redeal, "only in Trix");
        }
    }
}

#[test]
fn after_new_cards_the_owner_chooses_again() {
    let mut state = start(Rules::default(), ["7H", "2C 2D 2H 2S", "", ""]);
    play(&mut state, "trix");
    assert_eq!((state.to_move, legal(&state).as_str()), (1, "pass, redeal"));
    play(&mut state, "redeal");
    assert_eq!((state.phase, state.deal, state.redeals, state.contract), (Phase::Deal, 0, 1, None));
    // Seat 3 gets 7♥ this time, but the kingdom stays with seat 0.
    state.deal(hands(["", "", "", "7H"])).unwrap();
    assert_eq!((state.owner, state.to_move), (0, 0));
    assert_eq!(legal(&state), "king, queens, diamonds, ltoosh, trix", "Trix is still allowed");
    assert_eq!(state.excluded, [0; 4], "nobody knows where 7♥ is now");
}

#[test]
fn new_cards_can_be_declined_or_switched_off() {
    let given = ["7H", "2C 2D 2H 2S", "", ""];
    let mut state = start(Rules::default(), given);
    play(&mut state, "trix, pass");
    assert_eq!((state.phase, state.to_move), (Phase::Layout, 0));
    let mut state = start(no_redeal(), given);
    play(&mut state, "trix");
    assert_eq!((state.phase, state.to_move), (Phase::Layout, 0));
}

// The end of a deal

#[test]
fn a_deal_stops_when_no_points_are_left() {
    let to_the_end = Rules { stop_early: false, ..no_doubling() };
    for (rules, expected) in [(no_doubling(), 4), (to_the_end, 52)] {
        let mut state = start(rules, [CLUBS_BUT_THE_TWO, "KH", "2C", ""]);
        play(&mut state, "king, 3C, KH");
        let mut plays = 2;
        while state.phase == Phase::Tricks {
            play_lowest(&mut state, 1);
            plays += 1;
        }
        assert_eq!((plays, state.scores), (expected, [-75, 0, 0, 0]));
        assert_eq!((state.deal, state.hands), (1, [0; 4]));
    }
}

#[test]
fn queens_and_diamonds_stop_with_the_last_penalty_card() {
    for (contract, costly) in [("queens", QUEENS), ("diamonds", DIAMONDS)] {
        let mut state = start(no_doubling(), ["7H", "", "", ""]);
        play(&mut state, contract);
        while state.phase == Phase::Tricks {
            let taken = state.captured.iter().sum::<Cards>();
            assert_ne!(taken & costly, costly, "no trick starts once everything is taken");
            play_lowest(&mut state, 1);
        }
        assert_eq!(state.captured.iter().sum::<Cards>() & costly, costly);
    }
}

// What the engine refuses

#[test]
fn a_refused_move_changes_nothing() {
    let mut state = start(Rules::default(), ["7H", "", "", ""]);
    let before = state;
    for mv in 0..=255u8 {
        if mv >= 64 || before.legal() >> mv & 1 == 0 {
            assert_eq!(state.play(mv), Err(Error::Illegal(mv)));
        }
    }
    assert_eq!(state.deal([0; 4]), Err(Error::NotDealing));
    assert_eq!(state, before);
    assert_eq!(state.play(22).unwrap_err().to_string(), "7H is not legal now");
    assert_eq!(state.play(64).unwrap_err().to_string(), "there is no move 64");
}

#[test]
fn a_deal_must_be_a_whole_deck() {
    let good = hands([""; 4]);
    let mut uneven = good;
    let ace_of_spades = set("AS");
    uneven[0] ^= ace_of_spades;
    uneven[3] ^= ace_of_spades;
    let mut twice = good;
    twice[1] = good[0];
    for bad in [uneven, twice, [0; 4]] {
        assert_eq!(State::new(Rules::default()).deal(bad), Err(Error::BadDeal));
    }
}

#[test]
fn names_read_back() {
    for (suit, letter) in [(CLUBS, 'C'), (DIAMONDS, 'D'), (HEARTS, 'H'), (SPADES, 'S')] {
        assert_eq!(suit.count_ones(), 13);
        assert!(cards::each(suit).all(|card| cards::name(card).ends_with(letter)));
    }
    for mv in 0..64 {
        assert_eq!(moves::parse(&moves::name(mv)), Some(mv));
    }
    for wrong in ["1H", "7h", "", "double 7H", "PASS"] {
        assert_eq!(moves::parse(wrong), None);
    }
    for (card, move_name) in [("KH", "double KH"), ("QC", "double QC"), ("QS", "double QS")] {
        assert_eq!(moves::name(moves::double(cards::parse(card).unwrap())), move_name);
    }
}
