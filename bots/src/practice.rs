//! Deals that a network learns from.
//!
//! In every deal, one seat belongs to the player who learns. The other three belong to opponents
//! who stay the same for a while: when all four change at once, they can end up going round in
//! circles. In some deals, they are rule-based players, because networks that only ever meet each
//! other do worse against other kinds of players.
//!
//! Now and then, a turn of the learner becomes an exercise: every legal move is tried on the real
//! cards, and after each one the players play the deal to its end. The points that the moves
//! brought are what the network should have expected. The cards are the same for every move, so
//! good or bad luck cancels out. While the deal is played to its end, all players still see only
//! what their seats may know.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use trix_engine::cards::each;
use trix_engine::moves::Move;
use trix_engine::{Match, Phase, Random, Rules};

use crate::inputs::{History, Inputs, inputs};
use crate::network::{Memory, Network, PARTS, part};
use crate::search::alike;
use crate::table::{Players, choose, finish};

/// How many exercises may wait until someone takes them. Then the players take a break.
const ROOM: usize = 1 << 20;

/// One turn, with what each move brought.
#[derive(Clone)]
pub struct Exercise {
    pub inputs: Inputs,
    pub legal: u64,
    /// The points from this turn until the end of the deal, for every legal move. For a contract,
    /// how much better than the average player it went.
    pub points: [i16; 64],
}

/// Who plays. Without any network, it is the rule-based player.
#[derive(Clone, Default)]
pub struct Team {
    pub learner: Option<Arc<Network>>,
    /// One of these networks plays the other three seats of a deal. The newest one is the last.
    pub opponents: Vec<Arc<Network>>,
}

/// How the players practise.
#[derive(Clone, Copy)]
pub struct Habits {
    /// How often a turn with a card becomes an exercise. Other turns of the learner always do.
    pub exercises: f64,
    /// How often a player makes any legal move instead of the best one.
    pub random_moves: f64,
    /// How often the opponent is one of the older ones instead of the newest.
    pub older: f64,
    /// How often it is the rule-based player instead of a network.
    pub rules: f64,
}

/// Players who practise in the background until this is dropped.
pub struct Practice {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

struct Shared {
    habits: Habits,
    team: Mutex<Arc<Team>>,
    /// The exercises for each network that nobody has taken yet.
    waiting: Mutex<[Vec<Exercise>; PARTS]>,
    /// Exercises came in or were taken.
    changed: Condvar,
    matches: AtomicU64,
    stop: AtomicBool,
}

impl Practice {
    /// Starts to play in this many threads. Each seed leads to other cards.
    pub fn start(threads: usize, seed: u64, habits: Habits, team: Team) -> Practice {
        let shared = Arc::new(Shared {
            habits,
            team: Mutex::new(Arc::new(team)),
            waiting: Mutex::default(),
            changed: Condvar::new(),
            matches: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        });
        let play = |_| {
            let shared = shared.clone();
            std::thread::spawn(move || {
                while !shared.stop.load(Ordering::Relaxed) {
                    let number = shared.matches.fetch_add(1, Ordering::Relaxed);
                    let team = shared.team.lock().unwrap().clone();
                    let mut random = Random::new([seed, number, 0]);
                    let exercises = play_match(&team, &shared.habits, &mut random);
                    shared.put(exercises);
                }
            })
        };
        let threads = (0..threads).map(play).collect();
        Practice { shared, threads }
    }

    /// Lets these players take over. Matches that have started go on with the ones before.
    pub fn change(&self, team: Team) {
        *self.shared.team.lock().unwrap() = Arc::new(team);
    }

    /// Takes all exercises as soon as there are this many, or else after this time. There is one
    /// list for each network.
    pub fn take(&self, count: usize, patience: Duration) -> [Vec<Exercise>; PARTS] {
        assert!(self.threads.iter().all(|thread| !thread.is_finished()), "a player has crashed");
        let waiting = self.shared.waiting.lock().unwrap();
        let too_few = |waiting: &mut [Vec<Exercise>; PARTS]| number(waiting) < count;
        let (mut waiting, _) =
            self.shared.changed.wait_timeout_while(waiting, patience, too_few).unwrap();
        let taken = std::mem::take(&mut *waiting);
        self.shared.changed.notify_all();
        taken
    }

    /// How many matches have been started.
    pub fn matches(&self) -> u64 {
        self.shared.matches.load(Ordering::Relaxed)
    }
}

impl Drop for Practice {
    fn drop(&mut self) {
        // With the lock, so that nobody is just about to wait.
        let waiting = self.shared.waiting.lock();
        self.shared.stop.store(true, Ordering::Relaxed);
        drop(waiting);
        self.shared.changed.notify_all();
        for thread in self.threads.drain(..) {
            // If it has crashed, `take` has said so.
            let _ = thread.join();
        }
    }
}

impl Shared {
    /// Waits until there is room, and adds these exercises.
    fn put(&self, exercises: Vec<(usize, Exercise)>) {
        let full = |waiting: &mut [Vec<Exercise>; PARTS]| {
            number(waiting) > ROOM && !self.stop.load(Ordering::Relaxed)
        };
        let waiting = self.waiting.lock().unwrap();
        let mut waiting = self.changed.wait_while(waiting, full).unwrap();
        for (part, exercise) in exercises {
            waiting[part].push(exercise);
        }
        self.changed.notify_all();
    }
}

fn number(waiting: &[Vec<Exercise>; PARTS]) -> usize {
    waiting.iter().map(Vec::len).sum()
}

/// Plays one match and returns its exercises, each with the number of its network.
pub fn play_match(team: &Team, habits: &Habits, random: &mut Random) -> Vec<(usize, Exercise)> {
    let mut game = Match::new(Some(random.below(u64::MAX)), Rules::default());
    let mut exercises = Vec::new();
    while game.state.phase != Phase::Over {
        let learner = random.below(4) as usize;
        let opponent = match &team.opponents[..] {
            _ if random.unit() < habits.rules => None,
            [older @ .., _] if !older.is_empty() && random.unit() < habits.older => {
                Some(&older[random.below(older.len() as u64) as usize])
            }
            opponents => opponents.last(),
        };
        let mut players = [opponent.map(Arc::as_ref); 4];
        players[learner] = team.learner.as_deref();
        play_deal(&mut game, &players, learner, habits, random, &mut exercises);
    }
    exercises
}

fn play_deal(
    game: &mut Match,
    players: &Players,
    learner: usize,
    habits: &Habits,
    random: &mut Random,
    exercises: &mut Vec<(usize, Exercise)>,
) {
    let deal = game.state.deal;
    let mut redeals = game.state.redeals;
    let (mut history, mut memory) = (History::default(), Memory::default());
    while game.state.deal == deal && game.state.phase != Phase::Over {
        let state = game.state;
        if state.redeals != redeals {
            (redeals, history, memory) = (state.redeals, History::default(), Memory::default());
        }
        let legal = state.legal();
        let mut mv = choose(players, &state, &history, &mut memory);
        if legal.count_ones() > 1 && state.phase != Phase::Redeal {
            let card = matches!(state.phase, Phase::Tricks | Phase::Layout);
            if state.to_move == learner && (!card || random.unit() < habits.exercises) {
                let view = game.view(learner);
                let inputs = inputs(&view, &history, legal);
                let mut exercise = Exercise { inputs, legal, points: [0; 64] };
                let groups = alike(&view, legal);
                for &group in &groups {
                    let one =
                        if group >> mv & 1 == 1 { mv } else { group.trailing_zeros() as Move };
                    let end = finish(players, state, history, &mut memory.clone(), one);
                    let points = match state.phase {
                        Phase::Choose => end[learner] - end.iter().sum::<i32>() / 4,
                        _ => end[learner] - view.points[learner],
                    };
                    each(group).for_each(|mv| exercise.points[usize::from(mv)] = points as i16);
                }
                if groups.len() > 1 {
                    exercises.push((part(&view), exercise));
                }
            }
            if random.unit() < habits.random_moves {
                let skip = random.below(legal.count_ones().into()) as usize;
                mv = each(legal).nth(skip).expect("there are that many");
            }
        }
        history.add(&state, mv);
        game.play(mv).expect("players follow the rules");
    }
}
