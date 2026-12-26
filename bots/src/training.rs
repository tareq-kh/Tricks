//! Trains the networks for some hours, such as one night.
//!
//! All processor cores play practice deals, and the networks learn from them on the side. At first
//! the rule-based player does the playing, because it is quick. Then the networks take over, and
//! from there on they learn from their own, better and better play.
//!
//! Three things keep them from going round in circles. The one who learns meets opponents who stay
//! the same for a while. Some of them are older. And the steps of the learning get smaller and
//! smaller.
//!
//! The networks have to pass an exam every few minutes. When they start to lose against their own
//! first version, something is wrong, and the training stops. Now and then a network is kept as
//! `older-NN.trix`, and also has to play against the search bot. The folder also gets the newest
//! network as `network.trix`, and `state`, which is needed to go on after a stop.

use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::{fs, io};

use trix_engine::cards::each;
use trix_engine::moves::CHOOSE;
use trix_engine::{Contract, Random};

use crate::arena::{Average, Player, compare};
use crate::learner::Learner;
use crate::network::{Network, PARTS, file, weights_per_part};
use crate::practice::{Exercise, Habits, Practice, Team};

pub struct Settings {
    /// Where the results go.
    pub folder: PathBuf,
    /// How long all of it takes.
    pub hours: f64,
    pub threads: usize,
    /// The share of the time in which the rule-based player plays.
    pub lessons: f64,
    /// How many exercises each network remembers.
    pub room: usize,
    /// How many exercises each step uses.
    pub batch: usize,
    /// Whether to measure how well the networks play.
    pub exams: bool,
}

/// How far one step of the learning goes: at the start, when the networks take over and at the end.
const RATES: [f64; 3] = [3e-3, 1e-3, 3e-5];
/// How often the opponents change.
const BLOCKS: f64 = 64.0;
/// Which of them stay as older opponents.
const KEEP_EVERY: usize = 4;
const HABITS: Habits = Habits { exercises: 0.5, random_moves: 0.03, older: 0.3 };
/// How many new exercises there have to be before the networks learn again.
const ENOUGH: usize = 1 << 15;
/// How often each exercise is used. When there are more than the networks can keep up with, they
/// are used less often.
const USES: usize = 3;
/// How many exercises a network goes through before it looks at new ones, at most.
const MOST: usize = 1 << 16;

/// A usual difference between two moves in points, and the suits that are special: in each
/// contract, and before it is chosen.
const PLANS: [(f32, &[u8]); PARTS] =
    [(30.0, &[2]), (20.0, &[]), (15.0, &[1]), (25.0, &[]), (30.0, &[]), (30.0, &[1, 2])];

/// A network sits down with three others.
struct Exam {
    /// How many deals the network thinks ahead.
    deals: u32,
    /// Without a name, it is the first version of the network in this training.
    others: Option<&'static str>,
    name: &'static str,
    /// How many matches there are for each thread. Each one is played from all four seats.
    matches: usize,
}

const RULES: Exam =
    Exam { deals: 0, others: Some("simple"), name: "rule-based players", matches: 25 };
const FIRST: Exam =
    Exam { deals: 0, others: None, name: "copies of the first version", matches: 25 };
/// The networks that stay have to pass all of these, and those in between only the first two.
const EXAMS: [Exam; 3] = [
    RULES,
    FIRST,
    Exam { deals: 0, others: Some("search:100"), name: "quick search bots", matches: 8 },
];
const LAST_EXAMS: [Exam; 4] = [
    RULES,
    FIRST,
    Exam { deals: 0, others: Some("search:500"), name: "search bots", matches: 12 },
    Exam { deals: 100, others: Some("search:500"), name: "search bots", matches: 12 },
];
/// What the last exams take, about.
const LAST_HOURS: f64 = 0.5;
/// After this many exams in a row in which the networks lose against their first version, the
/// training stops.
const LOSSES: usize = 2;
/// It also stops when a network is this many points away from what it has learned. Rounding takes
/// less than one.
const FAR: f32 = 3.0;

/// Trains until the time is up. The same call goes on after a stop.
pub fn train(settings: Settings) -> io::Result<()> {
    fs::create_dir_all(&settings.folder)?;
    let mut training = Training::new(settings)?;
    let went_well = training.run();
    if went_well && training.settings.exams {
        training.clock.say("The last exams take about half an hour.");
        let network = Arc::new(training.network().0);
        let first = training.older.first().unwrap_or(&network);
        let threads = training.settings.threads;
        examine("network.trix", &network, first, &LAST_EXAMS, threads, training.clock);
        training.clock.say("Done.");
    }
    Ok(())
}

struct Training {
    settings: Settings,
    learners: Vec<Learner>,
    /// Networks from earlier in this training, the newest one last.
    older: Vec<Arc<Network>>,
    clock: Clock,
    random: Random,
}

/// Watches how the networks do against their first version, which should get easier and easier.
struct Watch {
    /// How often they lost in a row.
    losses: usize,
    /// The best network that stays, and its points.
    best: (String, f64),
}

impl Watch {
    /// Takes the result of an exam. Returns what is wrong with the training, if anything.
    fn hear(&mut self, Score { name, stays, points }: Score) -> Option<String> {
        if stays && points.value > self.best.1 {
            self.best = (name, points.value);
        }
        self.losses = if points.value < -points.margin { self.losses + 1 } else { 0 };
        let wrong = self.losses >= LOSSES;
        wrong.then(|| "the networks now lose against their first version".to_owned())
    }
}

/// How a network did against its first version.
struct Score {
    name: String,
    /// Whether it is one of those that stay.
    stays: bool,
    points: Average,
}

/// Says how long the training has taken, including the time before a stop.
#[derive(Clone, Copy)]
struct Clock {
    start: Instant,
    before: f64,
}

impl Clock {
    /// In seconds.
    fn spent(&self) -> f64 {
        self.before + self.start.elapsed().as_secs_f64()
    }

    /// Writes a line to the log. `graphs.html` finds the numbers in these lines, so whoever changes
    /// one has to look there too.
    fn say(&self, text: &str) {
        println!("{:>5}  {text}", hours(self.spent()));
    }
}

/// Hours and minutes, such as 9:30.
fn hours(seconds: f64) -> String {
    let minutes = (seconds / 60.0).round() as u32;
    format!("{}:{:02}", minutes / 60, minutes % 60)
}

impl Training {
    /// Starts from the beginning, or from what a training in the same folder has saved.
    fn new(settings: Settings) -> io::Result<Training> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let mut random = Random::new([now.map_or(0, |time| time.as_nanos() as u64), 0, 0]);
        let new = |(scale, special_suits): (f32, &[u8])| {
            Learner::new(scale, special_suits, settings.room, random.below(u64::MAX))
        };
        let learners = PLANS.map(new).into();
        let clock = Clock { start: Instant::now(), before: 0.0 };
        let mut training = Training { settings, learners, older: vec![], clock, random };
        if training.settings.folder.join("state").exists() {
            training.load()?;
        }
        Ok(training)
    }

    /// Returns whether all went well.
    fn run(&mut self) -> bool {
        let Settings { hours, threads, lessons, batch, exams, .. } = self.settings;
        let total = 3600.0 * if exams { (hours - LAST_HOURS).max(0.0) } else { hours };
        let end = self::hours(total);
        self.clock.say(&format!("{threads} processor threads play and learn until {end}."));
        let seed = self.random.below(u64::MAX);
        let practice = Practice::start(threads, seed, HABITS, Team::default());
        let mut opponents = vec![];
        let mut exam: Option<JoinHandle<Score>> = None;
        let mut watch = Watch { losses: 0, best: ("older-00.trix".to_owned(), 0.0) };
        let mut problem = None;
        let mut block = None;
        let [mut changed, mut said] = [f64::NEG_INFINITY; 2];
        let mut saved = self.clock.spent();
        loop {
            let spent = self.clock.spent();
            let progress = spent / total;
            if let Some(exam) = exam.take_if(|exam| exam.is_finished()) {
                problem = watch.hear(exam.join().expect("the exam goes through"));
            }
            if spent >= total || problem.is_some() {
                break;
            }
            let new = practice.take(ENOUGH, Duration::from_secs(1));
            let rate = rate(progress, lessons);
            std::thread::scope(|scope| {
                for (learner, exercises) in self.learners.iter_mut().zip(new) {
                    let steps = (USES * exercises.len()).min(MOST) / batch;
                    scope.spawn(move || learner.learn(exercises, steps, batch, rate));
                }
            });
            if progress > lessons && spent - changed > 10.0 {
                changed = spent;
                let (network, file) = self.network();
                let network = Arc::new(network);
                let now = (progress * BLOCKS) as usize;
                if block != Some(now) {
                    block = Some(now);
                    for (part, (name, learner)) in names().zip(&self.learners).enumerate() {
                        let some = &learner.exercises[..learner.exercises.len().min(200)];
                        let distance = learner.distance(part, &network, some);
                        if distance > FAR {
                            problem = Some(format!(
                                "the {name} network plays {distance:.1} points away from what it \
                                 has learned"
                            ));
                        }
                    }
                    let stays = now >= self.older.len() * KEEP_EVERY;
                    let mut name = "network.trix".to_owned();
                    if stays {
                        name = format!("older-{:02}.trix", self.older.len());
                        self.write(&name, &file);
                        self.older.push(network.clone());
                    }
                    if exams && exam.is_none() {
                        let (clock, network) = (self.clock, network.clone());
                        let first = self.older[0].clone();
                        let exams = if stays { &EXAMS[..] } else { &EXAMS[..2] };
                        exam = Some(std::thread::spawn(move || {
                            let points = examine(&name, &network, &first, exams, threads, clock);
                            Score { name, stays, points }
                        }));
                    }
                    opponents = [&self.older[..], std::slice::from_ref(&network)].concat();
                }
                practice.change(Team { learner: Some(network), opponents: opponents.clone() });
            }
            if spent - said > total / 200.0 && self.learners.iter().all(|one| one.seen > 0) {
                said = spent;
                self.report();
            }
            if spent - saved > 300.0 {
                saved = spent;
                self.save();
            }
        }
        if let Some(exam) = exam {
            let score = exam.join().expect("the exam goes through");
            problem = problem.or(watch.hear(score));
        }
        self.save();
        let file = self.name("network.trix");
        let Some(problem) = problem else {
            self.clock.say(&format!("The training is over. The network is in {}", file.display()));
            return true;
        };
        let (best, _) = watch.best;
        if let Ok(network) = fs::read(self.name(&best)) {
            self.write("network.trix", &network);
        }
        self.clock.say(&format!(
            "STOPPED: {problem}, so something is wrong with this training. The best network was \
             {best}. It is now also in {}",
            file.display()
        ));
        false
    }

    fn report(&self) {
        let seen: usize = self.learners.iter().map(|learner| learner.seen).sum();
        let wrong = names().zip(&self.learners);
        let wrong = wrong.map(|(name, one)| format!("{name} {:.3}", one.wrong));
        let wrong = wrong.collect::<Vec<_>>().join(", ");
        let millions = seen as f64 / 1e6;
        self.clock.say(&format!("{millions:.1} million exercises since the start. Error: {wrong}"));
    }

    /// The networks as they play now, and their file.
    fn network(&self) -> (Network, Vec<u8>) {
        let build = |later: &[f32; 32]| {
            let file = file(self.learners.iter().flat_map(Learner::weights), later);
            (Network::new(&file).expect("the file is right"), file)
        };
        let (network, _) = build(&[0.0; 32]);
        let choices = &self.learners[PARTS - 1].exercises;
        build(&later(&network, &choices[..choices.len().min(1 << 15)]))
    }

    /// Writes everything that is needed to go on later, and the newest network.
    fn save(&self) {
        self.write("network.trix", &self.network().1);
        let mut state = self.clock.spent().to_le_bytes().to_vec();
        for learner in &self.learners {
            state.extend(learner.steps.to_le_bytes());
            for list in [&learner.layers, &learner.mean, &learner.square, &learner.average] {
                state.extend(list.iter().flat_map(|number| number.to_le_bytes()));
            }
        }
        self.write("state", &state);
    }

    fn load(&mut self) -> io::Result<()> {
        let state = fs::read(self.settings.folder.join("state"))?;
        if state.len() != 8 + PARTS * (4 + 16 * weights_per_part()) {
            return Err(io::Error::other(
                "this folder has results from another version, so choose another one",
            ));
        }
        let (spent, mut rest) = state.split_at(8);
        self.clock.before = f64::from_le_bytes(spent.try_into().expect("eight bytes"));
        for learner in &mut self.learners {
            let (steps, numbers) = rest.split_at(4);
            learner.steps = u32::from_le_bytes(steps.try_into().expect("four bytes"));
            rest = numbers;
            let lists = [&mut learner.layers, &mut learner.mean, &mut learner.square];
            for list in lists.into_iter().chain([&mut learner.average]) {
                let (numbers, after) = rest.split_at(4 * list.len());
                for (number, four) in list.iter_mut().zip(numbers.as_chunks().0) {
                    *number = f32::from_le_bytes(*four);
                }
                rest = after;
            }
        }
        while let Ok(file) = fs::read(self.name(&format!("older-{:02}.trix", self.older.len()))) {
            self.older.push(Arc::new(Network::new(&file).map_err(io::Error::other)?));
        }
        Ok(())
    }

    fn name(&self, name: &str) -> PathBuf {
        self.settings.folder.join(name)
    }

    /// Writes a file so that it is never half finished. A full disk does not end the training.
    fn write(&self, name: &str, data: &[u8]) {
        let new = self.name(&format!("{name}.new"));
        let written = fs::write(&new, data).and_then(|()| fs::rename(&new, self.name(name)));
        if let Err(error) = written {
            self.clock.say(&format!("Could not write {name}: {error}"));
        }
    }
}

/// What the networks are called in the log.
fn names() -> impl Iterator<Item = &'static str> {
    Contract::ALL.into_iter().map(Contract::name).chain(["choice"])
}

fn rate(progress: f64, lessons: f64) -> f32 {
    let between = |from: f64, to: f64, share: f64| from * (to / from).powf(share);
    let rate = match progress < lessons {
        true => between(RATES[0], RATES[1], progress / lessons),
        false => between(RATES[1], RATES[2], (progress - lessons) / (1.0 - lessons)),
    };
    rate as f32
}

/// Lets a network play against three others of a kind and says how it did. Returns its points
/// against the first version.
fn examine(
    name: &str,
    network: &Arc<Network>,
    first: &Arc<Network>,
    exams: &[Exam],
    threads: usize,
    clock: Clock,
) -> Average {
    let mut against_first = Average { value: 0.0, margin: 0.0 };
    for exam in exams {
        let player = Player::Thinker { guide: Some(network.clone()), deals: exam.deals };
        let others = match exam.others {
            Some(others) => Player::new(others).expect("there is such a player"),
            None => Player::Thinker { guide: Some(first.clone()), deals: 0 },
        };
        let report = compare(&player, &others, (exam.matches * threads) as u64);
        if exam.others.is_none() {
            against_first = report.points;
        }
        let ahead = if exam.deals > 0 { " while thinking ahead" } else { "" };
        clock.say(&format!(
            "EXAM of {name}{ahead} against three {}: wins {:.0}% of the matches (25% is even), \
             {:+.0} points a match, give or take {:.0}",
            exam.name, report.wins.value, report.points.value, report.points.margin
        ));
    }
    against_first
}

/// What the owner can expect from every set of contracts, compared with the average player.
///
/// The owner has to play all five sooner or later, so taking Trix now also means not having it
/// later. The hands do not depend on the contracts that are left. That is why a turn with many
/// contracts to choose from also shows what happens with any of them.
fn later(network: &Network, choices: &[Exercise]) -> [f32; 32] {
    // What the network expects from each contract, and what it brought.
    let turn = |exercise: &Exercise| {
        let mut points = [(0.0, 0.0); 5];
        for (mv, guess) in network.guess(PARTS - 1, &exercise.inputs, exercise.legal) {
            points[usize::from(mv - CHOOSE)] = (guess, f32::from(exercise.points[usize::from(mv)]));
        }
        (exercise.legal >> CHOOSE, points)
    };
    let turns: Vec<_> = choices.iter().map(turn).collect();
    let mut later = [0.0; 32];
    let mut sets: Vec<u64> = (1..32).collect();
    sets.sort_by_key(|set| set.count_ones());
    for left in sets {
        let after = |contract: usize| later[left as usize & !(1 << contract)];
        let (mut sum, mut count) = (0.0, 0.0f32);
        for (_, points) in turns.iter().filter(|(there, _)| there & left == left) {
            let value = |contract: usize| points[contract].0 + after(contract);
            let best = each(left).map(usize::from).max_by(|&a, &b| value(a).total_cmp(&value(b)));
            let best = best.expect("the set is not empty");
            sum += points[best].1 + after(best);
            count += 1.0;
        }
        later[left as usize] = sum / count.max(1.0);
    }
    later
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inputs::WORDS;
    use crate::network::{FIRST, SECOND, SIZES};

    /// A network that knows one thing: King brings 30 points with the 2 of clubs, and costs 30
    /// without it. Everything else brings 5.
    #[test]
    fn contracts_for_later_have_a_value() {
        let mut weights = vec![0.0; PARTS * weights_per_part()];
        let choice = (PARTS - 1) * weights_per_part();
        weights[choice] = 1.0;
        weights[choice + (SIZES[0] + 1) * FIRST] = 1.0;
        let last = choice + (SIZES[0] + 1) * FIRST + (FIRST + 1) * SECOND;
        weights[last + usize::from(CHOOSE) * SECOND] = 60.0;
        for (contract, points) in [-30.0, 5.0, 5.0, 5.0, 5.0].into_iter().enumerate() {
            weights[last + 64 * SECOND + usize::from(CHOOSE) + contract] = points;
        }
        let network = Network::new(&file(weights.into_iter(), &[0.0; 32])).unwrap();
        let choices = [0, 1, 0, 1].map(|clubs| {
            let mut points = [5; 64];
            points[usize::from(CHOOSE)] = 60 * clubs as i16 - 30;
            let mut inputs = [0; WORDS];
            inputs[0] = clubs;
            Exercise { inputs, legal: 0b11111 << CHOOSE, points }
        });

        let later = later(&network, &choices);
        assert_eq!(later[0b00000], 0.0);
        assert_eq!(later[0b00001], 0.0); // King has to be played with any hand
        assert_eq!(later[0b11110], 20.0);
        // King now with a good hand and Queens later, or the other way round.
        assert_eq!(later[0b00011], (30.0 + 5.0) / 2.0 + (5.0 + 0.0) / 2.0);
        // The longer the owner can wait for a good hand, the better.
        assert_eq!(later[0b00111], (30.0 + 10.0) / 2.0 + (5.0 + later[0b00011]) / 2.0);
    }

    #[test]
    fn it_stops_when_the_networks_get_worse() {
        let heard = |exams: &[(f64, bool)]| {
            let mut watch = Watch { losses: 0, best: ("older-00.trix".to_owned(), 0.0) };
            let stop = exams.iter().enumerate().position(|(i, &(value, stays))| {
                let points = Average { value, margin: 7.0 };
                watch.hear(Score { name: format!("exam {i}"), stays, points }).is_some()
            });
            (stop, watch.best.0)
        };
        let best = |name: &str| name.to_owned();
        assert_eq!(heard(&[(0.0, true), (30.0, false), (25.0, true)]), (None, best("exam 2")));
        // It is no loss if it could be bad luck.
        assert_eq!(heard(&[(-6.0, true), (-5.0, true)]), (None, best("older-00.trix")));
        assert_eq!(heard(&[(-9.0, true), (3.0, true), (-9.0, true)]), (None, best("exam 1")));
        assert_eq!(
            heard(&[(20.0, true), (-20.0, false), (-60.0, true)]),
            (Some(2), best("exam 0"))
        );
    }

    #[test]
    fn the_steps_get_smaller() {
        let rates: Vec<f32> = (0..=100).map(|i| rate(f64::from(i) / 100.0, 0.2)).collect();
        assert!(rates.windows(2).all(|pair| pair[0] > pair[1]));
        assert!([rates[0], rates[20], rates[100]] == RATES.map(|rate| rate as f32));
    }
}
