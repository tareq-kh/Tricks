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

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::{fs, io};

use trix_engine::cards::each;
use trix_engine::moves::CHOOSE;
use trix_engine::{Contract, Random};

use crate::arena::{Average, Player, compare};
use crate::learner::Learner;
use crate::network::{Network, PARTS, Size, file, read};
use crate::practice::{Exercise, Habits, Practice, Team};

pub struct Settings {
    /// Where the results go.
    pub folder: PathBuf,
    /// How long all of it takes.
    pub hours: f64,
    pub threads: usize,
    /// How large the networks are. A training that goes on after a stop keeps its size.
    pub size: Size,
    /// The file of the networks to go on from. Without one, they start with lessons.
    pub start: Option<PathBuf>,
    /// Whether they only ever play against those they started from. What they win shows how much
    /// there is to win for someone who knows them well.
    pub attack: bool,
    /// The share of the time in which the rule-based player plays, so that the networks can learn
    /// from it.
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

/// Networks that go on from older ones begin with smaller steps, so that they forget less.
const GENTLE: f64 = 3e-4;
/// How often the opponents change.
const BLOCKS: f64 = 64.0;
/// Which of them stay as older opponents.
const KEEP_EVERY: usize = 4;
const HABITS: Habits = Habits { exercises: 0.5, random_moves: 0.03, older: 0.3, rules: 0.2 };
/// The steps grow to their full size over this many. Before that, a network does not know how
/// large its slopes usually are, and could forget what it has learned.
const CAREFUL: f32 = 1000.0;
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
/// Nobody ever practises against these.
const STRANGERS: Exam = Exam { deals: 0, others: Some("stranger"), name: "strangers", matches: 25 };
/// The networks that stay have to pass all of these, and those in between only the first two.
const EXAMS: [Exam; 4] = [
    RULES,
    FIRST,
    STRANGERS,
    Exam { deals: 0, others: Some("search:100"), name: "quick search bots", matches: 8 },
];
const LAST_EXAMS: [Exam; 5] = [
    RULES,
    FIRST,
    STRANGERS,
    Exam { deals: 0, others: Some("search:500"), name: "search bots", matches: 12 },
    Exam { deals: 100, others: Some("search:500"), name: "search bots", matches: 12 },
];
/// What the last exams take, about.
const LAST_HOURS: f64 = 0.5;
/// After this many exams in a row in which the networks lose against their first version, the
/// training stops.
const LOSSES: usize = 2;
/// Networks that go on from earlier ones may be this many points behind them. They take larger
/// steps again, so they can get a little worse at first.
const BEHIND: f64 = 50.0;
/// It also stops when a network is this many points away from what it has learned. Rounding takes
/// less than one.
const FAR: f32 = 3.0;
/// With fewer choices of a contract than these, `later` is the one from before.
const CHOICES: usize = 1 << 13;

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
    /// From the networks that these go on from, or from before a stop.
    later: Option<[f32; 32]>,
    /// Networks from earlier in this training, the newest one last.
    older: Vec<Arc<Network>>,
    clock: Clock,
    random: Random,
}

/// Watches how the networks do against their first version, which should get easier and easier.
struct Watch {
    /// How often they lost in a row.
    losses: usize,
    /// How many points they may be behind before that is a loss.
    behind: f64,
    /// The best network that stays, and its points.
    best: (String, f64),
}

impl Watch {
    /// Takes the result of an exam. Returns what is wrong with the training, if anything.
    fn hear(&mut self, Score { name, stays, points }: Score) -> Option<String> {
        if stays && points.value > self.best.1 {
            self.best = (name, points.value);
        }
        let lost = points.value < -self.behind - points.margin;
        self.losses = if lost { self.losses + 1 } else { 0 };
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
    fn new(mut settings: Settings) -> io::Result<Training> {
        let state = settings.folder.join("state");
        let state = if state.exists() { Some(fs::read(state)?) } else { None };
        if let Some(state) = &state {
            let fits = |size: &Size| state.len() == 8 + PARTS * (4 + 16 * size.weights());
            settings.size = Size::ALL.into_iter().find(fits).ok_or_else(|| {
                io::Error::other(
                    "this folder has results from another version, so choose another one",
                )
            })?;
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let mut random = Random::new([now.map_or(0, |time| time.as_nanos() as u64), 0, 0]);
        let helpers = 1 + settings.threads / 16;
        let new = |(scale, special_suits): (f32, &[u8])| {
            let seed = random.below(u64::MAX);
            Learner::new(settings.size, scale, special_suits, settings.room, helpers, seed)
        };
        let learners = PLANS.map(new).into();
        let clock = Clock { start: Instant::now(), before: 0.0 };
        let older = vec![];
        let mut training = Training { settings, learners, later: None, older, clock, random };
        if let Some(state) = state {
            training.load(&state)?;
        } else if let Some(start) = training.settings.start.clone() {
            training.go_on_from(&start).map_err(|error| {
                io::Error::new(error.kind(), format!("{}: {error}", start.display()))
            })?;
        }
        Ok(training)
    }

    /// Returns whether all went well.
    fn run(&mut self) -> bool {
        let Settings { hours, threads, attack, batch, exams, .. } = self.settings;
        let lessons = if self.settings.start.is_some() { 0.0 } else { self.settings.lessons };
        let rates = match self.settings.start {
            Some(_) => [RATES[0], GENTLE, RATES[2]],
            None => RATES,
        };
        let total = 3600.0 * if exams { (hours - LAST_HOURS).max(0.0) } else { hours };
        let end = self::hours(total);
        self.clock.say(&format!("{threads} processor threads play and learn until {end}."));
        let [_, first, second, _] = self.settings.size.layers();
        self.clock.say(&format!("The networks have layers of {first} and {second} numbers."));
        if let Some(start) = &self.settings.start {
            self.clock.say(&format!("They started with what {} had learned.", start.display()));
        }
        // Networks that have learned something play right away.
        let network = (self.clock.spent() >= lessons * total).then(|| Arc::new(self.network().0));
        let team = Team { learner: network.clone(), opponents: network.into_iter().collect() };
        let mut habits = HABITS;
        if attack {
            self.clock.say("They only play against these, to find their weaknesses.");
            habits.rules = 0.0;
        }
        let practice = Practice::start(threads, self.random.below(u64::MAX), habits, team);
        let mut opponents = vec![];
        let mut exam: Option<JoinHandle<Score>> = None;
        let behind = if self.settings.start.is_some() { BEHIND } else { 0.0 };
        let mut watch = Watch { losses: 0, behind, best: ("older-00.trix".to_owned(), 0.0) };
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
                    opponents = match attack {
                        true => vec![self.older[0].clone()],
                        false => [&self.older[..], std::slice::from_ref(&network)].concat(),
                    };
                }
                practice.change(Team { learner: Some(network), opponents: opponents.clone() });
            }
            let new = practice.take(ENOUGH, Duration::from_secs(1));
            let rate = rate(progress, lessons, rates);
            std::thread::scope(|scope| {
                for (learner, exercises) in self.learners.iter_mut().zip(new) {
                    let steps = (USES * exercises.len()).min(MOST) / batch;
                    let rate = rate * (learner.steps as f32 / CAREFUL).min(1.0);
                    scope.spawn(move || learner.learn(exercises, steps, batch, rate));
                }
            });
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
            let weights = self.learners.iter().flat_map(Learner::weights);
            let file = file(self.settings.size, weights, later);
            (Network::new(&file).expect("the file is right"), file)
        };
        let choices = &self.learners[PARTS - 1].exercises;
        if let Some(later) = self.later.filter(|_| choices.len() < CHOICES) {
            return build(&later);
        }
        let (network, _) = build(&[0.0; 32]);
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

    /// Starts with what the networks in this file have learned.
    fn go_on_from(&mut self, start: &Path) -> io::Result<()> {
        let networks = fs::read(start)?;
        let (size, later, weights) = read(&networks).map_err(io::Error::other)?;
        let [ours, theirs] = [self.settings.size, size].map(Size::weights);
        if ours < theirs {
            return Err(io::Error::other("these networks are larger than the new ones"));
        }
        let weights: Vec<f32> = weights.collect();
        for (learner, weights) in self.learners.iter_mut().zip(weights.chunks_exact(theirs)) {
            learner.go_on_from(size, weights);
        }
        self.later = Some(later);
        Ok(())
    }

    fn load(&mut self, state: &[u8]) -> io::Result<()> {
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
        let newest = fs::read(self.name("network.trix")).unwrap_or_default();
        self.later = read(&newest).ok().map(|(_, later, _)| later);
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

fn rate(progress: f64, lessons: f64, rates: [f64; 3]) -> f32 {
    let between = |from: f64, to: f64, share: f64| from * (to / from).powf(share);
    let rate = match progress < lessons {
        true => between(rates[0], rates[1], progress / lessons),
        false => between(rates[1], rates[2], (progress - lessons) / (1.0 - lessons)),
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

    /// A network that knows one thing: King brings 30 points with the 2 of clubs, and costs 30
    /// without it. Everything else brings 5.
    #[test]
    fn contracts_for_later_have_a_value() {
        let size = Size::ALL[0];
        let [inputs, first, second, moves] = size.layers();
        let mut weights = vec![0.0; PARTS * size.weights()];
        let choice = (PARTS - 1) * size.weights();
        weights[choice] = 1.0;
        weights[choice + (inputs + 1) * first] = 1.0;
        let last = choice + (inputs + 1) * first + (first + 1) * second;
        weights[last + usize::from(CHOOSE) * second] = 60.0;
        for (contract, points) in [-30.0, 5.0, 5.0, 5.0, 5.0].into_iter().enumerate() {
            weights[last + moves * second + usize::from(CHOOSE) + contract] = points;
        }
        let network = Network::new(&file(size, weights.into_iter(), &[0.0; 32])).unwrap();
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
        let heard = |behind: f64, exams: &[(f64, bool)]| {
            let mut watch = Watch { losses: 0, behind, best: ("older-00.trix".to_owned(), 0.0) };
            let stop = exams.iter().enumerate().position(|(i, &(value, stays))| {
                let points = Average { value, margin: 7.0 };
                watch.hear(Score { name: format!("exam {i}"), stays, points }).is_some()
            });
            (stop, watch.best.0)
        };
        let best = |name: &str| name.to_owned();
        assert_eq!(heard(0.0, &[(0.0, true), (30.0, false), (25.0, true)]), (None, best("exam 2")));
        // It is no loss if it could be bad luck.
        assert_eq!(heard(0.0, &[(-6.0, true), (-5.0, true)]), (None, best("older-00.trix")));
        assert_eq!(heard(0.0, &[(-9.0, true), (3.0, true), (-9.0, true)]), (None, best("exam 1")));
        let worse = [(20.0, true), (-20.0, false), (-60.0, true)];
        assert_eq!(heard(0.0, &worse), (Some(2), best("exam 0")));
        // Networks that go on from good ones have more time.
        assert_eq!(heard(50.0, &worse), (None, best("exam 0")));
        assert_eq!(heard(50.0, &[(-60.0, true), (-58.0, true)]), (Some(1), best("older-00.trix")));
    }

    #[test]
    fn the_steps_get_smaller() {
        let rates: Vec<f32> = (0..=100).map(|i| rate(f64::from(i) / 100.0, 0.2, RATES)).collect();
        assert!(rates.windows(2).all(|pair| pair[0] > pair[1]));
        assert!([rates[0], rates[20], rates[100]] == RATES.map(|rate| rate as f32));
        // Networks that go on from older ones have no lessons.
        assert!(rate(0.0, 0.0, [RATES[0], GENTLE, RATES[2]]) == GENTLE as f32);
    }
}
