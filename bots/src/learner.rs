//! A network that learns from exercises.
//!
//! It runs on the processor. Only about 80 of the 2,112 inputs are on at a time, and this skips all
//! the others. A graphics card would spend its time multiplying zeros.

use trix_engine::Random;
use trix_engine::cards::each;

use crate::inputs::{Swap, WORDS, swaps};
use crate::network::{Network, Size, add_product, for_size};
use crate::practice::Exercise;

/// How many exercises go through the layers together, so that the weights of common inputs have to
/// be fetched only once.
const BLOCK: usize = 64;

/// How much it matters when the network is wrong about all moves of a turn in the same way. That
/// does not change the choice, and it is mostly luck.
const COMMON: f32 = 0.02;

/// How many weights change together, so that they fit into the fastest memory.
const STRIP: usize = 1024;

pub struct Learner {
    size: Size,
    /// A usual difference between two moves, in points. Dividing by it makes all networks learn
    /// alike.
    scale: f32,
    swaps: Vec<Swap>,
    random: Random,
    /// The weights of all layers, in the same order as in the file of a network.
    pub(crate) layers: Vec<f32>,
    /// How the error changes with each weight. Every thread that helps adds up its own ones.
    slopes: Vec<Vec<f32>>,
    /// For the method called Adam: the average slope of each weight, and that of its square.
    pub(crate) mean: Vec<f32>,
    pub(crate) square: Vec<f32>,
    /// The average of the layers over the last tenth of all steps, about. This is what plays.
    pub(crate) average: Vec<f32>,
    /// How many steps there were.
    pub(crate) steps: u32,
    /// The newest exercises. When there is no more room, new ones take the place of old ones.
    pub(crate) exercises: Vec<Exercise>,
    room: usize,
    /// How many exercises came in so far.
    pub(crate) seen: usize,
    /// How wrong the network was lately.
    pub(crate) wrong: f32,
}

/// The layers as parts of one long list. Each row belongs to one number of the layer before,
/// except in the last layer, where each row belongs to one move.
struct Layers<'a, const FIRST: usize, const SECOND: usize> {
    first: &'a [[f32; FIRST]],
    first_bias: &'a [f32],
    second: &'a [[f32; SECOND]],
    second_bias: &'a [f32],
    last: &'a [[f32; SECOND]],
    last_bias: &'a [f32],
}

struct LayersMut<'a, const FIRST: usize, const SECOND: usize> {
    first: &'a mut [[f32; FIRST]],
    first_bias: &'a mut [f32],
    second: &'a mut [[f32; SECOND]],
    second_bias: &'a mut [f32],
    last: &'a mut [[f32; SECOND]],
    last_bias: &'a mut [f32],
}

impl Learner {
    /// These suits are special, so they never change places with others. This many threads share the
    /// work.
    pub fn new(
        size: Size,
        scale: f32,
        special_suits: &[u8],
        room: usize,
        threads: usize,
        seed: u64,
    ) -> Learner {
        let mut random = Random::new([seed, 0, 0]);
        let mut layers = vec![0.0; size.weights()];
        for_size!(size, fill(&mut layers, &mut random));
        let fine = |swap: &Swap| special_suits.iter().all(|&s| swap.suits[usize::from(s)] == s);
        let zeros = vec![0.0; layers.len()];
        Learner {
            size,
            scale,
            swaps: swaps().into_iter().filter(fine).collect(),
            random,
            slopes: vec![zeros.clone(); threads],
            mean: zeros.clone(),
            square: zeros,
            average: layers.clone(),
            layers,
            steps: 0,
            exercises: Vec::new(),
            room,
            seen: 0,
            wrong: f32::NAN,
        }
    }

    /// Goes on from what a network has learned. If the layers here are larger, their other numbers
    /// are still random, but they change nothing until they have learned something too.
    pub fn go_on_from(&mut self, size: Size, weights: &[f32]) {
        let [inputs, first, second, moves] = self.size.layers();
        let mut weights = weights.iter();
        let mut copy = |row: &mut [f32], scale: f32| {
            row.iter_mut().zip(&mut weights).for_each(|(new, weight)| *new = weight / scale);
        };
        let (firsts, rest) = self.layers.split_at_mut((inputs + 1) * first);
        firsts.chunks_exact_mut(first).for_each(|row| copy(&mut row[..size.first], 1.0));
        let (seconds, rest) = rest.split_at_mut((first + 1) * second);
        for (i, row) in seconds.chunks_exact_mut(second).enumerate() {
            let known = &mut row[..size.second];
            if i < size.first || i == first { copy(known, 1.0) } else { known.fill(0.0) }
        }
        let (lasts, last_bias) = rest.split_at_mut(moves * second);
        for row in lasts.chunks_exact_mut(second) {
            let (known, other) = row.split_at_mut(size.second);
            copy(known, self.scale);
            other.fill(0.0);
        }
        copy(last_bias, self.scale);
        self.average.clone_from(&self.layers);
    }

    /// Takes new exercises. Then it makes some steps, and learns in each one from a batch of old
    /// and new exercises.
    pub fn learn(&mut self, new: Vec<Exercise>, steps: usize, batch: usize, rate: f32) {
        for exercise in new {
            match self.exercises.get_mut(self.seen % self.room) {
                Some(old) => *old = exercise,
                None => self.exercises.push(exercise),
            }
            self.seen += 1;
        }
        let mut wrong = 0.0;
        for _ in 0..steps {
            // Swapped suits make a new exercise of an old one.
            let mut any = |count: usize| self.random.below(count as u64) as usize;
            let turns: Vec<_> = (0..batch)
                .map(|_| {
                    (&self.exercises[any(self.exercises.len())], &self.swaps[any(self.swaps.len())])
                })
                .collect();
            let (size, scale, layers) = (self.size, self.scale, &self.layers[..]);
            let mut shares = turns.chunks(batch.div_ceil(self.slopes.len()));
            let work = self.slopes.iter_mut().map(|slopes| {
                let turns = shares.next().unwrap_or_default();
                move || {
                    slopes.fill(0.0);
                    for_size!(size, learn_from(layers, turns, scale, slopes))
                }
            });
            wrong += at_once(work).iter().sum::<f32>();
            self.step(1.0 / batch as f32, rate);
        }
        if steps > 0 {
            self.wrong = wrong / (steps * batch) as f32;
        }
    }

    /// Changes all weights a little, against the slope. This is the method called Adam.
    fn step(&mut self, part: f32, rate: f32) {
        self.steps += 1;
        let steps = self.steps as i32;
        let rate = rate / (1.0 - 0.9f32.powi(steps));
        let known = 1.0 - 0.999f32.powi(steps);
        let new = 1.0 / (steps as f32 / 10.0 + 1.0);
        let strips = self.layers.len().div_ceil(STRIP).div_ceil(self.slopes.len());
        let (share, slopes) = (strips * STRIP, &self.slopes);
        let lists = self.layers.chunks_mut(share).zip(self.mean.chunks_mut(share));
        let lists = lists.zip(self.square.chunks_mut(share)).zip(self.average.chunks_mut(share));
        let work = (0..).step_by(share).zip(lists).map(|(start, lists)| {
            move || {
                let (((layers, mean), square), average) = lists;
                let strips = layers.chunks_mut(STRIP).zip(mean.chunks_mut(STRIP));
                let strips = strips.zip(square.chunks_mut(STRIP)).zip(average.chunks_mut(STRIP));
                for (start, strip) in (start..).step_by(STRIP).zip(strips) {
                    let (((layers, mean), square), average) = strip;
                    let mut sums = [0.0; STRIP];
                    for slopes in slopes {
                        add(&mut sums, &slopes[start..]);
                    }
                    let numbers = layers.iter_mut().zip(mean).zip(square).zip(average).zip(&sums);
                    for ((((weight, mean), square), average), slope) in numbers {
                        let slope = slope * part;
                        *mean += 0.1 * (slope - *mean);
                        *square += 0.001 * (slope * slope - *square);
                        *weight -= rate * *mean / ((*square / known).sqrt() + 1e-8);
                        *average += new * (*weight - *average);
                    }
                }
            }
        });
        at_once(work);
    }

    /// How far this network is from what its learner means, in points and over these exercises.
    /// More than one or two would mean that it does not play what it has learned.
    pub fn distance(&self, part: usize, network: &Network, exercises: &[Exercise]) -> f32 {
        let same = self.swaps.iter().find(|swap| swap.suits == [0, 1, 2, 3]).expect("no change");
        let answered = |exercise: &Exercise| {
            let mut points = [0; 64];
            for (mv, guess) in network.guess(part, &exercise.inputs, exercise.legal) {
                points[usize::from(mv)] = guess.round() as i16;
            }
            Exercise { points, ..exercise.clone() }
        };
        let answers: Vec<_> = exercises.iter().map(answered).collect();
        let turns: Vec<_> = answers.iter().map(|exercise| (exercise, same)).collect();
        let mut slopes = vec![0.0; self.average.len()];
        let wrong =
            for_size!(self.size, learn_from(&self.average, &turns, self.scale, &mut slopes));
        (wrong / turns.len().max(1) as f32).sqrt() * self.scale
    }

    /// The averaged weights, for points instead of scaled ones.
    pub fn weights(&self) -> impl Iterator<Item = f32> + use<'_> {
        let last = self.average.len() - 64 * (self.size.second + 1);
        let scale = move |i| if i < last { 1.0 } else { self.scale };
        self.average.iter().enumerate().map(move |(i, weight)| weight * scale(i))
    }
}

/// Random weights to start from.
fn fill<const FIRST: usize, const SECOND: usize>(layers: &mut [f32], random: &mut Random) {
    let mut fill = |weights: &mut [f32], spread: f32| {
        weights.iter_mut().for_each(|w| *w = spread * (2.0 * random.unit() as f32 - 1.0));
    };
    let parts = LayersMut::<FIRST, SECOND>::new(layers);
    // With a larger start, the first layer stays almost as random as it is.
    fill(parts.first.as_flattened_mut(), 0.025);
    fill(parts.second.as_flattened_mut(), (6.0 / FIRST as f32).sqrt());
    fill(parts.last.as_flattened_mut(), 0.5 / (SECOND as f32).sqrt());
}

/// Does all of this at the same time. The first part of it stays on this thread.
fn at_once<T: Send>(mut work: impl Iterator<Item = impl FnOnce() -> T + Send>) -> Vec<T> {
    std::thread::scope(|scope| {
        let own = work.next();
        let others: Vec<_> = work.map(|one| scope.spawn(one)).collect();
        let own = own.map(|one| one());
        let others = others.into_iter().map(|one| one.join().expect("a helper has crashed"));
        own.into_iter().chain(others).collect()
    })
}

/// Adds up how the error in these exercises changes with every weight. Returns the error, summed
/// over the exercises.
fn learn_from<const FIRST: usize, const SECOND: usize>(
    layers: &[f32],
    turns: &[(&Exercise, &Swap)],
    scale: f32,
    slopes: &mut [f32],
) -> f32 {
    let layers = Layers::<FIRST, SECOND>::new(layers);
    let slopes = LayersMut::<FIRST, SECOND>::new(slopes);
    let mut wrong = 0.0;
    let mut firsts = [[0.0; FIRST]; BLOCK];
    // For each input, the exercises of a block that have it on.
    let mut on = vec![Vec::with_capacity(BLOCK); layers.first.len()];
    for block in turns.chunks(BLOCK) {
        on.iter_mut().for_each(Vec::clear);
        for (i, (exercise, swap)) in block.iter().enumerate() {
            for (word, &bits) in exercise.inputs.iter().enumerate() {
                each(bits).for_each(|bit| on[swap.inputs[64 * word + usize::from(bit)]].push(i));
            }
        }
        for first in &mut firsts {
            first.copy_from_slice(layers.first_bias);
        }
        for (row, on) in layers.first.iter().zip(&on) {
            on.iter().for_each(|&i| add(&mut firsts[i], row));
        }

        for (&(exercise, swap), first) in block.iter().zip(&mut firsts) {
            let mut second = [0.0; SECOND];
            second.copy_from_slice(layers.second_bias);
            for (number, row) in first.iter_mut().zip(layers.second) {
                *number = number.max(0.0); // negative numbers in a layer count as zero
                if *number > 0.0 {
                    add_times(&mut second, *number, row);
                }
            }
            second.iter_mut().for_each(|number| *number = number.max(0.0));

            // How wrong the network is about each move, and about all of them together.
            let mut errors = [0.0; 64];
            let mut common = 0.0;
            let count = exercise.legal.count_ones() as f32;
            for mv in each(exercise.legal).map(usize::from) {
                let to = swap.moves[mv];
                let guess = product(&second, &layers.last[to]) + layers.last_bias[to];
                errors[mv] = guess - f32::from(exercise.points[mv]) / scale;
                common += errors[mv] / count;
            }
            wrong += COMMON * common * common;

            // From here on, everything goes backwards: how the error changes with each number.
            let mut back = [0.0; SECOND];
            for mv in each(exercise.legal).map(usize::from) {
                let to = swap.moves[mv];
                let difference = errors[mv] - common;
                wrong += difference * difference / count;
                let slope = 2.0 / count * (difference + COMMON * common);
                add_times(&mut back, slope, &layers.last[to]);
                add_times(&mut slopes.last[to], slope, &second);
                slopes.last_bias[to] += slope;
            }
            for (slope, number) in back.iter_mut().zip(&second) {
                *slope = if *number > 0.0 { *slope } else { 0.0 };
            }
            slopes.second_bias.iter_mut().zip(&back).for_each(|(sum, slope)| *sum += slope);
            let rows = layers.second.iter().zip(slopes.second.iter_mut());
            for (number, (row, slopes)) in first.iter_mut().zip(rows) {
                if *number > 0.0 {
                    add_times(slopes, *number, &back);
                    *number = product(&back, row);
                }
            }
            slopes.first_bias.iter_mut().zip(&*first).for_each(|(sum, slope)| *sum += slope);
        }
        for (row, on) in slopes.first.iter_mut().zip(&on) {
            on.iter().for_each(|&i| add(row, &firsts[i]));
        }
    }
    wrong
}

fn add<const N: usize>(sums: &mut [f32; N], numbers: &[f32]) {
    sums.iter_mut().zip(numbers).for_each(|(sum, number)| *sum += number);
}

fn add_times<const N: usize>(sums: &mut [f32; N], times: f32, numbers: &[f32; N]) {
    sums.iter_mut().zip(numbers).for_each(|(sum, &number)| *sum = add_product(*sum, times, number));
}

fn product<const N: usize>(one: &[f32; N], other: &[f32; N]) -> f32 {
    let mut sums = [0.0; 16];
    for (one, other) in one.chunks_exact(16).zip(other.chunks_exact(16)) {
        (0..16).for_each(|i| sums[i] = add_product(sums[i], one[i], other[i]));
    }
    sums.iter().sum()
}

impl<const FIRST: usize, const SECOND: usize> Layers<'_, FIRST, SECOND> {
    fn new(weights: &[f32]) -> Layers<'_, FIRST, SECOND> {
        let (first, rest) = weights.split_at(64 * WORDS * FIRST);
        let (first_bias, rest) = rest.split_at(FIRST);
        let (second, rest) = rest.split_at(FIRST * SECOND);
        let (second_bias, rest) = rest.split_at(SECOND);
        let (last, last_bias) = rest.split_at(64 * SECOND);
        Layers {
            first: first.as_chunks().0,
            first_bias,
            second: second.as_chunks().0,
            second_bias,
            last: last.as_chunks().0,
            last_bias,
        }
    }
}

impl<const FIRST: usize, const SECOND: usize> LayersMut<'_, FIRST, SECOND> {
    fn new(weights: &mut [f32]) -> LayersMut<'_, FIRST, SECOND> {
        let (first, rest) = weights.split_at_mut(64 * WORDS * FIRST);
        let (first_bias, rest) = rest.split_at_mut(FIRST);
        let (second, rest) = rest.split_at_mut(FIRST * SECOND);
        let (second_bias, rest) = rest.split_at_mut(SECOND);
        let (last, last_bias) = rest.split_at_mut(64 * SECOND);
        LayersMut {
            first: first.as_chunks_mut().0,
            first_bias,
            second: second.as_chunks_mut().0,
            second_bias,
            last: last.as_chunks_mut().0,
            last_bias,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{PARTS, file};
    use crate::practice::{Habits, Team, play_match};

    /// Exercises of the rule-based player for this network.
    fn exercises(part: usize) -> Vec<Exercise> {
        let habits = Habits { exercises: 1.0, random_moves: 0.1, older: 0.0, rules: 0.0 };
        let mut random = Random::new([1, 2, 3]);
        let all = (0..4).flat_map(|_| play_match(&Team::default(), &habits, &mut random));
        all.filter(|(of, _)| *of == part).map(|(_, exercise)| exercise).collect()
    }

    const SMALL: Size = Size::ALL[0];

    /// The network that this learner has in mind, in every part.
    fn network(learner: &Learner) -> Network {
        let weights: Vec<f32> = (0..PARTS).flat_map(|_| learner.weights()).collect();
        Network::new(&file(learner.size, weights.into_iter(), &[0.0; 32])).unwrap()
    }

    /// Moves single weights a little, to see whether the error changes as the slope says.
    #[test]
    fn the_slope_is_right() {
        let exercises = exercises(1);
        let learner = Learner::new(SMALL, 20.0, &[], 1000, 1, 4);
        let turns: Vec<_> = exercises.iter().zip(learner.swaps.iter().cycle()).take(70).collect();
        let error = |layers: &[f32]| {
            for_size!(SMALL, learn_from(layers, &turns, 20.0, &mut vec![0.0; layers.len()]))
        };
        let mut slopes = vec![0.0; learner.layers.len()];
        for_size!(SMALL, learn_from(&learner.layers, &turns, 20.0, &mut slopes));

        let [inputs, first, second, moves] = SMALL.layers();
        let starts = [0, inputs * first, (inputs + 1) * first, (inputs + 1 + second) * first];
        let size = slopes.len();
        let starts = [&starts[..], &[size - moves * (second + 1), size - moves, size]].concat();
        for ends in starts.windows(2) {
            // The 20 steepest weights of each layer.
            let mut steepest: Vec<usize> = (ends[0]..ends[1]).collect();
            steepest.sort_by(|&a, &b| slopes[b].abs().total_cmp(&slopes[a].abs()));
            for &weight in &steepest[..20] {
                let changed = |by: f32| {
                    let mut layers = learner.layers.clone();
                    layers[weight] += by;
                    error(&layers)
                };
                let slope = (changed(0.001) - changed(-0.001)) / 0.002;
                let expected = slopes[weight];
                let close = (slope - expected).abs() < 0.03 * expected.abs() + 0.05;
                assert!(close, "weight {weight}: {slope} instead of {expected}");
            }
        }
    }

    /// What the learner believes has to be what the network plays by.
    #[test]
    fn it_learns_and_the_network_expects_the_same() {
        for (part, scale) in [(0, 30.0), (3, 25.0), (4, 30.0)] {
            let exercises = exercises(part);
            let mut learner = Learner::new(SMALL, scale, &[], 1000, 1, 7);
            learner.learn(exercises.clone(), 1, 256, 1e-3);
            let before = learner.wrong;
            learner.learn(vec![], 150, 256, 1e-3);
            learner.learn(vec![], 1, 1024, 1e-3);
            assert!(learner.wrong < 0.7 * before, "{before} to {}", learner.wrong);

            let right = network(&learner);
            for exercise in &exercises[..50] {
                let distance = learner.distance(part, &right, std::slice::from_ref(exercise));
                assert!(distance < 0.6, "{distance} points");
            }
            let before = Learner::new(SMALL, scale, &[], 1000, 1, 7);
            let distance = learner.distance(part, &network(&before), &exercises[..50]);
            assert!(distance > 3.0, "only {distance} points from a network that knows nothing");
        }
    }

    #[test]
    fn helpers_change_nothing() {
        let exercises = exercises(1);
        let learned = [1, 3].map(|threads| {
            let mut learner = Learner::new(SMALL, 20.0, &[], 1000, threads, 5);
            learner.learn(exercises.clone(), 20, 200, 1e-3);
            learner
        });
        let distance = learned[0].distance(1, &network(&learned[1]), &exercises[..50]);
        assert!(distance < 0.6, "{distance} points apart");
        assert!((learned[0].wrong - learned[1].wrong).abs() < 1e-3);
    }

    /// Right after the change, a larger network has to play like the smaller one. Then its new
    /// numbers have to learn as well.
    #[test]
    fn a_larger_network_goes_on_from_a_smaller_one() {
        let exercises = exercises(0);
        let mut small = Learner::new(SMALL, 30.0, &[], 1000, 1, 8);
        small.learn(exercises.clone(), 100, 256, 1e-3);
        let weights: Vec<f32> = small.weights().collect();
        for size in Size::ALL {
            let mut large = Learner::new(size, 30.0, &[], 1000, 1, 9);
            large.go_on_from(SMALL, &weights);
            let distance = large.distance(0, &network(&small), &exercises[..50]);
            assert!(distance < 0.6, "{distance} points apart at {size:?}");

            let [_, _, second, moves] = size.layers();
            let last = size.weights() - moves * (second + 1);
            let new = |learner: &Learner| {
                let rows = learner.layers[last..].chunks_exact(second).take(moves);
                rows.flat_map(|row| &row[SMALL.second..]).filter(|&&weight| weight != 0.0).count()
            };
            assert_eq!(new(&large), 0);
            large.learn(exercises.clone(), 1, 256, 1e-3);
            let before = large.wrong;
            large.learn(vec![], 40, 256, 1e-3);
            large.learn(vec![], 1, 1024, 1e-3);
            assert!(large.wrong < before, "{before} to {} at {size:?}", large.wrong);
            // King of Hearts has only cards and one double, so most of the other moves never come up.
            assert!(new(&large) >= 50 * (second - SMALL.second) / 2, "{size:?} did not grow");
        }
    }
}
