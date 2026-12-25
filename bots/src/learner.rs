//! A network that learns from exercises.
//!
//! It runs on the processor. Only about 80 of the 2,112 inputs are on at a time, and this skips all
//! the others. A graphics card would spend its time multiplying zeros.

use trix_engine::Random;
use trix_engine::cards::each;

use crate::inputs::{Swap, swaps};
use crate::network::{FIRST, SECOND, SIZES, add_product, weights_per_part};
use crate::practice::Exercise;

/// How many exercises go through the layers together, so that the weights of common inputs have to
/// be fetched only once.
const BLOCK: usize = 64;

/// How much it matters when the network is wrong about all moves of a turn in the same way. That
/// does not change the choice, and it is mostly luck.
const COMMON: f32 = 0.02;

pub struct Learner {
    /// A usual difference between two moves, in points. Dividing by it makes all networks learn
    /// alike.
    scale: f32,
    swaps: Vec<Swap>,
    /// The weights of all layers, in the same order as in the file of a network.
    pub(crate) layers: Vec<f32>,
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
struct Layers<'a> {
    first: &'a [[f32; FIRST]],
    first_bias: &'a [f32],
    second: &'a [[f32; SECOND]],
    second_bias: &'a [f32],
    last: &'a [[f32; SECOND]],
    last_bias: &'a [f32],
}

struct LayersMut<'a> {
    first: &'a mut [[f32; FIRST]],
    first_bias: &'a mut [f32],
    second: &'a mut [[f32; SECOND]],
    second_bias: &'a mut [f32],
    last: &'a mut [[f32; SECOND]],
    last_bias: &'a mut [f32],
}

impl Learner {
    /// These suits are special, so they never change places with others.
    pub fn new(scale: f32, special_suits: &[u8], room: usize, random: &mut Random) -> Learner {
        let mut layers = vec![0.0; weights_per_part()];
        let mut fill = |weights: &mut [f32], spread: f32| {
            weights.iter_mut().for_each(|w| *w = spread * (2.0 * random.unit() as f32 - 1.0));
        };
        let parts = LayersMut::new(&mut layers);
        fill(parts.first.as_flattened_mut(), 0.25);
        fill(parts.second.as_flattened_mut(), (6.0 / FIRST as f32).sqrt());
        fill(parts.last.as_flattened_mut(), 0.5 / (SECOND as f32).sqrt());
        let fine = |swap: &Swap| special_suits.iter().all(|&s| swap.suits[usize::from(s)] == s);
        Learner {
            scale,
            swaps: swaps().into_iter().filter(fine).collect(),
            mean: vec![0.0; layers.len()],
            square: vec![0.0; layers.len()],
            average: layers.clone(),
            layers,
            steps: 0,
            exercises: Vec::new(),
            room,
            seen: 0,
            wrong: f32::NAN,
        }
    }

    /// Takes new exercises. Then it makes some steps, and learns in each one from a batch of old
    /// and new exercises. `slopes` is only memory, one list for each thread.
    pub fn learn(
        &mut self,
        new: Vec<Exercise>,
        steps: usize,
        batch: usize,
        rate: f32,
        slopes: &mut [Vec<f32>],
        random: &mut Random,
    ) {
        for exercise in new {
            match self.exercises.get_mut(self.seen % self.room) {
                Some(old) => *old = exercise,
                None => self.exercises.push(exercise),
            }
            self.seen += 1;
        }
        let share = batch.div_ceil(slopes.len());
        self.wrong = 0.0;
        for _ in 0..steps {
            let seed = random.below(u64::MAX);
            let learner = &*self;
            let wrong: f32 = std::thread::scope(|scope| {
                let work = |(thread, slopes): (usize, &'_ mut Vec<f32>)| {
                    let mut random = Random::new([seed, thread as u64, 0]);
                    let turns: Vec<_> = (0..share).map(|_| learner.pick(&mut random)).collect();
                    slopes.clear();
                    slopes.resize(learner.layers.len(), 0.0);
                    learn_from(&learner.layers, &turns, learner.scale, slopes)
                };
                let threads: Vec<_> = slopes
                    .iter_mut()
                    .enumerate()
                    .map(|one| scope.spawn(move || work(one)))
                    .collect();
                threads.into_iter().map(|thread| thread.join().unwrap()).sum()
            });
            let part = 1.0 / (share * slopes.len()) as f32;
            self.wrong += wrong * part / steps as f32;
            self.step(slopes, part, rate);
        }
    }

    /// One of the exercises and a way to swap its suits, which makes a new one of it.
    fn pick(&self, random: &mut Random) -> (&Exercise, &Swap) {
        let exercise = random.below(self.exercises.len() as u64) as usize;
        let swap = random.below(self.swaps.len() as u64) as usize;
        (&self.exercises[exercise], &self.swaps[swap])
    }

    /// Changes all weights a little, against the slope. This is the method called Adam.
    fn step(&mut self, slopes: &[Vec<f32>], part: f32, rate: f32) {
        const PIECE: usize = 256;
        self.steps += 1;
        let steps = self.steps as i32;
        let rate = rate / (1.0 - 0.9f32.powi(steps));
        let known = 1.0 - 0.999f32.powi(steps);
        let new = 1.0 / (steps as f32 / 10.0 + 1.0);
        let size = self.layers.len().div_ceil(slopes.len()).next_multiple_of(PIECE);
        std::thread::scope(|scope| {
            let lists = self.layers.chunks_mut(size).zip(self.mean.chunks_mut(size));
            let lists = lists.zip(self.square.chunks_mut(size)).zip(self.average.chunks_mut(size));
            for (i, (((layers, mean), square), average)) in lists.enumerate() {
                scope.spawn(move || {
                    let pieces = layers.chunks_mut(PIECE).zip(mean.chunks_mut(PIECE));
                    let pieces = pieces.zip(square.chunks_mut(PIECE));
                    let pieces = pieces.zip(average.chunks_mut(PIECE)).enumerate();
                    for (j, (((layers, mean), square), average)) in pieces {
                        let mut slope = [0.0; PIECE];
                        for slopes in slopes {
                            let from = &slopes[i * size + j * PIECE..];
                            slope.iter_mut().zip(from).for_each(|(sum, slope)| *sum += slope);
                        }
                        let numbers = layers.iter_mut().zip(mean).zip(square).zip(average);
                        for ((((weight, mean), square), average), slope) in numbers.zip(&slope) {
                            let slope = slope * part;
                            *mean += 0.1 * (slope - *mean);
                            *square += 0.001 * (slope * slope - *square);
                            *weight -= rate * *mean / ((*square / known).sqrt() + 1e-8);
                            *average += new * (*weight - *average);
                        }
                    }
                });
            }
        });
    }

    /// The averaged weights, for points instead of scaled ones.
    pub fn weights(&self) -> impl Iterator<Item = f32> + use<'_> {
        let last = self.average.len() - 64 * (SECOND + 1);
        let scale = move |i| if i < last { 1.0 } else { self.scale };
        self.average.iter().enumerate().map(move |(i, weight)| weight * scale(i))
    }
}

/// Adds up how the error in these exercises changes with every weight. Returns the error, summed
/// over the exercises.
fn learn_from(layers: &[f32], turns: &[(&Exercise, &Swap)], scale: f32, slopes: &mut [f32]) -> f32 {
    let (layers, slopes) = (Layers::new(layers), LayersMut::new(slopes));
    let mut wrong = 0.0;
    let mut firsts = [[0.0; FIRST]; BLOCK];
    // For each input, the exercises of a block that have it on.
    let mut on = vec![Vec::with_capacity(BLOCK); SIZES[0]];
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

fn add(sums: &mut [f32; FIRST], numbers: &[f32; FIRST]) {
    sums.iter_mut().zip(numbers).for_each(|(sum, number)| *sum += number);
}

fn add_times(sums: &mut [f32; SECOND], times: f32, numbers: &[f32; SECOND]) {
    sums.iter_mut().zip(numbers).for_each(|(sum, &number)| *sum = add_product(*sum, times, number));
}

fn product(one: &[f32; SECOND], other: &[f32; SECOND]) -> f32 {
    let mut sums = [0.0; 16];
    for (one, other) in one.chunks_exact(16).zip(other.chunks_exact(16)) {
        (0..16).for_each(|i| sums[i] = add_product(sums[i], one[i], other[i]));
    }
    sums.iter().sum()
}

impl Layers<'_> {
    fn new(weights: &[f32]) -> Layers<'_> {
        let (first, rest) = weights.split_at(SIZES[0] * FIRST);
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

impl LayersMut<'_> {
    fn new(weights: &mut [f32]) -> LayersMut<'_> {
        let (first, rest) = weights.split_at_mut(SIZES[0] * FIRST);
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
    use crate::network::{Network, file};
    use crate::practice::{Habits, Team, play_match};

    /// Exercises of the rule-based player for this network.
    fn exercises(part: usize) -> Vec<Exercise> {
        let habits = Habits { exercises: 1.0, random_moves: 0.1, older: 0.0 };
        let mut random = Random::new([1, 2, 3]);
        let all = (0..4).flat_map(|_| play_match(&Team::default(), &habits, &mut random));
        all.filter(|(of, _)| *of == part).map(|(_, exercise)| exercise).collect()
    }

    /// Moves single weights a little, to see whether the error changes as the slope says.
    #[test]
    fn the_slope_is_right() {
        let mut random = Random::new([4, 5, 6]);
        let exercises = exercises(1);
        let mut learner = Learner::new(20.0, &[], 1000, &mut random);
        learner.exercises = exercises[..70].to_vec();
        let turns: Vec<_> = (0..70).map(|_| learner.pick(&mut random)).collect();
        let error = |layers: &[f32]| learn_from(layers, &turns, 20.0, &mut vec![0.0; layers.len()]);
        let mut slopes = vec![0.0; learner.layers.len()];
        learn_from(&learner.layers, &turns, 20.0, &mut slopes);

        let starts = [0, SIZES[0] * FIRST, (SIZES[0] + 1) * FIRST, (SIZES[0] + 1 + SECOND) * FIRST];
        let size = slopes.len();
        let starts = [&starts[..], &[size - 64 * (SECOND + 1), size - 64, size]].concat();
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
                let slope = (changed(0.004) - changed(-0.004)) / 0.008;
                let expected = slopes[weight];
                let close = (slope - expected).abs() < 0.03 * expected.abs() + 0.05;
                assert!(close, "weight {weight}: {slope} instead of {expected}");
            }
        }
    }

    /// What the learner believes has to be what the network plays by.
    #[test]
    fn it_learns_and_the_network_expects_the_same() {
        let mut random = Random::new([7, 8, 9]);
        for (part, scale) in [(0, 30.0), (3, 25.0), (4, 30.0)] {
            let exercises = exercises(part);
            let mut learner = Learner::new(scale, &[], 1000, &mut random);
            let mut slopes = vec![Vec::new(); 3];
            learner.learn(exercises.clone(), 1, 256, 1e-3, &mut slopes, &mut random);
            let before = learner.wrong;
            learner.learn(vec![], 150, 256, 1e-3, &mut slopes, &mut random);
            learner.learn(vec![], 1, 1024, 1e-3, &mut slopes, &mut random);
            assert!(learner.wrong < 0.7 * before, "{before} to {}", learner.wrong);

            let weights: Vec<f32> = (0..6).flat_map(|_| learner.weights()).collect();
            let network = Network::new(&file(weights.into_iter(), &[0.0; 32])).unwrap();
            let swaps = swaps();
            let same = swaps.iter().find(|swap| swap.suits == [0, 1, 2, 3]).unwrap();
            for exercise in &exercises[..50] {
                // Points that are exactly right leave no error.
                let mut exercise = exercise.clone();
                let mut largest = 0f32;
                for (mv, points) in network.guess(part, &exercise.inputs, exercise.legal) {
                    exercise.points[usize::from(mv)] = points.round() as i16;
                    largest = largest.max(points.abs());
                }
                let mut slopes = vec![0.0; learner.average.len()];
                let wrong = learn_from(&learner.average, &[(&exercise, same)], scale, &mut slopes);
                assert!(wrong.sqrt() * scale < 0.6, "{wrong}, points up to {largest}");
            }
        }
    }
}
