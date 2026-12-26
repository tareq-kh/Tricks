//! A player that has learned what its moves are worth.
//!
//! There is one small neural network for each contract and one for choosing the contract. For every
//! legal move it says how many points the player can still expect in this deal.

use trix_engine::cards::each;
use trix_engine::moves::{CHOOSE, Move};
use trix_engine::{Phase, View};

use crate::inputs::{History, Inputs, WORDS, inputs};
use crate::simple;

/// How many numbers each layer has, from the inputs to one output for each of the 64 moves.
pub const SIZES: [usize; 4] = [WORDS * 64, FIRST, SECOND, 64];

/// One network for each contract, and the last one for choosing.
pub const PARTS: usize = 6;

pub const FIRST: usize = 512;
pub const SECOND: usize = 64;

/// The first layer counts in steps of 1/1024. So it stays exact, and takes half the memory. Its
/// numbers have room up to 32, and trained networks stay far below that.
const STEPS: f32 = 1024.0;

/// The start of every file, with the version of the inputs.
const MAGIC: &[u8; 8] = b"trixnet1";

pub struct Network {
    parts: Vec<Part>,
    /// For every set of contracts: what the owner can still expect from them, compared with the
    /// average player.
    later: [f32; 32],
    /// Counts the first layer in a slower way, in which its numbers can be as large as they like.
    /// This is only for `check`, which looks for overflows.
    pub wide: bool,
}

/// The layers of one network. Each row belongs to one number of the layer before, except in the
/// last layer, where each row belongs to one move.
struct Part {
    /// In `STEPS`.
    first: Vec<[i16; FIRST]>,
    first_bias: [i16; FIRST],
    second: Vec<[f32; SECOND]>,
    second_bias: [f32; SECOND],
    last: Vec<[f32; SECOND]>,
    last_bias: [f32; 64],
}

/// The first layer at the last turn of each seat. Little changes from one turn to the next, so it
/// is faster to add the changes than to start again. The result is exactly the same.
#[derive(Clone)]
pub struct Memory([Option<Turn>; 4]);

#[derive(Clone)]
struct Turn {
    part: usize,
    inputs: Inputs,
    layer: [i16; FIRST],
}

/// Which network answers in this turn.
pub fn part(view: &View) -> usize {
    view.contract.map_or(PARTS - 1, |contract| contract as usize)
}

impl Network {
    /// Reads what [`file`] has written.
    pub fn new(file: &[u8]) -> Result<Network, &'static str> {
        const OTHER: &str = "this is not a network for this version of Trix";
        let (magic, rest) = file.split_at_checked(MAGIC.len()).ok_or(OTHER)?;
        let (head, weights) = rest.split_at_checked(4 * (4 + 32)).ok_or(OTHER)?;
        let mut head = head.chunks_exact(4).map(|four| four.try_into().expect("four bytes"));
        let sizes = head.by_ref().take(4).map(u32::from_le_bytes);
        let fits = sizes.eq(SIZES.map(|size| size as u32));
        if magic != MAGIC || !fits || weights.len() != 2 * PARTS * weights_per_part() {
            return Err(OTHER);
        }
        let mut later = [0.0; 32];
        later.iter_mut().zip(head).for_each(|(later, four)| *later = f32::from_le_bytes(four));
        let mut weights =
            weights.chunks_exact(2).map(|two| half(u16::from_le_bytes([two[0], two[1]])));
        let parts: Vec<Part> = (0..PARTS).map(|_| Part::read(&mut weights)).collect();
        Ok(Network { parts, later, wide: false })
    }

    /// The best move.
    pub fn choose(&self, view: &View, legal: u64) -> Move {
        self.best(view, &History::new(view), legal, &mut Memory::default())
    }

    /// The best move. The memory has to be from the same player's earlier turns or empty.
    pub fn best(&self, view: &View, history: &History, legal: u64, memory: &mut Memory) -> Move {
        if legal.count_ones() == 1 {
            return legal.trailing_zeros() as Move;
        }
        if view.phase == Phase::Redeal {
            return simple::choose(view, legal);
        }
        let values = self.values(view, history, legal, memory);
        values.max_by(|a, b| a.1.total_cmp(&b.1)).expect("someone has to move").0
    }

    /// The points that this player can expect from now on until the end of the deal, for every
    /// legal move. For a contract, it is how much better than the average player it goes, in this
    /// deal and in the owner's later ones.
    pub fn values(
        &self,
        view: &View,
        history: &History,
        legal: u64,
        memory: &mut Memory,
    ) -> impl Iterator<Item = (Move, f32)> + use<'_> {
        let part = part(view);
        let inputs = inputs(view, history, legal);
        let choosing = view.phase == Phase::Choose;
        let values: Vec<(Move, f32)> = if self.wide {
            self.parts[part].last_wide(&self.first(part, &inputs), legal)
        } else {
            let layer = memory.follow(&self.parts[part], part, view.seat, inputs);
            self.parts[part].last(layer, legal).collect()
        };
        values.into_iter().map(move |(mv, value)| match choosing {
            true => (mv, value + self.later(legal, mv)),
            false => (mv, value),
        })
    }

    /// What one of the networks answers to these inputs, without `later`.
    pub fn guess(&self, part: usize, inputs: &Inputs, legal: u64) -> Vec<(Move, f32)> {
        let layers = &self.parts[part];
        let mut first = layers.first_bias;
        layers.change(&mut first, &[0; WORDS], inputs);
        layers.last(&first, legal).collect()
    }

    /// The numbers of the first layer for these inputs, without any overflow.
    pub fn first(&self, part: usize, inputs: &Inputs) -> [f32; FIRST] {
        let mut first = self.parts[part].first_bias.map(i32::from);
        for (rows, word) in self.parts[part].first.chunks_exact(64).zip(inputs) {
            for bit in each(*word) {
                let row = first.iter_mut().zip(&rows[usize::from(bit)]);
                row.for_each(|(number, weight)| *number += i32::from(*weight));
            }
        }
        first.map(|number| number as f32 / STEPS)
    }

    /// What the owner can still expect from the other contracts after choosing this one.
    pub fn later(&self, legal: u64, contract: Move) -> f32 {
        self.later[(legal >> CHOOSE & !(1 << (contract - CHOOSE))) as usize]
    }
}

/// The file for these networks. Its numbers are little-endian: the sizes of the layers as 32-bit
/// integers, `later` as 32-bit floats and the weights as 16-bit floats.
pub fn file(weights: impl Iterator<Item = f32>, later: &[f32; 32]) -> Vec<u8> {
    let sizes = SIZES.iter().flat_map(|&size| (size as u32).to_le_bytes());
    let later = later.iter().flat_map(|later| later.to_le_bytes());
    let weights = weights.flat_map(|weight| to_half(weight).to_le_bytes());
    MAGIC.iter().copied().chain(sizes).chain(later).chain(weights).collect()
}

/// How many weights each of the networks has.
pub fn weights_per_part() -> usize {
    SIZES.windows(2).map(|pair| (pair[0] + 1) * pair[1]).sum()
}

impl Default for Memory {
    fn default() -> Memory {
        Memory([const { None }; 4])
    }
}

impl Memory {
    /// The first layer for these inputs.
    fn follow(&mut self, layers: &Part, part: usize, seat: usize, inputs: Inputs) -> &[i16; FIRST] {
        let start = || Turn { part, inputs: [0; WORDS], layer: layers.first_bias };
        let turn = self.0[seat].get_or_insert_with(start);
        let changes = turn.inputs.iter().zip(&inputs).map(|(old, new)| (old ^ new).count_ones());
        if turn.part != part
            || changes.sum::<u32>() > inputs.iter().map(|word| word.count_ones()).sum()
        {
            *turn = start();
        }
        layers.change(&mut turn.layer, &turn.inputs, &inputs);
        turn.inputs = inputs;
        &turn.layer
    }
}

impl Part {
    fn read(weights: &mut impl Iterator<Item = f32>) -> Part {
        fn row<const N: usize>(weights: &mut impl Iterator<Item = f32>) -> [f32; N] {
            std::array::from_fn(|_| weights.next().expect("the size of the file is right"))
        }
        let steps = |weight: f32| (weight * STEPS).round() as i16;
        Part {
            first: (0..SIZES[0]).map(|_| row(weights).map(steps)).collect(),
            first_bias: row(weights).map(steps),
            second: (0..FIRST).map(|_| row(weights)).collect(),
            second_bias: row(weights),
            last: (0..64).map(|_| row(weights)).collect(),
            last_bias: row(weights),
        }
    }

    /// Adds the inputs that are new, and takes away those that are gone.
    fn change(&self, layer: &mut [i16; FIRST], old: &Inputs, new: &Inputs) {
        for (rows, (old, new)) in self.first.chunks_exact(64).zip(old.iter().zip(new)) {
            for bit in each(old ^ new) {
                let row = layer.iter_mut().zip(&rows[usize::from(bit)]);
                match new >> bit & 1 {
                    1 => row.for_each(|(number, weight)| *number = number.wrapping_add(*weight)),
                    _ => row.for_each(|(number, weight)| *number = number.wrapping_sub(*weight)),
                }
            }
        }
    }

    /// The same as `last`, for numbers of any size.
    fn last_wide(&self, first: &[f32; FIRST], legal: u64) -> Vec<(Move, f32)> {
        let mut second = self.second_bias;
        for (number, row) in first.iter().zip(&self.second).filter(|(number, _)| **number > 0.0) {
            second.iter_mut().zip(row).for_each(|(sum, weight)| *sum += number * weight);
        }
        let last = |mv: Move| {
            let products = second.iter().zip(&self.last[usize::from(mv)]);
            products.map(|(number, weight)| number.max(0.0) * weight).sum::<f32>()
        };
        each(legal).map(|mv| (mv, last(mv) + self.last_bias[usize::from(mv)])).collect()
    }

    /// The outputs for the legal moves. Negative numbers in a layer count as zero.
    fn last(
        &self,
        first: &[i16; FIRST],
        legal: u64,
    ) -> impl Iterator<Item = (Move, f32)> + use<'_> {
        // Only the rows of the numbers above zero count. They come first in this list.
        let mut rows = [0; FIRST];
        let mut count = 0;
        for (start, numbers) in (0..).step_by(64).zip(first.as_chunks::<64>().0) {
            for bit in each(above_zero(numbers)) {
                rows[count] = start + u16::from(bit);
                count += 1;
            }
        }
        let numbers = first.map(|number| f32::from(number) / STEPS);
        let mut second = self.second_bias;
        // Four rows at a time are faster.
        let (fours, rest) = rows[..count].as_chunks::<4>();
        for four in fours {
            let [a, b, c, d] = four.map(|row| &self.second[usize::from(row)]);
            let [p, q, r, s] = four.map(|row| numbers[usize::from(row)]);
            for i in 0..SECOND {
                let half = add_product(add_product(second[i], p, a[i]), q, b[i]);
                second[i] = add_product(add_product(half, r, c[i]), s, d[i]);
            }
        }
        for row in rest.iter().map(|&row| usize::from(row)) {
            for (sum, &weight) in second.iter_mut().zip(&self.second[row]) {
                *sum = add_product(*sum, numbers[row], weight);
            }
        }
        second.iter_mut().for_each(|number| *number = number.max(0.0));
        each(legal).map(move |mv| {
            let mut sums = [0.0; 16];
            let row = self.last[usize::from(mv)].chunks_exact(16);
            for (numbers, weights) in second.chunks_exact(16).zip(row) {
                (0..16).for_each(|i| sums[i] = add_product(sums[i], numbers[i], weights[i]));
            }
            (mv, sums.iter().sum::<f32>() + self.last_bias[usize::from(mv)])
        })
    }
}

/// The places of the numbers above zero, one bit each.
fn above_zero(numbers: &[i16; 64]) -> u64 {
    let bytes = numbers.map(|number| u8::from(number > 0));
    bytes.as_chunks::<8>().0.iter().rev().fold(0, |bits, eight| {
        // This brings the lowest bits of eight bytes together in the highest byte.
        let eight = u64::from_le_bytes(*eight).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        bits << 8 | eight
    })
}

/// `sum + a * b`, in one step where the processor can.
#[inline(always)]
pub(crate) fn add_product(sum: f32, a: f32, b: f32) -> f32 {
    if cfg!(target_feature = "fma") { a.mul_add(b, sum) } else { sum + a * b }
}

/// The value of a 16-bit float. It has one bit for the sign, five for the exponent and ten more.
fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let (exponent, rest) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023));
    match exponent {
        0 => sign * rest * 2f32.powi(-24),
        _ => sign * (1024.0 + rest) * 2f32.powi(exponent - 25),
    }
}

/// The nearest 16-bit float.
fn to_half(value: f32) -> u16 {
    let size = value.abs().min(65504.0);
    let bits = match size.to_bits() >> 23 {
        exponent @ 113.. => {
            let rest = size * 2f32.powi(137 - exponent as i32);
            1024 * (exponent as u16 - 113) + rest.round() as u16
        }
        _ => (size * 2f32.powi(24)).round() as u16,
    };
    bits | u16::from(value.is_sign_negative()) << 15
}

#[cfg(test)]
mod tests {
    use super::{above_zero, half, to_half};

    #[test]
    fn it_finds_the_numbers_above_zero() {
        for places in [0, 1, 1 << 63, 0x8000_0001_0080_4002, u64::MAX] {
            let numbers =
                std::array::from_fn(|i| if places >> i & 1 == 1 { 5 } else { -(i as i16) });
            assert_eq!(above_zero(&numbers), places);
        }
    }

    #[test]
    fn it_reads_16_bit_floats() {
        let known = [
            (0x0000, 0.0),
            (0x0001, 2f32.powi(-24)),
            (0x0400, 2f32.powi(-14)),
            (0x3555, 0.333_251_95),
            (0x3C00, 1.0),
            (0xC000, -2.0),
            (0x7BFF, 65504.0),
        ];
        known.into_iter().for_each(|(bits, value)| assert_eq!(half(bits), value));
    }

    #[test]
    fn it_writes_16_bit_floats() {
        for bits in (0..0x7C00).flat_map(|bits| [bits, bits | 0x8000]) {
            assert_eq!(to_half(half(bits)), bits);
            // A little more or less changes nothing.
            assert_eq!(to_half(half(bits) * 1.0002), bits);
            assert_eq!(to_half(half(bits) * 0.9998), bits);
        }
        assert_eq!(to_half(1e9), 0x7BFF);
    }
}
