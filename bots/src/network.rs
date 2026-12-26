//! A player that has learned what its moves are worth.
//!
//! There is one small neural network for each contract and one for choosing the contract. For every
//! legal move it says how many points the player can still expect in this deal.

use trix_engine::cards::each;
use trix_engine::moves::{CHOOSE, Move};
use trix_engine::{Phase, View};

use crate::inputs::{History, Inputs, WORDS, inputs};
use crate::simple;

/// One network for each contract, and the last one for choosing.
pub const PARTS: usize = 6;

/// How many numbers the two layers between the inputs and the outputs have. Larger networks can
/// learn more, but they play more slowly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub(crate) first: usize,
    pub(crate) second: usize,
}

/// The most numbers that the first layer can have.
const WIDEST: usize = 1024;

/// The first layer counts in small steps, with 16 bits for each number. So it stays exact, and
/// takes half the memory. This is how many steps a number can be away from zero, at most. That
/// leaves room for the rounding of all weights.
const MOST: f32 = 31_000.0;

/// The start of every file, with the version of the inputs.
const MAGIC: &[u8; 8] = b"trixnet1";

pub struct Network {
    parts: Vec<Box<dyn AnySize>>,
    /// For every set of contracts: what the owner can still expect from them, compared with the
    /// average player.
    later: [f32; 32],
}

/// The first layer, in steps. Smaller networks use only the start of it.
type First = [i16; WIDEST];

/// One network, whatever its size is.
trait AnySize: Send + Sync {
    /// The first layer when no input is on.
    fn start(&self) -> First;

    /// Adds the inputs that are new, and takes away those that are gone.
    fn change(&self, layer: &mut First, old: &Inputs, new: &Inputs);

    /// The outputs for the legal moves. Negative numbers in a layer count as zero.
    fn last(&self, layer: &First, legal: u64) -> [f32; 64];
}

/// The layers of one network. Each row belongs to one number of the layer before, except in the
/// last layer, where each row belongs to one move.
struct Part<const FIRST: usize, const SECOND: usize> {
    /// In steps. Each number of the first layer has its own size of a step.
    first: Vec<[i16; FIRST]>,
    first_bias: [i16; FIRST],
    /// For one step of each number.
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
    layer: First,
}

/// Calls a function that is compiled for every size. The computer is much faster when it knows how
/// long the rows are.
macro_rules! for_size {
    ($size:expr, $function:ident($($argument:expr),*)) => {
        match ($size.first, $size.second) {
            (128, 32) => $function::<128, 32>($($argument),*),
            (256, 64) => $function::<256, 64>($($argument),*),
            (512, 64) => $function::<512, 64>($($argument),*),
            (1024, 128) => $function::<1024, 128>($($argument),*),
            other => unreachable!("no network has the size {other:?}"),
        }
    };
}
pub(crate) use for_size;

impl Size {
    /// All that there are, from small to large.
    pub const ALL: [Size; 4] = [
        Size { first: 128, second: 32 },
        Size { first: 256, second: 64 },
        Size { first: 512, second: 64 },
        Size { first: 1024, second: 128 },
    ];

    /// The size with this many numbers in the first layer.
    pub fn new(first: usize) -> Option<Size> {
        Size::ALL.into_iter().find(|size| size.first == first)
    }

    /// How many numbers each layer has, from the inputs to one output for each of the 64 moves.
    pub fn layers(self) -> [usize; 4] {
        [WORDS * 64, self.first, self.second, 64]
    }

    /// How many weights each of the networks has.
    pub fn weights(self) -> usize {
        self.layers().windows(2).map(|pair| (pair[0] + 1) * pair[1]).sum()
    }
}

/// Which network answers in this turn.
pub fn part(view: &View) -> usize {
    view.contract.map_or(PARTS - 1, |contract| contract as usize)
}

impl Network {
    /// Reads what [`file`] has written.
    pub fn new(file: &[u8]) -> Result<Network, &'static str> {
        let (size, later, mut weights) = read(file)?;
        let parts = (0..PARTS).map(|_| for_size!(size, part_from(&mut weights))).collect();
        Ok(Network { parts, later })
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
        let layers = &*self.parts[part];
        let outputs = layers.last(memory.follow(layers, part, view.seat, inputs), legal);
        let choosing = view.phase == Phase::Choose;
        each(legal).map(move |mv| {
            let value = outputs[usize::from(mv)];
            (mv, if choosing { value + self.later(legal, mv) } else { value })
        })
    }

    /// What one of the networks answers to these inputs, without `later`.
    pub fn guess(&self, part: usize, inputs: &Inputs, legal: u64) -> Vec<(Move, f32)> {
        let layers = &self.parts[part];
        let mut first = layers.start();
        layers.change(&mut first, &[0; WORDS], inputs);
        let outputs = layers.last(&first, legal);
        each(legal).map(|mv| (mv, outputs[usize::from(mv)])).collect()
    }

    /// What the owner can still expect from the other contracts after choosing this one.
    pub fn later(&self, legal: u64, contract: Move) -> f32 {
        self.later[(legal >> CHOOSE & !(1 << (contract - CHOOSE))) as usize]
    }
}

/// The file for these networks. Its numbers are little-endian: the sizes of the layers as 32-bit
/// integers, `later` as 32-bit floats and the weights as 16-bit floats.
pub fn file(size: Size, weights: impl Iterator<Item = f32>, later: &[f32; 32]) -> Vec<u8> {
    let sizes = size.layers().into_iter().flat_map(|size| (size as u32).to_le_bytes());
    let later = later.iter().flat_map(|later| later.to_le_bytes());
    let weights = weights.flat_map(|weight| to_half(weight).to_le_bytes());
    MAGIC.iter().copied().chain(sizes).chain(later).chain(weights).collect()
}

/// What [`file`] was given.
pub(crate) fn read(
    file: &[u8],
) -> Result<(Size, [f32; 32], impl Iterator<Item = f32>), &'static str> {
    const OTHER: &str = "this is not a network for this version of Trix";
    let (magic, rest) = file.split_at_checked(MAGIC.len()).ok_or(OTHER)?;
    let (head, weights) = rest.split_at_checked(4 * (4 + 32)).ok_or(OTHER)?;
    let mut head = head.chunks_exact(4).map(|four| four.try_into().expect("four bytes"));
    let layers: Vec<u32> = head.by_ref().take(4).map(u32::from_le_bytes).collect();
    let same = |size: &Size| layers.iter().copied().eq(size.layers().map(|size| size as u32));
    let size = Size::ALL.into_iter().find(same).ok_or(OTHER)?;
    if magic != MAGIC || weights.len() != 2 * PARTS * size.weights() {
        return Err(OTHER);
    }
    let mut later = [0.0; 32];
    later.iter_mut().zip(head).for_each(|(later, four)| *later = f32::from_le_bytes(four));
    let weights = weights.chunks_exact(2).map(|two| half(u16::from_le_bytes([two[0], two[1]])));
    Ok((size, later, weights))
}

impl Default for Memory {
    fn default() -> Memory {
        Memory([const { None }; 4])
    }
}

impl Memory {
    /// The first layer for these inputs.
    fn follow(&mut self, layers: &dyn AnySize, part: usize, seat: usize, inputs: Inputs) -> &First {
        let start = || Turn { part, inputs: [0; WORDS], layer: layers.start() };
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

/// Takes the weights of one network.
fn part_from<const FIRST: usize, const SECOND: usize>(
    weights: &mut impl Iterator<Item = f32>,
) -> Box<dyn AnySize> {
    fn row<const N: usize>(weights: &mut impl Iterator<Item = f32>) -> [f32; N] {
        std::array::from_fn(|_| weights.next().expect("the size of the file is right"))
    }
    let first: Vec<[f32; FIRST]> = (0..=64 * WORDS).map(|_| row(weights)).collect();
    // How far each number can get from zero, whatever the inputs are.
    let farthest: [f32; FIRST] = std::array::from_fn(|i| {
        let up: f32 = first.iter().map(|row| row[i].max(0.0)).sum();
        let down: f32 = first.iter().map(|row| row[i].min(0.0)).sum();
        up.max(-down).max(f32::MIN_POSITIVE)
    });
    let in_steps =
        |row: &[f32; FIRST]| std::array::from_fn(|i| (row[i] / farthest[i] * MOST).round() as i16);
    Box::new(Part::<FIRST, SECOND> {
        first: first[..64 * WORDS].iter().map(in_steps).collect(),
        first_bias: in_steps(&first[64 * WORDS]),
        second: farthest
            .iter()
            .map(|far| row(weights).map(|weight: f32| weight * (far / MOST)))
            .collect(),
        second_bias: row(weights),
        last: (0..64).map(|_| row(weights)).collect(),
        last_bias: row(weights),
    })
}

impl<const FIRST: usize, const SECOND: usize> AnySize for Part<FIRST, SECOND> {
    fn start(&self) -> First {
        let mut layer = [0; WIDEST];
        layer[..FIRST].copy_from_slice(&self.first_bias);
        layer
    }

    fn change(&self, layer: &mut First, old: &Inputs, new: &Inputs) {
        let layer: &mut [i16; FIRST] = layer.first_chunk_mut().expect("the layer has room");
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

    fn last(&self, layer: &First, legal: u64) -> [f32; 64] {
        let first: &[i16; FIRST] = layer.first_chunk().expect("the layer has room");
        // Only the rows of the numbers above zero count. They come first in this list.
        let mut rows = [0; FIRST];
        let mut count = 0;
        for (start, numbers) in (0..).step_by(64).zip(first.as_chunks::<64>().0) {
            for bit in each(above_zero(numbers)) {
                rows[count] = start + u16::from(bit);
                count += 1;
            }
        }
        let numbers = first.map(f32::from);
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
        let mut outputs = [0.0; 64];
        for mv in each(legal).map(usize::from) {
            let mut sums = [0.0; 16];
            let row = self.last[mv].chunks_exact(16);
            for (numbers, weights) in second.chunks_exact(16).zip(row) {
                (0..16).for_each(|i| sums[i] = add_product(sums[i], numbers[i], weights[i]));
            }
            outputs[mv] = sums.iter().sum::<f32>() + self.last_bias[mv];
        }
        outputs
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
