use crate::cards::{Cards, bit};

/// The hands for one deal of the match with this seed.
///
/// `deal` counts the finished deals (0 to 19) and `redeals` how often this one was thrown in, so
/// any deal of a match can be rebuilt on its own. The four hands belong to seats 0 to 3.
pub fn shuffle(seed: u64, deal: u8, redeals: u32) -> [Cards; 4] {
    let mut random = Random::new([seed, u64::from(deal), u64::from(redeals)]);
    let mut deck: [u8; 52] = std::array::from_fn(|card| card as u8);
    for last in (1..52).rev() {
        deck.swap(last, random.below(last as u64 + 1) as usize);
    }
    std::array::from_fn(|seat| deck[13 * seat..][..13].iter().map(|&card| bit(card)).sum())
}

/// Random numbers that are always the same for the same start.
///
/// This is xoshiro256++, started from its inputs with SplitMix64 as its authors recommend.
#[derive(Clone, Debug)]
pub struct Random([u64; 4]);

impl Random {
    pub fn new(inputs: [u64; 3]) -> Self {
        let mut mixer = 0;
        for input in inputs {
            mixer = split_mix(&mut (mixer ^ input));
        }
        Random(std::array::from_fn(|_| split_mix(&mut mixer)))
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// A number from 0 up to 1.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A number below `n`, every one equally likely (Lemire's method).
    pub fn below(&mut self, n: u64) -> u64 {
        loop {
            let wide = u128::from(self.next()) * u128::from(n);
            if wide as u64 >= n.wrapping_neg() % n {
                return (wide >> 64) as u64;
            }
        }
    }
}

/// One step of SplitMix64.
fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
