//! Klucze Zobrista liczone w czasie kompilacji (deterministyczny generator).

use crate::types::{Piece, Square};

#[derive(Debug)]
pub struct Keys {
    pub piece: [[u64; 64]; 12],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}

const fn next(state: u64) -> (u64, u64) {
    // splitmix64
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (s, z ^ (z >> 31))
}

const fn generate() -> Keys {
    let mut st = 0x00C0_FFEE_D15E_A5E5u64;
    let mut keys = Keys {
        piece: [[0; 64]; 12],
        side: 0,
        castling: [0; 16],
        ep_file: [0; 8],
    };
    let mut p = 0;
    while p < 12 {
        let mut s = 0;
        while s < 64 {
            let (n, v) = next(st);
            st = n;
            keys.piece[p][s] = v;
            s += 1;
        }
        p += 1;
    }
    let (n, v) = next(st);
    st = n;
    keys.side = v;
    // Klucz praw roszady = XOR kluczy pojedynczych praw, więc zmiana praw to jeden XOR.
    let mut single = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let (n, v) = next(st);
        st = n;
        single[i] = v;
        i += 1;
    }
    let mut cr = 0;
    while cr < 16 {
        let mut k = 0;
        let mut b = 0;
        while b < 4 {
            if cr & (1 << b) != 0 {
                k ^= single[b];
            }
            b += 1;
        }
        keys.castling[cr] = k;
        cr += 1;
    }
    let mut f = 0;
    while f < 8 {
        let (n, v) = next(st);
        st = n;
        keys.ep_file[f] = v;
        f += 1;
    }
    keys
}

pub static KEYS: Keys = generate();

#[inline]
pub fn piece_key(p: Piece, sq: Square) -> u64 {
    KEYS.piece[p.idx()][sq.idx()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_distinct_and_nonzero() {
        let mut all: Vec<u64> = KEYS.piece.iter().flatten().copied().collect();
        all.push(KEYS.side);
        all.extend(&KEYS.ep_file);
        all.extend(&KEYS.castling[1..]);
        assert!(all.iter().all(|&k| k != 0));
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n);
        assert_eq!(KEYS.castling[0], 0);
    }
}
