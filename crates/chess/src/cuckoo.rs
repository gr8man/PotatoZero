//! Tablica cuckoo odwracalnych ruchów figur (do `has_game_cycle`), liczona w czasie
//! kompilacji. Wzór: „Hashing Cuckoo” Kena Jonesa, użyte w Stockfishu.

use crate::types::{Move, Square};
use crate::zobrist::KEYS;

const SIZE: usize = 8192;

#[inline]
const fn h1(k: u64) -> usize {
    (k & 0x1FFF) as usize
}

#[inline]
const fn h2(k: u64) -> usize {
    ((k >> 16) & 0x1FFF) as usize
}

/// Czy figura typu `pt` (1 = skoczek ... 5 = król) przechodzi z `a` na `b` na pustej planszy.
const fn reaches(pt: usize, a: usize, b: usize) -> bool {
    let (fa, ra) = ((a % 8) as i32, (a / 8) as i32);
    let (fb, rb) = ((b % 8) as i32, (b / 8) as i32);
    let (df, dr) = ((fb - fa).abs(), (rb - ra).abs());
    let diag = df == dr && df != 0;
    let straight = (df == 0) != (dr == 0);
    match pt {
        1 => (df == 1 && dr == 2) || (df == 2 && dr == 1),
        2 => diag,
        3 => straight,
        4 => diag || straight,
        5 => df <= 1 && dr <= 1 && (df + dr) > 0,
        _ => false,
    }
}

struct Table {
    keys: [u64; SIZE],
    moves: [Move; SIZE],
    count: usize,
}

const fn build() -> Table {
    let mut t = Table {
        keys: [0; SIZE],
        moves: [Move::NONE; SIZE],
        count: 0,
    };
    let mut color = 0;
    while color < 2 {
        let mut pt = 1;
        while pt <= 5 {
            let piece = color * 6 + pt;
            let mut a = 0;
            while a < 64 {
                let mut b = a + 1;
                while b < 64 {
                    if reaches(pt, a, b) {
                        let mut m = Move::new(Square(a as u8), Square(b as u8));
                        let mut key = KEYS.piece[piece][a] ^ KEYS.piece[piece][b] ^ KEYS.side;
                        let mut i = h1(key);
                        loop {
                            let (ok, om) = (t.keys[i], t.moves[i]);
                            t.keys[i] = key;
                            t.moves[i] = m;
                            if om.0 == Move::NONE.0 {
                                break;
                            }
                            key = ok;
                            m = om;
                            i = if i == h1(key) { h2(key) } else { h1(key) };
                        }
                        t.count += 1;
                    }
                    b += 1;
                }
                a += 1;
            }
            pt += 1;
        }
        color += 1;
    }
    t
}

static TABLE: Table = build();

/// Ruch odwracalny o kluczu `k` (XOR kluczy dwóch pól jednej figury i strony na ruchu).
#[inline]
pub fn lookup(k: u64) -> Option<Move> {
    let i = h1(k);
    if TABLE.keys[i] == k {
        return Some(TABLE.moves[i]);
    }
    let i = h2(k);
    (TABLE.keys[i] == k).then(|| TABLE.moves[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_has_all_reversible_moves() {
        assert_eq!(TABLE.count, 3668);
        let filled = TABLE.moves.iter().filter(|m| **m != Move::NONE).count();
        assert_eq!(filled, 3668);
    }

    #[test]
    fn lookup_finds_knight_move() {
        let (g1, f3) = (Square(6), Square(21));
        let k = KEYS.piece[1][6] ^ KEYS.piece[1][21] ^ KEYS.side;
        assert_eq!(lookup(k), Some(Move::new(g1, f3)));
        assert_eq!(lookup(k ^ 1), None);
    }
}
