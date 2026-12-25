//! Tablice ataków: skoczek, król, pion (stałe liczone w czasie kompilacji), gońce i wieże
//! przez „fancy magic” (tablice z `build.rs`), linie i odcinki między polami.

use crate::types::{Bitboard, Color, PieceType, Square};

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_H: Bitboard = FILE_A << 7;
pub const RANK_1: Bitboard = 0xFF;
pub const RANK_2: Bitboard = RANK_1 << 8;
pub const RANK_3: Bitboard = RANK_1 << 16;
pub const RANK_6: Bitboard = RANK_1 << 40;
pub const RANK_7: Bitboard = RANK_1 << 48;
pub const RANK_8: Bitboard = RANK_1 << 56;

#[inline]
pub const fn file_bb(file: u8) -> Bitboard {
    FILE_A << file
}

#[inline]
pub const fn rank_bb(rank: u8) -> Bitboard {
    RANK_1 << (8 * rank)
}

/// Najmłodszy ustawiony bit jako pole (bitboard musi być niepusty).
#[inline]
pub fn lsb(bb: Bitboard) -> Square {
    debug_assert!(bb != 0);
    Square(bb.trailing_zeros() as u8)
}

/// Iterator po polach bitboardu.
#[derive(Debug, Clone, Copy)]
pub struct Squares(pub Bitboard);

impl Iterator for Squares {
    type Item = Square;
    #[inline]
    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            let s = Square(self.0.trailing_zeros() as u8);
            self.0 &= self.0 - 1;
            Some(s)
        }
    }
}

#[inline]
pub const fn more_than_one(bb: Bitboard) -> bool {
    bb & bb.wrapping_sub(1) != 0
}

const fn leaper(sq: usize, deltas: &[(i32, i32)]) -> Bitboard {
    let (f0, r0) = ((sq % 8) as i32, (sq / 8) as i32);
    let mut bb = 0;
    let mut i = 0;
    while i < deltas.len() {
        let (f, r) = (f0 + deltas[i].0, r0 + deltas[i].1);
        if f >= 0 && f < 8 && r >= 0 && r < 8 {
            bb |= 1u64 << (r * 8 + f);
        }
        i += 1;
    }
    bb
}

const fn leaper_table(deltas: &[(i32, i32)]) -> [Bitboard; 64] {
    let mut t = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = leaper(sq, deltas);
        sq += 1;
    }
    t
}

const KNIGHT_DELTAS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_DELTAS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

static KNIGHT: [Bitboard; 64] = leaper_table(&KNIGHT_DELTAS);
static KING: [Bitboard; 64] = leaper_table(&KING_DELTAS);
static PAWN: [[Bitboard; 64]; 2] = [
    leaper_table(&[(-1, 1), (1, 1)]),
    leaper_table(&[(-1, -1), (1, -1)]),
];

#[inline]
pub fn knight_attacks(sq: Square) -> Bitboard {
    KNIGHT[sq.idx() & 63]
}

#[inline]
pub fn king_attacks(sq: Square) -> Bitboard {
    KING[sq.idx() & 63]
}

/// Pola atakowane przez piona koloru `c` stojącego na `sq`.
#[inline]
pub fn pawn_attacks(c: Color, sq: Square) -> Bitboard {
    PAWN[c.idx() & 1][sq.idx() & 63]
}

/// Ataki wszystkich pionów z bitboardu.
#[inline]
pub const fn pawn_attacks_bb(c: Color, pawns: Bitboard) -> Bitboard {
    match c {
        Color::White => ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9),
        Color::Black => ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7),
    }
}

/// Wpis tablicy magic / PEXT.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Magic {
    pub mask: u64,
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "bmi2"), allow(dead_code))]
    pub magic: u64,
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "bmi2"), allow(dead_code))]
    pub shift: u32,
    pub offset: usize,
}

include!(concat!(env!("OUT_DIR"), "/magics.rs"));

#[inline]
#[allow(unsafe_code)]
fn magic_index(m: &Magic, occ: Bitboard) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: kompilacja z `target_feature = "bmi2"` gwarantuje obecność instrukcji PEXT.
        return m.offset + unsafe { core::arch::x86_64::_pext_u64(occ, m.mask) as usize };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize
    }
}

#[inline]
#[allow(unsafe_code)]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let idx = magic_index(&BISHOP_MAGICS[sq.idx() & 63], occ);
    debug_assert!(idx < BISHOP_TABLE.len());
    // SAFETY: `build.rs` gwarantuje `offset + max_idx < BISHOP_TABLE.len()` dla każdego pola 0..64.
    unsafe { *BISHOP_TABLE.get_unchecked(idx) }
}

#[inline]
#[allow(unsafe_code)]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let idx = magic_index(&ROOK_MAGICS[sq.idx() & 63], occ);
    debug_assert!(idx < ROOK_TABLE.len());
    // SAFETY: `build.rs` gwarantuje `offset + max_idx < ROOK_TABLE.len()` dla każdego pola 0..64.
    unsafe { *ROOK_TABLE.get_unchecked(idx) }
}

/// Ataki figury dalekosiężnej na pustej planszy (kierunki `dirs`).
const fn empty_board_table(dirs: [(i32, i32); 4]) -> [Bitboard; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let (f0, r0) = ((sq % 8) as i32, (sq / 8) as i32);
        let mut d = 0;
        while d < 4 {
            let (df, dr) = dirs[d];
            let (mut f, mut r) = (f0 + df, r0 + dr);
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                t[sq] |= 1u64 << (r * 8 + f);
                f += df;
                r += dr;
            }
            d += 1;
        }
        sq += 1;
    }
    t
}

static ROOK_EMPTY: [Bitboard; 64] = empty_board_table([(1, 0), (-1, 0), (0, 1), (0, -1)]);
static BISHOP_EMPTY: [Bitboard; 64] = empty_board_table([(1, 1), (1, -1), (-1, 1), (-1, -1)]);

/// `rook_attacks(sq, 0)` bez magicznego indeksu.
#[inline]
pub fn rook_pseudo_attacks(sq: Square) -> Bitboard {
    ROOK_EMPTY[sq.idx()]
}

/// `bishop_attacks(sq, 0)` bez magicznego indeksu.
#[inline]
pub fn bishop_pseudo_attacks(sq: Square) -> Bitboard {
    BISHOP_EMPTY[sq.idx()]
}

#[inline]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

/// Ataki figury (nie piona) z pola `sq` przy zajętości `occ`.
#[inline]
pub fn attacks(pt: PieceType, sq: Square, occ: Bitboard) -> Bitboard {
    match pt {
        PieceType::Knight => knight_attacks(sq),
        PieceType::Bishop => bishop_attacks(sq, occ),
        PieceType::Rook => rook_attacks(sq, occ),
        PieceType::Queen => queen_attacks(sq, occ),
        PieceType::King => king_attacks(sq),
        PieceType::Pawn => panic!("ataki piona zależą od koloru: użyj pawn_attacks"),
    }
}

const fn ray_tables() -> ([[Bitboard; 64]; 64], [[Bitboard; 64]; 64]) {
    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];
    let dirs: [(i32, i32); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let mut a = 0;
    while a < 64 {
        let (fa, ra) = ((a % 8) as i32, (a / 8) as i32);
        let mut d = 0;
        while d < 8 {
            let (df, dr) = dirs[d];
            // Pełna linia przez `a` w obu kierunkach.
            let mut full = 1u64 << a;
            let mut k = 1;
            while k < 8 {
                let (f, r) = (fa + df * k, ra + dr * k);
                if f >= 0 && f < 8 && r >= 0 && r < 8 {
                    full |= 1u64 << (r * 8 + f);
                }
                let (f, r) = (fa - df * k, ra - dr * k);
                if f >= 0 && f < 8 && r >= 0 && r < 8 {
                    full |= 1u64 << (r * 8 + f);
                }
                k += 1;
            }
            // Odcinki od `a` w kierunku `d`.
            let mut acc = 0u64;
            let mut k = 1;
            while k < 8 {
                let (f, r) = (fa + df * k, ra + dr * k);
                if !(f >= 0 && f < 8 && r >= 0 && r < 8) {
                    break;
                }
                let b = (r * 8 + f) as usize;
                between[a][b] = acc;
                line[a][b] = full;
                acc |= 1u64 << b;
                k += 1;
            }
            d += 1;
        }
        a += 1;
    }
    (between, line)
}

static RAYS: ([[Bitboard; 64]; 64], [[Bitboard; 64]; 64]) = ray_tables();

/// Pola ściśle między `a` i `b` (0, gdy nie leżą na jednej linii, kolumnie lub przekątnej).
#[inline]
pub fn between(a: Square, b: Square) -> Bitboard {
    RAYS.0[a.idx() & 63][b.idx() & 63]
}

/// Cała linia przechodząca przez `a` i `b` (0, gdy nie są współliniowe).
#[inline]
pub fn line(a: Square, b: Square) -> Bitboard {
    RAYS.1[a.idx() & 63][b.idx() & 63]
}

#[inline]
pub fn aligned(a: Square, b: Square, c: Square) -> bool {
    line(a, b) & c.bb() != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slow_slide(sq: Square, occ: Bitboard, dirs: &[(i32, i32)]) -> Bitboard {
        let mut bb = 0;
        for &(df, dr) in dirs {
            let (mut f, mut r) = (sq.file() as i32 + df, sq.rank() as i32 + dr);
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let s = 1u64 << (r * 8 + f);
                bb |= s;
                if occ & s != 0 {
                    break;
                }
                f += df;
                r += dr;
            }
        }
        bb
    }

    #[test]
    fn pseudo_attacks_match_magic_on_empty_board() {
        for i in 0..64 {
            let sq = Square(i);
            assert_eq!(rook_pseudo_attacks(sq), rook_attacks(sq, 0), "{i}");
            assert_eq!(bishop_pseudo_attacks(sq), bishop_attacks(sq, 0), "{i}");
        }
    }

    #[test]
    fn magics_match_slow_sliders_on_random_occupancies() {
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let occ = x & (x >> 3);
            let sq = Square((x >> 58) as u8);
            assert_eq!(
                rook_attacks(sq, occ),
                slow_slide(sq, occ, &[(1, 0), (-1, 0), (0, 1), (0, -1)])
            );
            assert_eq!(
                bishop_attacks(sq, occ),
                slow_slide(sq, occ, &[(1, 1), (1, -1), (-1, 1), (-1, -1)])
            );
        }
    }

    #[test]
    fn leapers_have_expected_counts() {
        assert_eq!(knight_attacks(Square(0)).count_ones(), 2);
        assert_eq!(knight_attacks(Square(27)).count_ones(), 8);
        assert_eq!(king_attacks(Square(0)).count_ones(), 3);
        assert_eq!(pawn_attacks(Color::White, Square(8)), Square(17).bb());
        assert_eq!(pawn_attacks(Color::Black, Square(55)), Square(46).bb());
        let pawns = Square(8).bb() | Square(15).bb();
        assert_eq!(
            pawn_attacks_bb(Color::White, pawns),
            Square(17).bb() | Square(22).bb()
        );
    }

    #[test]
    fn between_and_line() {
        let (a1, h8, c3, b2) = (Square(0), Square(63), Square(18), Square(9));
        assert_eq!(between(a1, c3), b2.bb());
        assert_eq!(between(a1, Square(1)), 0);
        assert_eq!(between(a1, Square(17)), 0, "b3 nie leży na linii z a1");
        assert_eq!(line(a1, h8).count_ones(), 8);
        assert!(aligned(a1, h8, c3));
        assert!(!aligned(a1, Square(17), c3));
        assert_eq!(
            between(Square(4), Square(7)),
            Square(5).bb() | Square(6).bb()
        );
    }
}
