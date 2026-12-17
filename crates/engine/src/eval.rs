//! Ocena zapasowa (gdy silnik nie ma sieci NNUE): materiał, tablice pozycyjne
//! liczone wzorami, para gońców, tempo, płynne przejście środek gry → końcówka.
//!
//! Tablice nie są przepisane z cudzych silników; wzory jak w chess_v2 (własny kod).
//! W etapie 2c zastąpi ją sieć NNUE.

use chess::attacks::Squares;
use chess::{Color, PieceType, Position};

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
#[cfg(test)]
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
const TOTAL_PHASE: i32 = 24;
const BISHOP_PAIR: (i32, i32) = (25, 40);
const TEMPO: i32 = 10;

/// Premia pozycyjna (środek gry, końcówka) dla figury na polu widzianym od jej strony.
const fn positional(kind: usize, sq: usize) -> (i32, i32) {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    // 0 w rogu, 6 w centrum.
    let df = (2 * f - 7).abs();
    let dr = (2 * r - 7).abs();
    let cent = 7 - (df + dr) / 2;
    match kind {
        0 => {
            if r >= 1 && r <= 6 {
                let central = if (f == 3 || f == 4) && r <= 4 { 6 } else { 0 };
                (3 * (r - 1) + central, 7 * (r - 1))
            } else {
                (0, 0)
            }
        }
        1 => (6 * cent - 18, 4 * cent - 12),
        2 => (3 * cent - 9, 3 * cent - 9),
        3 => {
            let seventh = if r == 6 { 12 } else { 0 };
            let center_file = if f == 3 || f == 4 { 3 } else { 0 };
            (seventh + center_file, if r == 6 { 8 } else { 0 })
        }
        4 => (2 * cent - 6, 3 * cent - 9),
        _ => (-6 * cent + if r == 0 { 20 } else { 0 }, 8 * cent - 24),
    }
}

/// Pakuje parę (mg, eg) w jeden `i32` (SWAR: `mg` w dolnych 16 bitach, `eg` w górnych).
#[inline]
const fn pack(mg: i32, eg: i32) -> i32 {
    (eg << 16).wrapping_add(mg)
}

#[inline]
const fn unpack(score: i32) -> (i32, i32) {
    let mg = score as i16 as i32;
    let eg = (score.wrapping_add(0x8000)) >> 16;
    (mg, eg)
}

/// `[bierka][pole]` → spakowane `(mg, eg)`, z punktu widzenia białych (czarne ze znakiem minus).
const fn build() -> [[i32; 64]; 12] {
    let mut t = [[0; 64]; 12];
    let mut color = 0;
    while color < 2 {
        let mut kind = 0;
        while kind < 6 {
            let mut sq = 0;
            while sq < 64 {
                let rel = if color == 0 { sq } else { sq ^ 56 };
                let (mg, eg) = positional(kind, rel);
                let sign = if color == 0 { 1 } else { -1 };
                t[color * 6 + kind][sq] =
                    pack(sign * (MG_VALUE[kind] + mg), sign * (EG_VALUE[kind] + eg));
                sq += 1;
            }
            kind += 1;
        }
        color += 1;
    }
    t
}

static PSQT: [[i32; 64]; 12] = build();
const BISHOP_PAIR_PACKED: i32 = pack(BISHOP_PAIR.0, BISHOP_PAIR.1);

/// Ocena w centypionach z punktu widzenia strony na ruchu.
pub fn evaluate(pos: &Position) -> i32 {
    use PieceType::*;
    let mut score = 0i32;
    for sq in Squares(pos.occupied()) {
        let p = pos.piece_on(sq).expect("zajęte pole");
        score = score.wrapping_add(PSQT[p.idx()][sq.idx()]);
    }
    if pos.pieces_ct(Color::White, Bishop).count_ones() >= 2 {
        score = score.wrapping_add(BISHOP_PAIR_PACKED);
    }
    if pos.pieces_ct(Color::Black, Bishop).count_ones() >= 2 {
        score = score.wrapping_sub(BISHOP_PAIR_PACKED);
    }
    let phase = ((pos.pieces_t(Knight) | pos.pieces_t(Bishop)).count_ones()
        + 2 * pos.pieces_t(Rook).count_ones()
        + 4 * pos.pieces_t(Queen).count_ones()) as i32;
    let phase = phase.min(TOTAL_PHASE);
    let (mg, eg) = unpack(score);
    let white = (mg * phase + eg * (TOTAL_PHASE - phase)) / TOTAL_PHASE;
    let stm = if pos.side_to_move() == Color::White {
        white
    } else {
        -white
    };
    stm + TEMPO
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate_reference(pos: &Position) -> i32 {
        let (mut mg, mut eg, mut phase) = (0, 0, 0);
        for color in Color::ALL {
            for kind in PieceType::ALL {
                for sq in Squares(pos.pieces_ct(color, kind)) {
                    let rel = if color == Color::White {
                        sq.idx()
                    } else {
                        sq.idx() ^ 56
                    };
                    let (pmg, peg) = positional(kind.idx(), rel);
                    let sign = if color == Color::White { 1 } else { -1 };
                    mg += sign * (MG_VALUE[kind.idx()] + pmg);
                    eg += sign * (EG_VALUE[kind.idx()] + peg);
                    phase += PHASE_WEIGHT[kind.idx()];
                }
            }
            if pos.pieces_ct(color, PieceType::Bishop).count_ones() >= 2 {
                let sign = if color == Color::White { 1 } else { -1 };
                mg += sign * BISHOP_PAIR.0;
                eg += sign * BISHOP_PAIR.1;
            }
        }
        let phase = phase.min(TOTAL_PHASE);
        let white = (mg * phase + eg * (TOTAL_PHASE - phase)) / TOTAL_PHASE;
        let stm = if pos.side_to_move() == Color::White {
            white
        } else {
            -white
        };
        stm + TEMPO
    }

    #[test]
    fn startpos_is_roughly_equal() {
        let e = evaluate(&Position::startpos());
        assert_eq!(e, TEMPO, "pozycja symetryczna = tylko tempo");
    }

    #[test]
    fn extra_queen_is_winning() {
        let p = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        assert!(evaluate(&p) > 800);
        let p = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1").unwrap();
        assert!(evaluate(&p) < -800);
    }

    #[test]
    fn packed_eval_matches_reference_across_positions() {
        for fen in crate::BENCH_FENS {
            let p = Position::from_fen(fen).unwrap();
            assert_eq!(evaluate(&p), evaluate_reference(&p), "{fen}");
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut checked = 0;
        for fen in crate::BENCH_FENS.iter().cycle() {
            if checked >= 1000 {
                break;
            }
            let mut pos = Position::from_fen(fen).unwrap();
            for _ in 0..40 {
                assert_eq!(evaluate(&pos), evaluate_reference(&pos), "{}", pos.to_fen());
                checked += 1;
                let moves = chess::generate_legal(&pos);
                if moves.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                pos.do_move(moves.as_slice()[(rng % moves.len() as u64) as usize]);
            }
        }
        assert!(checked >= 1000);
    }
}
