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

/// Wagi materiału do skalowania oceny — w jednostkach Stockfisha (`src/types.h`:
/// `KnightValue = 781`, `BishopValue = 825`, `RookValue = 1276`, `QueenValue = 2538`),
/// z wagą piona `521` z `material` w `Eval::scale_evaluation` (`src/evaluate.cpp`),
/// gdzie `material = 521 * pawns + non_pawn_material`.
const SCALE_PAWN: i64 = 521;
const SCALE_KNIGHT: i64 = 781;
const SCALE_BISHOP: i64 = 825;
const SCALE_ROOK: i64 = 1276;
const SCALE_QUEEN: i64 = 2538;

/// Materiał pozycji startowej w jednostkach skalowania:
/// `521 * 16 + 2 * (2 * 781 + 2 * 825 + 2 * 1276 + 2538) = 24940`.
const FULL_MATERIAL: i64 =
    2 * (8 * SCALE_PAWN + 2 * SCALE_KNIGHT + 2 * SCALE_BISHOP + 2 * SCALE_ROOK + SCALE_QUEEN);

/// Liczba półruchów, po której pozycja jest remisowa z reguły 50 ruchów.
const RULE50_DRAW_PLIES: i64 = 100;

/// Skaluje statyczną ocenę NNUE (centypiony, perspektywa strony na ruchu) przez
/// materiał i licznik 50 ruchów, w duchu Stockfisha.
///
/// Wzór (`M` = materiał w jednostkach Stockfisha, `r` = licznik 50 ruchów):
///
/// ```text
/// M_eff = min(M, FULL_MATERIAL)
/// r_eff = clamp(r, 0, 100)
/// wynik = value * M_eff * (100 - r_eff) / (FULL_MATERIAL * 100)
/// ```
///
/// Licznik całkowity (i64), dzielenie w stronę zera. Dla `|value| <= 2^31`,
/// `M_eff <= 24940` i `100 - r_eff <= 100` iloczyn jest ograniczony przez
/// `2^31 * 2_494_000 < 5.36e15 < i64::MAX`, więc arytmetyka i64 jest dokładna
/// (także dla skrajnych `i32::MIN`/`i32::MAX`). W pozycji startowej
/// (`M == FULL_MATERIAL`, `r == 0`) skala wynosi dokładnie 1.0 i ocena wraca bez
/// zmian. Przy mniejszym materiale lub większym `r` moduł oceny maleje
/// monotonicznie, osiągając 0 przy `r >= 100` lub braku materiału (same króle);
/// znak jest zachowany. Wynik jest przycięty do `i32`, a `M_eff <= FULL_MATERIAL`
/// gwarantuje, że skala nigdy nie przekracza 1.0.
///
/// Odpowiednik w Stockfishu: `scale_evaluation` w `src/evaluate.cpp`
/// (<https://github.com/official-stockfish/Stockfish/blob/28dd41c6d07e462019621b16630c0fe5e2d90739/src/evaluate.cpp>):
/// `material = 521 * pawns + non_pawn_material`, `v += material * v / 90649`,
/// `v -= v * rule50 / 189`. Halogen liczy podobnie liniowo: mnoży ocenę przez
/// `(eval_scale_const + suma wag figur) / 32768` i przez
/// `(fifty_mr_scale_a - fifty_move_count) / fifty_mr_scale_b`
/// (`src/evaluation/evaluate.cpp`, `src/spsa/tuneable.h`). Tutaj stałe materiału
/// są jak w SF, ale oba czynniki są znormalizowane: pełny start daje 1.0,
/// a 100 półruchów — 0.
pub fn scale_eval(pos: &Position, value: i32) -> i32 {
    let material = material_units(pos).min(FULL_MATERIAL);
    let remaining = RULE50_DRAW_PLIES - i64::from(pos.rule50()).min(RULE50_DRAW_PLIES);
    if value == 0 || material == 0 || remaining == 0 {
        return 0;
    }
    let scaled = i64::from(value) * material * remaining / (FULL_MATERIAL * RULE50_DRAW_PLIES);
    scaled.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Materiał obu stron w jednostkach `SCALE_*` (króle mają wagę 0).
#[inline]
fn material_units(pos: &Position) -> i64 {
    let count = |pt: PieceType| i64::from(pos.pieces_t(pt).count_ones());
    SCALE_PAWN * count(PieceType::Pawn)
        + SCALE_KNIGHT * count(PieceType::Knight)
        + SCALE_BISHOP * count(PieceType::Bishop)
        + SCALE_ROOK * count(PieceType::Rook)
        + SCALE_QUEEN * count(PieceType::Queen)
}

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

    #[test]
    fn scale_eval_is_identity_at_full_material_and_zero_rule50() {
        let pos = Position::startpos();
        assert_eq!(pos.rule50(), 0);
        assert_eq!(material_units(&pos), FULL_MATERIAL);
        for value in [
            0,
            1,
            -1,
            15,
            -15,
            800,
            -800,
            30_000,
            -30_000,
            i32::MAX,
            i32::MIN,
        ] {
            assert_eq!(scale_eval(&pos, value), value, "value={value}");
        }
    }

    #[test]
    fn scale_eval_decreases_monotonically_with_rule50() {
        for value in [1000, -1000, 350, -350] {
            let mut prev = i64::MAX;
            for r in 0..=100u16 {
                let fen = format!("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - {r} 1");
                let pos = Position::from_fen(&fen).unwrap();
                let scaled = scale_eval(&pos, value);
                if value > 0 {
                    assert!(scaled >= 0, "znak zgubiony: {scaled}");
                } else {
                    assert!(scaled <= 0, "znak zgubiony: {scaled}");
                }
                let abs = i64::from(scaled).abs();
                assert!(
                    abs < prev,
                    "moduł musi ściśle maleć: value={value} r={r} scaled={scaled}"
                );
                prev = abs;
            }
            assert_eq!(prev, 0, "przy rule50=100 ocena musi być 0");
        }

        for r in [100, 150, 300] {
            let fen = format!("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - {r} 1");
            let pos = Position::from_fen(&fen).unwrap();
            assert_eq!(scale_eval(&pos, 1234), 0, "r={r}");
            // Powyżej progu remisu licznik jest przycinany, wynik pozostaje 0.
        }
    }

    #[test]
    fn scale_eval_decreases_monotonically_with_material() {
        // Malejący materiał w jednostkach skalowania:
        // pełny start (24940), bez hetmanów (19864), K+Q (2538), K+R (1276),
        // K+N (781), K+P (521), same króle (0).
        let fens = [
            chess::STARTPOS_FEN,
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/3QK3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3RK3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3NK3 w - - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ];
        for value in [10_000, -10_000] {
            let mut prev = i64::MAX;
            for fen in fens {
                let pos = Position::from_fen(fen).unwrap();
                let scaled = scale_eval(&pos, value);
                if value > 0 {
                    assert!(scaled >= 0, "{fen}: znak zgubiony");
                } else {
                    assert!(scaled <= 0, "{fen}: znak zgubiony");
                }
                let abs = i64::from(scaled).abs();
                assert!(
                    abs < prev,
                    "moduł musi ściśle maleć: fen={fen} value={value} scaled={scaled}"
                );
                prev = abs;
            }
            assert_eq!(prev, 0, "same króle => 0");
        }

        // Konkretna wartość wzoru: K+Q (2538) przy rule50=0, value=1000:
        // 1000 * 2538 / 24940 = 101 (dzielenie całkowite w stronę zera).
        let q = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        assert_eq!(scale_eval(&q, 1000), 101);
        assert_eq!(scale_eval(&q, -1000), -101);
        assert_eq!(scale_eval(&q, 0), 0);
    }

    #[test]
    fn scale_eval_never_inflates_and_handles_extremes() {
        for fen in crate::BENCH_FENS {
            let pos = Position::from_fen(fen).unwrap();
            for value in [i32::MIN, -30_000, -1, 0, 1, 30_000, i32::MAX] {
                let scaled = scale_eval(&pos, value);
                assert!(
                    i64::from(scaled).abs() <= i64::from(value).abs(),
                    "{fen}: value={value} scaled={scaled}"
                );
                if value > 0 {
                    assert!(scaled >= 0, "{fen}: value={value} scaled={scaled}");
                } else if value < 0 {
                    assert!(scaled <= 0, "{fen}: value={value} scaled={scaled}");
                } else {
                    assert_eq!(scaled, 0, "{fen}");
                }
            }
        }

        let bare = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        for value in [1, -1, 12_345, -12_345, i32::MAX, i32::MIN] {
            assert_eq!(scale_eval(&bare, value), 0, "brak materiału => 0");
        }
    }

    #[test]
    fn scale_eval_counts_each_piece_type_and_applies_rule50_formula() {
        let cases = [
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", SCALE_PAWN),
            ("4k3/8/8/8/8/8/8/3NK3 w - - 0 1", SCALE_KNIGHT),
            ("4k3/8/8/8/8/8/8/3BK3 w - - 0 1", SCALE_BISHOP),
            ("4k3/8/8/8/8/8/8/3RK3 w - - 0 1", SCALE_ROOK),
            ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", SCALE_QUEEN),
            ("4k3/8/8/3p4/8/8/8/4K3 w - - 0 1", SCALE_PAWN),
            ("4k3/8/8/3n4/8/8/8/4K3 w - - 0 1", SCALE_KNIGHT),
            ("4k3/8/8/3b4/8/8/8/4K3 w - - 0 1", SCALE_BISHOP),
            ("4k3/8/8/3r4/8/8/8/4K3 w - - 0 1", SCALE_ROOK),
            ("4k3/8/8/3q4/8/8/8/4K3 w - - 0 1", SCALE_QUEEN),
        ];
        for (fen, units) in cases {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(material_units(&pos), units, "{fen}");
            // Przy value == FULL_MATERIAL skala na rule50=0 zwraca wprost materiał.
            assert_eq!(
                scale_eval(&pos, FULL_MATERIAL as i32),
                units as i32,
                "{fen}"
            );
            for value in [1i32, -1, 12345, -12345, i32::MAX, i32::MIN] {
                let want =
                    (i128::from(value) * i128::from(units) / i128::from(FULL_MATERIAL)) as i32;
                assert_eq!(scale_eval(&pos, value), want, "{fen} value={value}");
            }

            let fen50 = fen.replace(" - 0 1", " - 50 1");
            let pos50 = Position::from_fen(&fen50).unwrap();
            assert_eq!(pos50.rule50(), 50, "{fen50}");
            for value in [1i32, 1000, -1000, 12345, -12345, i32::MAX, i32::MIN] {
                let want = (i128::from(value) * i128::from(units) * 50
                    / (i128::from(FULL_MATERIAL) * 100)) as i32;
                assert_eq!(scale_eval(&pos50, value), want, "{fen50} value={value}");
            }
        }
        // Wartości przy granicach rule50: 99 daje resztkowy 1% materiału, 100 i więcej zero.
        let pos99 = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 99 1").unwrap();
        let want99 = (i128::from(249_400) * i128::from(SCALE_QUEEN)
            / (i128::from(FULL_MATERIAL) * 100)) as i32;
        assert_eq!(want99, 253);
        assert_eq!(scale_eval(&pos99, 249_400), want99);
        for r in [100u16, 101, 255, u16::MAX] {
            let fen = format!("4k3/8/8/8/8/8/8/3QK3 w - - {r} 1");
            let pos = Position::from_fen(&fen).unwrap();
            assert_eq!(pos.rule50(), r);
            assert_eq!(scale_eval(&pos, 249_400), 0, "r={r}");
        }
    }

    #[test]
    fn scale_eval_custom_fen_underpromotion_and_material_cap() {
        // Pion na a7 (przed promocją) i niska ocena przy wysokim rule50.
        let pawn = Position::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 50 1").unwrap();
        assert_eq!(pawn.rule50(), 50);
        assert_eq!(material_units(&pawn), SCALE_PAWN);
        let want = (i128::from(1000) * i128::from(SCALE_PAWN) * 50
            / (i128::from(FULL_MATERIAL) * 100)) as i32;
        assert_eq!(want, 10);
        assert_eq!(scale_eval(&pawn, 1000), want);
        assert_eq!(scale_eval(&pawn, -1000), -want);

        // Underpromocja do skoczka: K+S vs K, rule50=99 i 100+.
        let knight = Position::from_fen("4k3/8/8/8/8/8/8/4K1N1 w - - 99 1").unwrap();
        assert_eq!(knight.rule50(), 99);
        assert_eq!(material_units(&knight), SCALE_KNIGHT);
        let want = (i128::from(10_000) * i128::from(SCALE_KNIGHT)
            / (i128::from(FULL_MATERIAL) * 100)) as i32;
        assert_eq!(want, 3);
        assert_eq!(scale_eval(&knight, 10_000), want);
        for r in [100u16, 150] {
            let fen = format!("4k3/8/8/8/8/8/8/4K1N1 w - - {r} 1");
            let pos = Position::from_fen(&fen).unwrap();
            assert_eq!(pos.rule50(), r);
            assert_eq!(scale_eval(&pos, 10_000), 0, "r={r}");
        }

        // Materiał ponad start (10 hetmanów + pion) jest przycinany do FULL_MATERIAL,
        // więc skala nigdy nie przekracza 1.0.
        let bogaty = Position::from_fen("7k/6pp/8/8/8/8/QQQQQQQQ/QQ2K3 w - - 0 1").unwrap();
        assert!(
            material_units(&bogaty) > FULL_MATERIAL,
            "{}",
            material_units(&bogaty)
        );
        for value in [0, 1, -1, 1000, -1000, 12345, i32::MAX, i32::MIN] {
            assert_eq!(scale_eval(&bogaty, value), value, "value={value}");
        }
        let bogaty50 = Position::from_fen("7k/6pp/8/8/8/8/QQQQQQQQ/QQ2K3 w - - 50 1").unwrap();
        assert_eq!(scale_eval(&bogaty50, 12345), 6172);
        assert_eq!(scale_eval(&bogaty50, -12345), -6172);
        assert_eq!(scale_eval(&bogaty50, i32::MAX), i32::MAX / 2);
        assert_eq!(scale_eval(&bogaty50, i32::MIN), i32::MIN / 2);
    }
}
