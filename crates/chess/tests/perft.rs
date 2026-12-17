//! Perft: zestaw standardowy i Chess960 (PLAN.md część 4, test 1).

use chess::{PerftCase, Position, parse_perft_epd, perft};

const PERFT: &str = include_str!("data/perft.epd");
const PERFT960: &str = include_str!("data/perft960.epd");

/// Liczba węzłów, powyżej której głębokość idzie do testu ciężkiego (`--ignored`).
const QUICK_LIMIT: u64 = 5_000_000;

fn run(cases: &[PerftCase], limit: u64) {
    for case in cases {
        let mut pos = Position::from_fen(&case.fen).unwrap();
        let before = pos.clone();
        for &(depth, expected) in &case.expected {
            if expected > limit {
                continue;
            }
            assert_eq!(
                perft(&mut pos, depth),
                expected,
                "{} głębokość {depth}",
                case.fen
            );
        }
        assert_eq!(pos, before, "pozycja zmieniona po perft: {}", case.fen);
    }
}

#[test]
fn perft_data_files_parse() {
    let std = parse_perft_epd(PERFT).unwrap();
    let frc = parse_perft_epd(PERFT960).unwrap();
    assert_eq!(std.len(), 6);
    assert_eq!(frc.len(), 36);
    assert!(
        std.iter()
            .all(|c| c.expected.windows(2).all(|w| w[0].1 < w[1].1))
    );
}

#[test]
fn perft_standard_quick() {
    run(&parse_perft_epd(PERFT).unwrap(), QUICK_LIMIT);
}

#[test]
fn perft_chess960_quick() {
    run(&parse_perft_epd(PERFT960).unwrap(), QUICK_LIMIT);
}

#[test]
#[ignore = "ciężki: pełne głębokości (do 200 mln węzłów)"]
fn perft_standard_full() {
    run(&parse_perft_epd(PERFT).unwrap(), u64::MAX);
}

#[test]
#[ignore = "ciężki: pełne głębokości Chess960 (do 600 mln węzłów)"]
fn perft_chess960_full() {
    run(&parse_perft_epd(PERFT960).unwrap(), u64::MAX);
}
