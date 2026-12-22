//! Przeszukiwanie, ocena i tablica transpozycji.
//!
//! `bench` przeszukuje ustalony zestaw pozycji. Liczba węzłów z `bench` to podpis
//! commita (`Bench: N` w opisie) — każda zmiana, która go zmienia, wymaga SPRT.

pub mod eval;
pub mod movepick;
pub mod score;
pub mod search;
pub mod syzygy;
pub mod time;
pub mod tt;
pub mod tune;
pub mod zadania;

use std::time::{Duration, Instant};

/// Pozycje `bench`. Zestaw jest stały: zmiana listy zmienia podpis wszystkich commitów.
pub const BENCH_FENS: &[&str] = &[
    chess::STARTPOS_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQ1RK1 w - - 0 7",
    "2r3k1/pp3ppp/2n1p3/3p4/3P4/2P1PN2/P4PPP/2R3K1 w - - 0 20",
    "8/8/4k3/3p4/3P4/4K3/8/8 w - - 0 50",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/5pk1/6p1/7p/7P/6P1/5PK1/3q4 b - - 0 45",
    "4r1k1/1q3ppp/p7/1p1Qp3/4P3/1P5P/P4PP1/3R2K1 w - - 0 28",
    "r2q1rk1/1b2bppp/p2ppn2/1p6/3NP3/1BN1B3/PPP1QPPP/R4RK1 w - - 0 12",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "8/8/8/4k3/8/8/2Q5/K7 w - - 0 1",
];

/// Domyślna głębokość `bench`. Rośnie razem z heurystykami przycinania (bazowe
/// alfa-beta bez nich na głębokości 12 trwa minuty); zmiana tylko osobnym commitem.
pub const BENCH_DEPTH: u32 = 7;

/// Wynik `bench`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchResult {
    pub nodes: u64,
    pub elapsed: Duration,
}

impl BenchResult {
    /// Węzły na sekundę (0, gdy czas jest zerowy).
    pub fn nps(&self) -> u64 {
        (u128::from(self.nodes) * 1_000_000)
            .checked_div(self.elapsed.as_micros())
            .map_or(0, |n| u64::try_from(n).unwrap_or(u64::MAX))
    }
}

/// Rozmiar TT w `bench` (stały, bo wpływa na liczbę węzłów).
pub const BENCH_HASH_MB: usize = 16;

/// Przeszukuje każdą pozycję z `BENCH_FENS` na zadaną głębokość. Przed każdą pozycją
/// TT i historie są czyszczone, więc wynik nie zależy od kolejności ani od poprzednich
/// wyszukiwań — liczba węzłów jest deterministyczna.
pub fn bench(depth: u32) -> BenchResult {
    let mut s = search::searcher_with_hash(BENCH_HASH_MB);
    let limits = time::Limits::depth(depth.clamp(1, 64) as i32);
    let start = Instant::now();
    let mut nodes = 0;
    for fen in BENCH_FENS {
        let mut pos = chess::Position::from_fen(fen).expect("FEN z bench jest poprawny");
        s.new_game();
        nodes += s.search(&mut pos, &limits, &mut |_| {}).nodes;
    }
    BenchResult {
        nodes,
        elapsed: start.elapsed(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_fens_are_unique_and_well_formed() {
        let mut seen = std::collections::HashSet::new();
        for fen in BENCH_FENS {
            assert!(seen.insert(*fen), "powtórzony FEN w bench: {fen}");
            assert_eq!(fen.split_whitespace().count(), 6, "FEN bez 6 pól: {fen}");
        }
    }

    #[test]
    fn bench_fens_are_legal_positions() {
        for fen in BENCH_FENS {
            let pos = chess::Position::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
            assert!(chess::has_legal_move(&pos), "{fen}: brak ruchów");
        }
    }

    #[test]
    fn nps_handles_zero_time() {
        let r = BenchResult {
            nodes: 10,
            elapsed: Duration::ZERO,
        };
        assert_eq!(r.nps(), 0);
    }
}
