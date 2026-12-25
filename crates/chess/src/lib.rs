//! Plansza, ruchy, FEN i perft.
//!
//! Etap 0: pusty szkielet. Zakres etapu 1 (PLAN.md 3.1):
//! - bitboardy, magic/PEXT, `Move` jako `u16`,
//! - pseudolegalny generator (`captures`, `quiets`, `evasions`) + `is_legal`, `is_pseudo_legal`,
//!   `gives_check`,
//! - inkrementalny Zobrist: główny, `pawn_key`, `non_pawn_key[2]`, `minor_key`, `major_key`,
//! - stos stanów (`StateInfo`), Chess960/DFRC od początku, cuckoo (`has_game_cycle`).

pub mod attacks;
pub mod cuckoo;
pub mod fen;
pub mod movegen;
pub mod notation;
pub mod perft;
pub mod position;
pub mod see;
pub mod types;
pub mod zobrist;

pub use fen::FenError;
pub use movegen::{
    GenType, generate, generate_legal, generate_legal_moves, has_legal_move, is_pseudo_legal,
    is_pseudo_legal_slow,
};
pub use perft::{perft, perft_divide};
pub use position::{CheckInfo, Position, StateInfo};
pub use types::{Bitboard, Color, Move, MoveKind, MoveList, Piece, PieceType, Square};

/// Pozycja startowa w notacji FEN.
pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Jeden wpis zestawu perft: FEN i oczekiwane liczby węzłów dla kolejnych głębokości.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerftCase {
    pub fen: String,
    /// Pary (głębokość, liczba węzłów).
    pub expected: Vec<(u32, u64)>,
}

/// Wczytuje zestaw perft w formacie EPD: `<FEN> ;D<n> <węzły> ;D<m> <węzły> ...`.
/// Puste linie i linie zaczynające się od `#` są pomijane.
pub fn parse_perft_epd(text: &str) -> Result<Vec<PerftCase>, String> {
    let mut cases = Vec::new();
    for (no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split(';');
        let fen = parts.next().unwrap_or_default().trim().to_string();
        if fen.split_whitespace().count() < 4 {
            return Err(format!("linia {}: niepełny FEN", no + 1));
        }
        let mut expected = Vec::new();
        for part in parts {
            let mut it = part.split_whitespace();
            let (Some(tag), Some(nodes), None) = (it.next(), it.next(), it.next()) else {
                return Err(format!("linia {}: zły wpis `{part}`", no + 1));
            };
            let depth = tag
                .strip_prefix('D')
                .and_then(|d| d.parse::<u32>().ok())
                .ok_or_else(|| format!("linia {}: zła głębokość `{tag}`", no + 1))?;
            let nodes = nodes
                .parse::<u64>()
                .map_err(|_| format!("linia {}: zła liczba węzłów `{nodes}`", no + 1))?;
            expected.push((depth, nodes));
        }
        if expected.is_empty() {
            return Err(format!("linia {}: brak oczekiwanych wartości", no + 1));
        }
        cases.push(PerftCase { fen, expected });
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_epd_line() {
        let cases =
            parse_perft_epd("# komentarz\n8/8/8/8/8/8/8/K6k w - - 0 1 ;D1 3 ;D2 9\n").unwrap();
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].expected, vec![(1, 3), (2, 9)]);
    }

    #[test]
    fn rejects_malformed_lines() {
        assert!(parse_perft_epd("8/8/8/8 w ;D1 3").is_err());
        assert!(parse_perft_epd("8/8/8/8/8/8/8/K6k w - - 0 1 ;X1 3").is_err());
        assert!(parse_perft_epd("8/8/8/8/8/8/8/K6k w - - 0 1").is_err());
    }
}
