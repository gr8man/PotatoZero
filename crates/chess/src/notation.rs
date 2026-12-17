//! Notacja UCI ruchów.
//!
//! Roszada: w trybie standardowym król na pole docelowe (`e1g1`), w Chess960 król bierze
//! własną wieżę (`e1h1`). Każdy tryb przyjmuje tylko swoją konwencję, bo w Chess960 ruch
//! „król na g1” bywa zwykłym ruchem króla (np. król f1, wieża h1).

use crate::movegen::{castling_king_target, generate_legal};
use crate::position::Position;
use crate::types::{Move, MoveKind};

impl Position {
    /// Ruch w notacji UCI.
    pub fn move_to_uci(&self, m: Move) -> String {
        if m == Move::NONE {
            return "0000".into();
        }
        let to = if m.kind() == MoveKind::Castling && !self.chess960 {
            castling_king_target(self, m)
        } else {
            m.to()
        };
        let mut s = format!("{}{}", m.from(), to);
        if m.kind() == MoveKind::Promotion {
            s.push(m.promo().to_char());
        }
        s
    }

    /// Legalny ruch zapisany w notacji UCI (wielkość liter promocji bez znaczenia).
    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let s = s.trim().to_ascii_lowercase();
        generate_legal(self)
            .iter()
            .copied()
            .find(|&m| self.move_to_uci(m) == s)
    }
}
