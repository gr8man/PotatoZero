//! Notacja UCI ruchów.
//!
//! Roszada: w trybie standardowym król na pole docelowe (`e1g1`), w Chess960 król bierze
//! własną wieżę (`e1h1`). Każdy tryb przyjmuje tylko swoją konwencję, bo w Chess960 ruch
//! „król na g1” bywa zwykłym ruchem króla (np. król f1, wieża h1).

use crate::movegen::{castling_king_target, is_pseudo_legal};
use crate::position::{Position, castling_index, castling_targets};
use crate::types::{Move, MoveKind, PieceType, Square};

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
        let s = s.trim();
        let b = s.as_bytes();
        if b.len() != 4 && b.len() != 5 {
            return None;
        }
        let from = parse_square(&b[0..2])?;
        let to = parse_square(&b[2..4])?;
        let legal = |m: Move| is_pseudo_legal(self, m) && self.is_legal(m);

        if b.len() == 5 {
            let pt = match b[4] {
                b'n' | b'N' => PieceType::Knight,
                b'b' | b'B' => PieceType::Bishop,
                b'r' | b'R' => PieceType::Rook,
                b'q' | b'Q' => PieceType::Queen,
                _ => return None,
            };
            let m = Move::promotion(from, to, pt);
            return legal(m).then_some(m);
        }

        let m = Move::new(from, to);
        if legal(m) {
            return Some(m);
        }
        if self.ep_square() == Some(to) {
            let m = Move::en_passant(from, to);
            if legal(m) {
                return Some(m);
            }
        }
        if self.chess960 {
            let m = Move::castling(from, to);
            return legal(m).then_some(m);
        }
        // Standardowo UCI podaje pole docelowe króla, a nie wieży.
        let pc = self.piece_on(from)?;
        let us = self.side_to_move();
        if pc.color != us || pc.kind != PieceType::King {
            return None;
        }
        let queenside = to.file() < from.file();
        let (king_target, _) = castling_targets(us, queenside);
        if king_target != to {
            return None;
        }
        let rook = self.castling_rook(castling_index(us, queenside))?;
        let m = Move::castling(from, rook);
        if castling_king_target(self, m) != to {
            return None;
        }
        legal(m).then_some(m)
    }
}

/// Pole z dwóch bajtów `[a-h][1-8]` (wielkość liter bez znaczenia).
fn parse_square(b: &[u8]) -> Option<Square> {
    let file = match b[0] {
        b'a'..=b'h' => b[0] - b'a',
        b'A'..=b'H' => b[0] - b'A',
        _ => return None,
    };
    let rank = match b[1] {
        b'1'..=b'8' => b[1] - b'1',
        _ => return None,
    };
    Some(Square::new(file, rank))
}
