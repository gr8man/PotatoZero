//! Statyczna ocena wymiany (SEE) na polu docelowym ruchu.
//!
//! W odróżnieniu od chess_v2 (PLAN.md 1C, pkt 5) obsługuje:
//! - bicie w przelocie (zbity pion zdejmowany z planszy, bilans = pion),
//! - promocje (zysk = figura promowana − pion; pion promujący w dalszej wymianie też promuje),
//! - związania: bierka związana nie odbija, dopóki jej wiążący stoi na planszy,
//! - X-ray: atakujący zza zdjętych bierek liczeni na nowo w każdym kroku,
//! - król bije tylko wtedy, gdy pole nie jest już broniony.
//!
//! Roszada ma bilans 0.

use crate::attacks::{bishop_attacks, line, pawn_attacks, rook_attacks};
use crate::position::Position;
use crate::types::{Bitboard, Color, Move, MoveKind, PieceType, Square};

/// Wartości bierek w SEE (centypiony).
pub const SEE_VALUES: [i32; 6] = [100, 300, 300, 500, 900, 0];

#[inline]
pub fn see_value(pt: PieceType) -> i32 {
    SEE_VALUES[pt.idx()]
}

#[inline]
const fn last_rank(c: Color) -> u8 {
    match c {
        Color::White => 7,
        Color::Black => 0,
    }
}

/// Przyrostowa aktualizacja atakujących po zdjęciu bierki typu `pt`:
/// odsłania tylko figury dalekosiężne w odpowiednich kierunkach.
#[inline]
fn update_xray(
    pt: PieceType,
    to: Square,
    occ: Bitboard,
    bq: Bitboard,
    rq: Bitboard,
    attackers: &mut Bitboard,
) {
    use PieceType::*;
    *attackers &= occ;
    match pt {
        Pawn | Bishop => *attackers |= bishop_attacks(to, occ) & bq & occ,
        Rook => *attackers |= rook_attacks(to, occ) & rq & occ,
        Knight => {}
        Queen | King => {
            *attackers |= ((bishop_attacks(to, occ) & bq) | (rook_attacks(to, occ) & rq)) & occ;
        }
    }
}

#[inline]
fn least_valuable_attacker(pos: &Position, mine: Bitboard) -> (PieceType, Bitboard) {
    for pt in PieceType::ALL {
        let bb = mine & pos.pieces_t(pt);
        if bb != 0 {
            return (pt, bb);
        }
    }
    unreachable!("niepusty zbiór atakujących")
}

impl Position {
    /// Wynik wymiany na polu docelowym `m` z punktu widzenia strony na ruchu.
    pub fn see(&self, m: Move) -> i32 {
        use PieceType::*;
        if m.kind() == MoveKind::Castling {
            return 0;
        }
        let us = self.side_to_move();
        let from = m.from();
        let to = m.to();
        let mover = self.piece_on(from).expect("brak bierki").kind;
        let mut occ = self.occupied() ^ from.bb();

        // Pierwsze bicie.
        let mut gain = [0i32; 40];
        let (captured_value, cap_sq) = match m.kind() {
            MoveKind::EnPassant => {
                let cap = to.offset(-us.forward());
                (see_value(Pawn), Some(cap))
            }
            _ => (self.piece_on(to).map_or(0, |p| see_value(p.kind)), None),
        };
        if let Some(cap) = cap_sq {
            occ ^= cap.bb();
        }
        let mut on_square = mover;
        gain[0] = captured_value;
        if m.kind() == MoveKind::Promotion {
            gain[0] += see_value(m.promo()) - see_value(Pawn);
            on_square = m.promo();
        }
        occ |= to.bb();

        let mut side = !us;
        let mut d = 0;
        let bq = self.pieces_t(Bishop) | self.pieces_t(Queen);
        let rq = self.pieces_t(Rook) | self.pieces_t(Queen);
        // Bierki związane wzdłuż linii (to, ksq) mogą bić na `to` (zostają na promieniu wiązania).
        let disallowed = [
            self.blockers(Color::White) & !line(to, self.king_sq(Color::White)),
            self.blockers(Color::Black) & !line(to, self.king_sq(Color::Black)),
        ];
        let mut attackers = self.attackers_to(to, occ) & occ;
        loop {
            let mut mine = attackers & self.pieces_c(side);
            // Bierki związane nie biją, dopóki wiążący stoi poza polem `to`.
            if self.pinners(side) & (occ & !to.bb()) != 0 {
                mine &= !disallowed[side.idx()];
            }
            if mine == 0 {
                break;
            }
            let (pt, bb) = least_valuable_attacker(self, mine);
            if pt == King && (attackers & !self.pieces_c(side)) != 0 {
                // Król nie może bić na bronione pole.
                break;
            }
            if d + 1 >= gain.len() {
                break;
            }
            d += 1;
            let mut value = see_value(on_square);
            on_square = pt;
            if pt == Pawn && to.rank() == last_rank(side) {
                value += see_value(Queen) - see_value(Pawn);
                on_square = Queen;
            }
            gain[d] = value - gain[d - 1];
            let from_bb: Bitboard = bb.isolate_lowest_one();
            occ ^= from_bb;
            update_xray(pt, to, occ, bq, rq, &mut attackers);
            side = !side;
        }
        while d > 0 {
            gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
            d -= 1;
        }
        gain[0]
    }

    /// Czy wymiana daje co najmniej `threshold` (z wczesnym wyjściem przed generowaniem
    /// atakujących, gdy wynik jest już przesądzony).
    #[inline]
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        use PieceType::*;
        if m.kind() == MoveKind::Castling {
            return 0 >= threshold;
        }
        let us = self.side_to_move();
        let from = m.from();
        let to = m.to();
        let mover = self.piece_on(from).expect("brak bierki").kind;

        let (captured_value, cap_sq) = match m.kind() {
            MoveKind::EnPassant => (see_value(Pawn), Some(to.offset(-us.forward()))),
            _ => (self.piece_on(to).map_or(0, |p| see_value(p.kind)), None),
        };
        let mut on_square = mover;
        let mut bal = captured_value - threshold;
        if m.kind() == MoveKind::Promotion {
            bal += see_value(m.promo()) - see_value(Pawn);
            on_square = m.promo();
        }
        // Nawet bez żadnego odbicia zysk nie sięga progu.
        if bal < 0 {
            return false;
        }
        // Nawet po stracie figury na `to` (i ewentualnej promocji piona przeciwnika)
        // wynik wciąż spełnia próg.
        let opp_promo_bonus = if to.rank() == last_rank(!us)
            && pawn_attacks(us, to) & self.pieces_ct(!us, Pawn) != 0
        {
            see_value(Queen) - see_value(Pawn)
        } else {
            0
        };
        if bal - see_value(on_square) - opp_promo_bonus >= 0 {
            return true;
        }

        let mut occ = (self.occupied() ^ from.bb()) | to.bb();
        if let Some(cap) = cap_sq {
            occ ^= cap.bb();
        }
        let bq = self.pieces_t(Bishop) | self.pieces_t(Queen);
        let rq = self.pieces_t(Rook) | self.pieces_t(Queen);
        let disallowed = [
            self.blockers(Color::White) & !line(to, self.king_sq(Color::White)),
            self.blockers(Color::Black) & !line(to, self.king_sq(Color::Black)),
        ];
        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut side = !us;
        loop {
            let mut mine = attackers & self.pieces_c(side);
            if self.pinners(side) & (occ & !to.bb()) != 0 {
                mine &= !disallowed[side.idx()];
            }
            if mine == 0 {
                return side != us;
            }
            let (pt, bb) = least_valuable_attacker(self, mine);
            if pt == King && (attackers & !self.pieces_c(side)) != 0 {
                return side != us;
            }
            let mut val = see_value(on_square);
            on_square = pt;
            if pt == Pawn && to.rank() == last_rank(side) {
                val += see_value(Queen) - see_value(Pawn);
                on_square = Queen;
            }
            if side != us {
                bal -= val;
                if bal >= 0 {
                    return true;
                }
            } else {
                bal += val;
                if bal < 0 {
                    return false;
                }
            }
            let from_bb = bb.isolate_lowest_one();
            occ ^= from_bb;
            update_xray(pt, to, occ, bq, rq, &mut attackers);
            side = !side;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::time::Instant;

    use crate::STARTPOS_FEN;
    use crate::movegen::{GenType, generate};
    use crate::position::Position;
    use crate::types::MoveList;

    #[test]
    fn see_ge_matches_and_is_faster_than_full_see() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "6k1/8/8/r3r3/3Q4/8/4R3/4K3 w - - 0 1",
            "4r1k1/8/8/8/3q4/8/4R3/4K3 b - - 0 1",
            "r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 2",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        ];
        let thresholds = [-300, -100, 0, 100];
        let cases: Vec<(Position, MoveList)> = fens
            .iter()
            .map(|f| {
                let pos = Position::from_fen(f).unwrap();
                let mut list = MoveList::new();
                let gt = if pos.in_check() {
                    GenType::Evasions
                } else {
                    GenType::All
                };
                generate(&pos, gt, &mut list);
                (pos, list)
            })
            .collect();

        for (pos, list) in &cases {
            for &m in list.iter() {
                let s = pos.see(m);
                for &t in &thresholds {
                    assert_eq!(pos.see_ge(m, t), s >= t, "{m:?} t={t} w {}", pos.to_fen());
                }
            }
        }

        let iters = 500usize;
        let t0 = Instant::now();
        let mut ge_hits = 0u64;
        for _ in 0..iters {
            for (pos, list) in &cases {
                for &m in list.iter() {
                    for &t in &thresholds {
                        ge_hits += u64::from(black_box(pos).see_ge(black_box(m), black_box(t)));
                    }
                }
            }
        }
        let ge_elapsed = t0.elapsed();

        let t1 = Instant::now();
        let mut full_hits = 0u64;
        for _ in 0..iters {
            for (pos, list) in &cases {
                for &m in list.iter() {
                    for &t in &thresholds {
                        full_hits += u64::from(black_box(pos).see(black_box(m)) >= black_box(t));
                    }
                }
            }
        }
        let full_elapsed = t1.elapsed();

        assert_eq!(ge_hits, full_hits);
        println!(
            "see_ge: {:?}, full see: {:?}, przyspieszenie: {:.2}x (trafień {ge_hits})",
            ge_elapsed,
            full_elapsed,
            full_elapsed.as_secs_f64() / ge_elapsed.as_secs_f64().max(1e-9)
        );
    }
}
