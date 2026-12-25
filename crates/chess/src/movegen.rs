//! Generator ruchów pseudolegalnych (legalność sprawdza `Position::is_legal`).
//!
//! Tryby (PLAN.md 3.1):
//! - `Noisy`: bicia (z biciem w przelocie) i wszystkie promocje,
//! - `Quiet`: ruchy bez bicia i bez promocji, z roszadami,
//! - `Evasions`: wszystkie ucieczki przed szachem,
//! - `All`: `Noisy` + `Quiet` (bez szacha).
//!
//! `Noisy` i `Quiet` są rozłączne i razem dają `All`; przy szachu używa się `Evasions`.

use crate::attacks::{
    RANK_3, RANK_6, Squares, attacks, between, bishop_attacks, king_attacks, knight_attacks, line,
    lsb, more_than_one, pawn_attacks, pawn_attacks_bb, queen_attacks, rook_attacks,
};
use crate::position::{Position, castling_index};
use crate::types::{Bitboard, Color, Move, MoveList, PieceType, Square};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenType {
    Noisy,
    Quiet,
    Evasions,
    All,
}

const PROMOS: [PieceType; 4] = [
    PieceType::Queen,
    PieceType::Knight,
    PieceType::Rook,
    PieceType::Bishop,
];

/// Dopisuje do `list` ruchy pseudolegalne danego typu.
pub fn generate(pos: &Position, gt: GenType, list: &mut MoveList) {
    let us = pos.side_to_move();
    let them = !us;
    let ksq = pos.king_sq(us);
    let empty = !pos.occupied();
    let enemies = pos.pieces_c(them);
    debug_assert!(gt != GenType::Evasions || pos.in_check());
    debug_assert!(gt == GenType::Evasions || !pos.in_check() || gt != GenType::All);

    // Maski pól docelowych: dla ruchów cichych i dla bić.
    let (quiet_mask, noisy_mask, want_noisy, want_quiet) = match gt {
        GenType::Noisy => (0, enemies, true, false),
        GenType::Quiet => (empty, 0, false, true),
        GenType::All => (empty, enemies, true, true),
        GenType::Evasions => {
            let checkers = pos.checkers();
            debug_assert!(checkers != 0);
            // Król: dowolne pole bez własnej bierki (legalność sprawdzi is_legal).
            for to in Squares(king_attacks(ksq) & !pos.pieces_c(us)) {
                list.push(Move::new(ksq, to));
            }
            if more_than_one(checkers) {
                return;
            }
            let checker = lsb(checkers);
            (between(ksq, checker), checkers, true, true)
        }
    };

    gen_pawns(
        pos, us, quiet_mask, noisy_mask, want_noisy, want_quiet, gt, list,
    );

    let targets = quiet_mask | noisy_mask;
    let occ = pos.occupied();
    for from in Squares(pos.pieces_ct(us, PieceType::Knight)) {
        for to in Squares(knight_attacks(from) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, PieceType::Bishop)) {
        for to in Squares(bishop_attacks(from, occ) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, PieceType::Rook)) {
        for to in Squares(rook_attacks(from, occ) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, PieceType::Queen)) {
        for to in Squares(queen_attacks(from, occ) & targets) {
            list.push(Move::new(from, to));
        }
    }

    if gt != GenType::Evasions {
        for to in Squares(king_attacks(ksq) & targets) {
            list.push(Move::new(ksq, to));
        }
        if want_quiet {
            for queenside in [false, true] {
                let idx = castling_index(us, queenside);
                if pos.castling_rights() & (1 << idx) == 0 {
                    continue;
                }
                let rook = pos.castling_rook(idx).expect("prawo roszady bez wieży");
                if pos.castling_path(idx) & pos.occupied() == 0 {
                    list.push(Move::castling(ksq, rook));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gen_pawns(
    pos: &Position,
    us: Color,
    quiet_mask: Bitboard,
    noisy_mask: Bitboard,
    want_noisy: bool,
    want_quiet: bool,
    gt: GenType,
    list: &mut MoveList,
) {
    let them = !us;
    let pawns = pos.pieces_ct(us, PieceType::Pawn);
    let empty = !pos.occupied();
    let enemies = pos.pieces_c(them);
    let up = us.forward();
    let promo_from_rank: Bitboard = if us == Color::White {
        crate::attacks::RANK_7
    } else {
        crate::attacks::RANK_2
    };
    let double_rank: Bitboard = if us == Color::White { RANK_3 } else { RANK_6 };
    let shift = |bb: Bitboard, d: i8| -> Bitboard { if d > 0 { bb << d } else { bb >> (-d) } };

    let promoters = pawns & promo_from_rank;
    let normal = pawns & !promo_from_rank;

    // Promocje (zawsze „głośne”): pchnięcie na puste pole i bicia.
    if want_noisy && promoters != 0 {
        // Przy szachu pchnięcie promujące musi zasłaniać (quiet_mask), bicie — bić szachującego.
        let push_mask = if gt == GenType::Evasions {
            quiet_mask
        } else {
            empty
        };
        for to in Squares(shift(promoters, up) & empty & push_mask) {
            let from = to.offset(-up);
            for pt in PROMOS {
                list.push(Move::promotion(from, to, pt));
            }
        }
        for from in Squares(promoters & pawn_attacks_bb(them, enemies & noisy_mask)) {
            for to in Squares(pawn_attacks(us, from) & enemies & noisy_mask) {
                for pt in PROMOS {
                    list.push(Move::promotion(from, to, pt));
                }
            }
        }
    }

    if want_quiet {
        let single = shift(normal, up) & empty;
        let double = shift(single & double_rank, up) & empty;
        for to in Squares(single & quiet_mask) {
            list.push(Move::new(to.offset(-up), to));
        }
        for to in Squares(double & quiet_mask) {
            list.push(Move::new(to.offset(-2 * up), to));
        }
    }

    if want_noisy {
        let caps = enemies & noisy_mask;
        if caps != 0 {
            for from in Squares(normal & pawn_attacks_bb(them, caps)) {
                for to in Squares(pawn_attacks(us, from) & caps) {
                    list.push(Move::new(from, to));
                }
            }
        }
        if let Some(ep) = pos.ep_square() {
            let cap_sq = ep.offset(-up);
            // Przy szachu bicie w przelocie musi zbić szachującego piona albo zasłonić.
            let allowed = gt != GenType::Evasions
                || noisy_mask & cap_sq.bb() != 0
                || quiet_mask & ep.bb() != 0;
            if allowed {
                for from in Squares(normal & pawn_attacks(them, ep)) {
                    list.push(Move::en_passant(from, ep));
                }
            }
        }
    }
}

#[inline]
fn pin_line(ksq: Square, pinned: Bitboard, from: Square) -> Bitboard {
    if pinned & from.bb() != 0 {
        line(ksq, from)
    } else {
        !0
    }
}

#[inline]
fn push_promotions(from: Square, to: Square, list: &mut MoveList) {
    for pt in PROMOS {
        list.push(Move::promotion(from, to, pt));
    }
}

/// Generuje wyłącznie legalne ruchy (bez późniejszego filtra `is_legal`).
/// Wymaga policzonego `check_info` (`ensure_check_info`).
pub fn generate_legal_moves(pos: &Position, gt: GenType, list: &mut MoveList) {
    debug_assert!(
        pos.check_info_ready(),
        "generate_legal_moves bez ensure_check_info"
    );
    let us = pos.side_to_move();
    let them = !us;
    if pos.checkers() != 0 {
        gen_legal_evasions(pos, us, them, list);
        return;
    }
    match gt {
        GenType::Noisy => gen_legal_noisy(pos, us, them, list),
        GenType::Quiet => gen_legal_quiet(pos, us, them, list),
        GenType::All | GenType::Evasions => gen_legal_all(pos, us, them, list),
    }
}

/// `All` w tej samej kolejności co generator pseudolegalny (bicia i ciche razem).
fn gen_legal_all(pos: &Position, us: Color, them: Color, list: &mut MoveList) {
    use PieceType::*;
    let occ = pos.occupied();
    let empty = !occ;
    let enemies = pos.pieces_c(them);
    let targets = !pos.pieces_c(us);
    let ksq = pos.king_sq(us);
    let pinned = pos.blockers(us) & pos.pieces_c(us);
    let danger = pos.king_danger();
    let pawns = pos.pieces_ct(us, Pawn);
    let promo_from: Bitboard = if us == Color::White {
        crate::attacks::RANK_7
    } else {
        crate::attacks::RANK_2
    };
    let promoters = pawns & promo_from;
    let normal = pawns & !promo_from;
    let up = us.forward();
    let shift = |bb: Bitboard, d: i8| -> Bitboard { if d > 0 { bb << d } else { bb >> (-d) } };

    for to in Squares(shift(promoters, up) & empty) {
        let from = to.offset(-up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            push_promotions(from, to, list);
        }
    }
    for from in Squares(promoters) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(pawn_attacks(us, from) & enemies & mask) {
            push_promotions(from, to, list);
        }
    }
    let single = shift(normal, up) & empty;
    for to in Squares(single) {
        let from = to.offset(-up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            list.push(Move::new(from, to));
        }
    }
    let double_rank: Bitboard = if us == Color::White { RANK_3 } else { RANK_6 };
    let double = shift(single & double_rank, up) & empty;
    for to in Squares(double) {
        let from = to.offset(-2 * up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(normal) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(pawn_attacks(us, from) & enemies & mask) {
            list.push(Move::new(from, to));
        }
    }
    if let Some(ep) = pos.ep_square() {
        for from in Squares(normal & pawn_attacks(them, ep)) {
            let m = Move::en_passant(from, ep);
            if pos.is_legal(m) {
                list.push(m);
            }
        }
    }
    for from in Squares(pos.pieces_ct(us, Knight) & !pinned) {
        for to in Squares(knight_attacks(from) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Bishop)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(bishop_attacks(from, occ) & targets & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Rook)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(rook_attacks(from, occ) & targets & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Queen)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(queen_attacks(from, occ) & targets & mask) {
            list.push(Move::new(from, to));
        }
    }
    for to in Squares(king_attacks(ksq) & targets & !danger) {
        list.push(Move::new(ksq, to));
    }
    for queenside in [false, true] {
        let idx = castling_index(us, queenside);
        if pos.castling_rights() & (1 << idx) == 0 {
            continue;
        }
        let rook = pos.castling_rook(idx).expect("prawo roszady bez wieży");
        if pos.castling_path(idx) & occ != 0 {
            continue;
        }
        let m = Move::castling(ksq, rook);
        if pos.is_legal(m) {
            list.push(m);
        }
    }
}

fn gen_legal_noisy(pos: &Position, us: Color, them: Color, list: &mut MoveList) {
    use PieceType::*;
    let occ = pos.occupied();
    let enemies = pos.pieces_c(them);
    let ksq = pos.king_sq(us);
    let pinned = pos.blockers(us) & pos.pieces_c(us);
    let danger = pos.king_danger();
    let pawns = pos.pieces_ct(us, Pawn);
    let promo_from: Bitboard = if us == Color::White {
        crate::attacks::RANK_7
    } else {
        crate::attacks::RANK_2
    };
    let promoters = pawns & promo_from;
    let normal = pawns & !promo_from;
    let up = us.forward();
    let shift = |bb: Bitboard, d: i8| -> Bitboard { if d > 0 { bb << d } else { bb >> (-d) } };

    // Promocje pchnięciem (ciche) i biciem — traktowane jako ruchy głośne.
    for to in Squares(shift(promoters, up) & !occ) {
        let from = to.offset(-up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            push_promotions(from, to, list);
        }
    }
    for from in Squares(promoters) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(pawn_attacks(us, from) & enemies & mask) {
            push_promotions(from, to, list);
        }
    }
    for from in Squares(normal) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(pawn_attacks(us, from) & enemies & mask) {
            list.push(Move::new(from, to));
        }
    }
    if let Some(ep) = pos.ep_square() {
        for from in Squares(normal & pawn_attacks(them, ep)) {
            let m = Move::en_passant(from, ep);
            if pos.is_legal(m) {
                list.push(m);
            }
        }
    }

    for from in Squares(pos.pieces_ct(us, Knight) & !pinned) {
        for to in Squares(knight_attacks(from) & enemies) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Bishop)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(bishop_attacks(from, occ) & enemies & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Rook)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(rook_attacks(from, occ) & enemies & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Queen)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(queen_attacks(from, occ) & enemies & mask) {
            list.push(Move::new(from, to));
        }
    }
    for to in Squares(king_attacks(ksq) & enemies & !danger) {
        list.push(Move::new(ksq, to));
    }
}

fn gen_legal_quiet(pos: &Position, us: Color, _them: Color, list: &mut MoveList) {
    use PieceType::*;
    let occ = pos.occupied();
    let empty = !occ;
    let ksq = pos.king_sq(us);
    let own = pos.pieces_c(us);
    let pinned = pos.blockers(us) & own;
    let danger = pos.king_danger();
    let pawns = pos.pieces_ct(us, Pawn);
    let promo_from: Bitboard = if us == Color::White {
        crate::attacks::RANK_7
    } else {
        crate::attacks::RANK_2
    };
    let normal = pawns & !promo_from;
    let up = us.forward();
    let shift = |bb: Bitboard, d: i8| -> Bitboard { if d > 0 { bb << d } else { bb >> (-d) } };
    let single = shift(normal, up) & empty;
    for to in Squares(single) {
        let from = to.offset(-up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            list.push(Move::new(from, to));
        }
    }
    let double_rank: Bitboard = if us == Color::White { RANK_3 } else { RANK_6 };
    let double = shift(single & double_rank, up) & empty;
    for to in Squares(double) {
        let from = to.offset(-2 * up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            list.push(Move::new(from, to));
        }
    }

    for from in Squares(pos.pieces_ct(us, Knight) & !pinned) {
        for to in Squares(knight_attacks(from) & empty) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Bishop)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(bishop_attacks(from, occ) & empty & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Rook)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(rook_attacks(from, occ) & empty & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Queen)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(queen_attacks(from, occ) & empty & mask) {
            list.push(Move::new(from, to));
        }
    }
    for to in Squares(king_attacks(ksq) & empty & !danger) {
        list.push(Move::new(ksq, to));
    }
    for queenside in [false, true] {
        let idx = castling_index(us, queenside);
        if pos.castling_rights() & (1 << idx) == 0 {
            continue;
        }
        let rook = pos.castling_rook(idx).expect("prawo roszady bez wieży");
        if pos.castling_path(idx) & occ != 0 {
            continue;
        }
        let m = Move::castling(ksq, rook);
        if pos.is_legal(m) {
            list.push(m);
        }
    }
}

fn gen_legal_evasions(pos: &Position, us: Color, them: Color, list: &mut MoveList) {
    use PieceType::*;
    let occ = pos.occupied();
    let own = pos.pieces_c(us);
    let ksq = pos.king_sq(us);
    let pinned = pos.blockers(us) & own;
    let danger = pos.king_danger();
    let checkers = pos.checkers();
    for to in Squares(king_attacks(ksq) & !own & !danger) {
        list.push(Move::new(ksq, to));
    }
    if more_than_one(checkers) {
        return;
    }
    let checker = lsb(checkers);
    let capture = checker.bb();
    let block = between(ksq, checker);
    let block_empty = block & !occ;
    let up = us.forward();
    let shift = |bb: Bitboard, d: i8| -> Bitboard { if d > 0 { bb << d } else { bb >> (-d) } };
    let pawns = pos.pieces_ct(us, Pawn);
    let promo_from: Bitboard = if us == Color::White {
        crate::attacks::RANK_7
    } else {
        crate::attacks::RANK_2
    };
    let promoters = pawns & promo_from;
    let normal = pawns & !promo_from;

    // Promocje pchnięciem (blokujące), potem bicia promujące szachującej bierki.
    for to in Squares(shift(promoters, up) & block_empty) {
        let from = to.offset(-up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            push_promotions(from, to, list);
        }
    }
    for from in Squares(promoters) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(pawn_attacks(us, from) & capture & mask) {
            push_promotions(from, to, list);
        }
    }
    // Ciche pchnięcia blokujące (pojedyncze i podwójne).
    for to in Squares(shift(normal, up) & block_empty) {
        let from = to.offset(-up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            list.push(Move::new(from, to));
        }
    }
    let double_rank: Bitboard = if us == Color::White { RANK_3 } else { RANK_6 };
    let double = shift(shift(normal, up) & !occ & double_rank, up) & block_empty;
    for to in Squares(double) {
        let from = to.offset(-2 * up);
        if to.bb() & pin_line(ksq, pinned, from) != 0 {
            list.push(Move::new(from, to));
        }
    }
    // Zwykłe bicia szachującej bierki pionami.
    for from in Squares(normal) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(pawn_attacks(us, from) & capture & mask) {
            list.push(Move::new(from, to));
        }
    }
    if let Some(ep) = pos.ep_square() {
        for from in Squares(pawns & pawn_attacks(them, ep)) {
            let m = Move::en_passant(from, ep);
            if pos.is_legal(m) {
                list.push(m);
            }
        }
    }
    let targets = capture | block_empty;
    for from in Squares(pos.pieces_ct(us, Knight) & !pinned) {
        for to in Squares(knight_attacks(from) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Bishop)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(bishop_attacks(from, occ) & targets & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Rook)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(rook_attacks(from, occ) & targets & mask) {
            list.push(Move::new(from, to));
        }
    }
    for from in Squares(pos.pieces_ct(us, Queen)) {
        let mask = pin_line(ksq, pinned, from);
        for to in Squares(queen_attacks(from, occ) & targets & mask) {
            list.push(Move::new(from, to));
        }
    }
}

/// Wszystkie legalne ruchy.
pub fn generate_legal(pos: &Position) -> MoveList {
    let mut list = MoveList::new();
    let gt = if pos.in_check() {
        GenType::Evasions
    } else {
        GenType::All
    };
    generate_legal_moves(pos, gt, &mut list);
    list
}

/// Czy istnieje choć jeden legalny ruch (pat/mat).
pub fn has_legal_move(pos: &Position) -> bool {
    let mut list = MoveList::new();
    let gt = if pos.in_check() {
        GenType::Evasions
    } else {
        GenType::All
    };
    generate_legal_moves(pos, gt, &mut list);
    !list.is_empty()
}

/// Czy `m` jest ruchem pseudolegalnym w tej pozycji (dla ruchów z TT i killerów).
/// Zgodność z generatorem sprawdza test na wszystkich 65 536 kodach ruchu.
pub fn is_pseudo_legal(pos: &Position, m: Move) -> bool {
    use crate::types::MoveKind;
    if !m.is_some() {
        return false;
    }
    // Przy szachu rzadko, a reguły ucieczek są złożone: wersja przez generator.
    if pos.in_check() {
        return is_pseudo_legal_slow(pos, m);
    }
    if m.kind() != MoveKind::Promotion && (m.0 >> 12) & 3 != 0 {
        return false;
    }
    let us = pos.side_to_move();
    let (from, to) = (m.from(), m.to());
    let Some(pc) = pos.piece_on(from) else {
        return false;
    };
    if pc.color != us {
        return false;
    }
    let up = us.forward();
    let occ = pos.occupied();
    let empty = |s: Square| occ & s.bb() == 0;
    let enemy = |s: Square| pos.pieces_c(!us) & s.bb() != 0;
    match m.kind() {
        MoveKind::Castling => {
            if pc.kind != PieceType::King || from.rank() != to.rank() {
                return false;
            }
            let idx = castling_index(us, to.file() < from.file());
            pos.castling_rights() & (1 << idx) != 0
                && pos.castling_rook(idx) == Some(to)
                && pos.castling_path(idx) & occ == 0
        }
        MoveKind::EnPassant => {
            pc.kind == PieceType::Pawn
                && pos.ep_square() == Some(to)
                && pawn_attacks(us, from) & to.bb() != 0
        }
        MoveKind::Promotion => {
            pc.kind == PieceType::Pawn
                && from.relative_rank(us) == 6
                && ((from.0 as i8 + up == to.0 as i8 && empty(to))
                    || (pawn_attacks(us, from) & to.bb() != 0 && enemy(to)))
        }
        MoveKind::Normal => {
            if pos.pieces_c(us) & to.bb() != 0 {
                return false;
            }
            if pc.kind == PieceType::Pawn {
                if to.relative_rank(us) == 7 {
                    return false;
                }
                let single = from.0 as i8 + up == to.0 as i8 && empty(to);
                let double = from.relative_rank(us) == 1
                    && from.0 as i8 + 2 * up == to.0 as i8
                    && empty(to)
                    && empty(from.offset(up));
                let capture = pawn_attacks(us, from) & to.bb() != 0 && enemy(to);
                single || double || capture
            } else {
                attacks(pc.kind, from, occ) & to.bb() != 0
            }
        }
    }
}

/// Wersja wzorcowa przez generator (do testów i do pozycji z szachem).
pub fn is_pseudo_legal_slow(pos: &Position, m: Move) -> bool {
    if !m.is_some() {
        return false;
    }
    let mut list = MoveList::new();
    let gt = if pos.in_check() {
        GenType::Evasions
    } else {
        GenType::All
    };
    generate(pos, gt, &mut list);
    list.contains(m)
}

/// Pole, na które trafia król przy roszadzie (dla notacji standardowej).
pub fn castling_king_target(pos: &Position, m: Move) -> Square {
    let queenside = m.to().file() < m.from().file();
    crate::position::castling_targets(pos.side_to_move(), queenside).0
}
