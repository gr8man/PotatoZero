//! Pozycja: plansza, stos stanów, wykonywanie i cofanie ruchów, legalność, szachy,
//! powtórzenia i remisy.
//!
//! Zasady wynikające z błędów chess_v2 (PLAN.md 1C):
//! - powtórzenie: 2. wystąpienie wewnątrz drzewa = remis, sprzed korzenia dopiero 3. (`is_repetition`),
//! - ruch zerowy NIE zmienia licznika 50 ruchów i przerywa okno powtórzeń (`plies_from_null = 0`),
//! - pole bicia w przelocie jest ustawiane tylko, gdy pion przeciwnika może tam bić.

use crate::attacks::{
    Squares, aligned, attacks, between, bishop_attacks, bishop_pseudo_attacks, king_attacks,
    knight_attacks, lsb, more_than_one, pawn_attacks, pawn_attacks_bb, rook_attacks,
    rook_pseudo_attacks,
};
use crate::types::{Bitboard, Color, Move, MoveKind, Piece, PieceType, Square};
use crate::zobrist::{KEYS, piece_key};
use std::mem::MaybeUninit;

/// Prawa roszady: bit `kolor * 2 + strona` (strona 0 = królewska, 1 = hetmańska).
pub const WHITE_OO: u8 = 1;
pub const WHITE_OOO: u8 = 2;
pub const BLACK_OO: u8 = 4;
pub const BLACK_OOO: u8 = 8;

/// Indeks prawa roszady (0..4).
#[inline]
pub const fn castling_index(c: Color, queenside: bool) -> usize {
    c.idx() * 2 + queenside as usize
}

/// Stan zapisywany przy każdym ruchu (stos jak `StateInfo` w Stockfishu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateInfo {
    pub key: u64,
    /// Tylko piony obu kolorów.
    pub pawn_key: u64,
    /// Figury (z królem) bez pionów, osobno dla każdego koloru.
    pub non_pawn_key: [u64; 2],
    pub castling: u8,
    pub ep: Option<Square>,
    pub rule50: u16,
    pub plies_from_null: u16,
    pub captured: Option<Piece>,
    pub checkers: Bitboard,
    /// Czy `CheckInfo` dla tego stanu zostało już policzone.
    pub check_info_ready: bool,
    /// 0: brak; > 0: odległość do poprzedniego wystąpienia; < 0: to już trzecie wystąpienie.
    pub repetition: i32,
    pub last_move: Move,
    /// Wartość `game_ply` sprzed ruchu, który utworzył ten stan (przywracana w `undo_move`).
    pub prev_game_ply: u32,
}

impl StateInfo {
    const EMPTY: StateInfo = StateInfo {
        key: 0,
        pawn_key: 0,
        non_pawn_key: [0; 2],
        castling: 0,
        ep: None,
        rule50: 0,
        plies_from_null: 0,
        captured: None,
        checkers: 0,
        check_info_ready: false,
        repetition: 0,
        last_move: Move::NONE,
        prev_game_ply: 0,
    };
}

/// Zimne dane wyliczane leniwie (`blockers`, `pinners`, `check_squares`). Trzymane na
/// osobnym stosie, żeby `do_move` nie kopiował i nie zerował ~80 B przy każdym ruchu;
/// slot jest inicjalizowany dopiero w `compute_check_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckInfo {
    /// Bierki (obu kolorów) zasłaniające króla koloru `c` przed figurą dalekosiężną.
    pub blockers: [Bitboard; 2],
    /// Figury przeciwnika wiążące bierki przy królu koloru `c`.
    pub pinners: [Bitboard; 2],
    /// Pola, z których figura danego typu strony na ruchu szachuje króla przeciwnika.
    pub check_squares: [Bitboard; 6],
}

/// Stos `CheckInfo` z niezainicjalizowanymi slotami: push/pop tylko zmienia długość,
/// a wartości są zapisywane przy pierwszym `compute_check_info` dla danego stanu.
struct CheckStack {
    slots: Vec<MaybeUninit<CheckInfo>>,
}

#[allow(unsafe_code)]
impl CheckStack {
    fn with_len(len: usize) -> CheckStack {
        let mut stack = CheckStack {
            slots: Vec::with_capacity(len.max(64)),
        };
        unsafe {
            stack.slots.set_len(len);
        }
        stack
    }

    #[inline]
    fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn reserve(&mut self, extra: usize) {
        self.slots.reserve(extra);
    }

    #[inline]
    fn push_uninit(&mut self) {
        let n = self.slots.len();
        if n == self.slots.capacity() {
            self.slots.reserve(1);
        }
        // SAFETY: `MaybeUninit<CheckInfo>` nie wymaga inicjalizacji; wartość zostanie
        // zapisana przez `write_last` przed ustawieniem `check_info_ready`.
        unsafe {
            self.slots.set_len(n + 1);
        }
    }

    #[inline]
    fn pop(&mut self) {
        let n = self.slots.len();
        debug_assert!(n > 0);
        // SAFETY: `MaybeUninit<CheckInfo>` nie ma destruktora; zwalniamy tylko slot.
        unsafe {
            self.slots.set_len(n - 1);
        }
    }

    #[inline]
    fn write_last(&mut self, info: CheckInfo) {
        let n = self.slots.len();
        debug_assert!(n > 0);
        self.slots[n - 1].write(info);
    }

    /// # Safety
    /// Slot `idx` musi być wcześniej zainicjalizowany przez `write_last`.
    #[inline]
    fn get_unchecked(&self, idx: usize) -> &CheckInfo {
        debug_assert!(idx < self.slots.len());
        // SAFETY: wołane wyłącznie, gdy odpowiadający `StateInfo::check_info_ready`.
        unsafe { self.slots[idx].assume_init_ref() }
    }

    fn copy_into(&self, ready: impl Fn(usize) -> bool) -> CheckStack {
        let mut out = CheckStack {
            slots: Vec::with_capacity(self.slots.len()),
        };
        for i in 0..self.slots.len() {
            if ready(i) {
                out.slots.push(MaybeUninit::new(*self.get_unchecked(i)));
            } else {
                out.slots.push(MaybeUninit::uninit());
            }
        }
        out
    }
}

impl PartialEq for CheckStack {
    fn eq(&self, other: &Self) -> bool {
        // Zawartość to cache wyliczany z pozycji; równość pozycji porównuje gorące stany
        // oraz (w testach) `check_info()` po `ensure_check_info`.
        self.len() == other.len()
    }
}
impl Eq for CheckStack {}

#[derive(PartialEq, Eq)]
pub struct Position {
    board: [Option<Piece>; 64],
    by_type: [Bitboard; 6],
    by_color: [Bitboard; 2],
    stm: Color,
    game_ply: u32,
    states: Vec<StateInfo>,
    /// Zimne dane kontrolne per stan (ten sam indeks co `states`).
    checks: CheckStack,
    /// Klucze stanów (`keys[i] == states[i].key`) w zwartej tablicy: pętla powtórzeń
    /// czyta 8 bajtów na stan zamiast całego `StateInfo`.
    keys: Vec<u64>,
    castling_rook: [Option<Square>; 4],
    castling_mask: [u8; 64],
    castling_path: [Bitboard; 4],
    /// Notacja roszad: `true` = król bierze wieżę (Chess960), `false` = król na g/c.
    pub chess960: bool,
}

impl Clone for Position {
    fn clone(&self) -> Position {
        let states = self.states.clone();
        let checks = self
            .checks
            .copy_into(|i| states.get(i).is_some_and(|st| st.check_info_ready));
        Position {
            board: self.board,
            by_type: self.by_type,
            by_color: self.by_color,
            stm: self.stm,
            game_ply: self.game_ply,
            states,
            checks,
            keys: self.keys.clone(),
            castling_rook: self.castling_rook,
            castling_mask: self.castling_mask,
            castling_path: self.castling_path,
            chess960: self.chess960,
        }
    }
}

impl std::fmt::Debug for Position {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Position({})", self.to_fen())
    }
}

impl Position {
    pub(crate) fn empty() -> Position {
        Position {
            board: [None; 64],
            by_type: [0; 6],
            by_color: [0; 2],
            stm: Color::White,
            game_ply: 0,
            states: vec![StateInfo::EMPTY],
            checks: CheckStack::with_len(1),
            keys: vec![0],
            castling_rook: [None; 4],
            castling_mask: [0; 64],
            castling_path: [0; 4],
            chess960: false,
        }
    }

    // ---------- dostęp ----------

    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.stm
    }

    /// Rezerwuje miejsce na stosie stanów na co najmniej `plies` kolejnych półruchów.
    /// Nie zmienia pozycji; zapobiega reallokacjom `states`/`keys` w drzewie wyszukiwania.
    pub fn reserve_plies(&mut self, plies: usize) {
        let need = self.states.len() + plies;
        if self.states.capacity() < need {
            self.states.reserve(plies);
        }
        if self.keys.capacity() < need {
            self.keys.reserve(plies);
        }
        self.checks.reserve(plies);
    }

    #[inline]
    pub fn state(&self) -> &StateInfo {
        self.states
            .last()
            .expect("stos stanów nigdy nie jest pusty")
    }

    #[inline]
    fn state_mut(&mut self) -> &mut StateInfo {
        self.states
            .last_mut()
            .expect("stos stanów nigdy nie jest pusty")
    }

    /// Stan sprzed `n` półruchów (0 = bieżący).
    #[inline]
    fn state_back(&self, n: usize) -> &StateInfo {
        &self.states[self.states.len() - 1 - n]
    }

    #[inline]
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    #[inline]
    pub fn pieces_c(&self, c: Color) -> Bitboard {
        self.by_color[c.idx()]
    }

    #[inline]
    pub fn pieces_t(&self, pt: PieceType) -> Bitboard {
        self.by_type[pt.idx()]
    }

    #[inline]
    pub fn pieces_ct(&self, c: Color, pt: PieceType) -> Bitboard {
        self.by_type[pt.idx()] & self.by_color[c.idx()]
    }

    #[inline]
    pub fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.board[sq.idx()]
    }

    #[inline]
    pub fn king_sq(&self, c: Color) -> Square {
        lsb(self.pieces_ct(c, PieceType::King))
    }

    #[inline]
    pub fn key(&self) -> u64 {
        self.state().key
    }

    #[inline]
    pub fn checkers(&self) -> Bitboard {
        self.state().checkers
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.state().checkers != 0
    }

    #[inline]
    pub fn check_info_ready(&self) -> bool {
        self.state().check_info_ready
    }

    /// Zimne dane kontrolne bieżącego stanu (ważne po `ensure_check_info`).
    #[inline]
    pub fn check_info(&self) -> &CheckInfo {
        debug_assert!(
            self.state().check_info_ready,
            "check_info bez ensure_check_info"
        );
        self.checks.get_unchecked(self.checks.len() - 1)
    }

    #[inline]
    pub fn rule50(&self) -> u16 {
        self.state().rule50
    }

    #[inline]
    pub fn ep_square(&self) -> Option<Square> {
        self.state().ep
    }

    #[inline]
    pub fn castling_rights(&self) -> u8 {
        self.state().castling
    }

    #[inline]
    pub fn game_ply(&self) -> u32 {
        self.game_ply
    }

    #[inline]
    pub fn fullmove(&self) -> u32 {
        self.game_ply / 2 + 1
    }

    /// Wieża uprawniona do roszady (`idx` z `castling_index`).
    #[inline]
    pub fn castling_rook(&self, idx: usize) -> Option<Square> {
        self.castling_rook[idx]
    }

    /// Pola, które muszą być puste dla roszady `idx`.
    #[inline]
    pub fn castling_path(&self, idx: usize) -> Bitboard {
        self.castling_path[idx]
    }

    #[inline]
    pub fn captured(&self) -> Option<Piece> {
        self.state().captured
    }

    #[inline]
    pub fn blockers(&self, c: Color) -> Bitboard {
        debug_assert!(
            self.state().check_info_ready,
            "blockers bez ensure_check_info"
        );
        self.check_info().blockers[c.idx()]
    }

    #[inline]
    pub fn pinners(&self, c: Color) -> Bitboard {
        debug_assert!(
            self.state().check_info_ready,
            "pinners bez ensure_check_info"
        );
        self.check_info().pinners[c.idx()]
    }

    #[inline]
    pub fn non_pawn_material_count(&self, c: Color) -> u32 {
        (self.pieces_c(c) & !self.pieces_t(PieceType::Pawn) & !self.pieces_t(PieceType::King))
            .count_ones()
    }

    // ---------- ataki ----------

    /// Wszystkie bierki (obu kolorów) atakujące `sq` przy zajętości `occ`.
    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        use PieceType::*;
        (pawn_attacks(Color::White, sq) & self.pieces_ct(Color::Black, Pawn))
            | (pawn_attacks(Color::Black, sq) & self.pieces_ct(Color::White, Pawn))
            | (knight_attacks(sq) & self.pieces_t(Knight))
            | (bishop_attacks(sq, occ) & (self.pieces_t(Bishop) | self.pieces_t(Queen)))
            | (rook_attacks(sq, occ) & (self.pieces_t(Rook) | self.pieces_t(Queen)))
            | (king_attacks(sq) & self.pieces_t(King))
    }

    #[inline]
    pub fn is_attacked_by(&self, sq: Square, c: Color, occ: Bitboard) -> bool {
        use PieceType::*;
        let them = self.pieces_c(c);
        if (pawn_attacks(!c, sq) & self.pieces_t(Pawn)
            | knight_attacks(sq) & self.pieces_t(Knight)
            | king_attacks(sq) & self.pieces_t(King))
            & them
            != 0
        {
            return true;
        }
        let bq = (self.pieces_t(Bishop) | self.pieces_t(Queen)) & them;
        if bq != 0 && bishop_attacks(sq, occ) & bq != 0 {
            return true;
        }
        let rq = (self.pieces_t(Rook) | self.pieces_t(Queen)) & them;
        rq != 0 && rook_attacks(sq, occ) & rq != 0
    }

    // ---------- modyfikacja planszy ----------

    pub(crate) fn put_piece(&mut self, p: Piece, sq: Square) {
        debug_assert!(self.board[sq.idx()].is_none());
        self.board[sq.idx()] = Some(p);
        self.by_type[p.kind.idx()] |= sq.bb();
        self.by_color[p.color.idx()] |= sq.bb();
    }

    fn remove_piece(&mut self, sq: Square) -> Piece {
        let p = self.board[sq.idx()].take().expect("brak bierki do zdjęcia");
        self.by_type[p.kind.idx()] ^= sq.bb();
        self.by_color[p.color.idx()] ^= sq.bb();
        p
    }

    #[inline]
    fn move_piece(&mut self, from: Square, to: Square) {
        let p = self.board[from.idx()]
            .take()
            .expect("brak bierki do ruszenia");
        debug_assert!(self.board[to.idx()].is_none());
        self.board[to.idx()] = Some(p);
        let bb = from.bb() ^ to.bb();
        self.by_type[p.kind.idx()] ^= bb;
        self.by_color[p.color.idx()] ^= bb;
    }

    pub(crate) fn set_side_to_move(&mut self, c: Color) {
        self.stm = c;
    }

    pub(crate) fn set_game_ply(&mut self, ply: u32) {
        self.game_ply = ply;
    }

    pub(crate) fn set_rule50(&mut self, r: u16) {
        self.state_mut().rule50 = r;
    }

    pub(crate) fn set_ep(&mut self, ep: Option<Square>) {
        self.state_mut().ep = ep;
    }

    /// Dodaje prawo roszady dla wieży na `rook` (król musi stać na swojej pierwszej linii).
    pub(crate) fn add_castling_right(&mut self, c: Color, rook: Square) {
        let king = self.king_sq(c);
        let queenside = rook.file() < king.file();
        let idx = castling_index(c, queenside);
        let bit = 1u8 << idx;
        self.state_mut().castling |= bit;
        self.castling_mask[king.idx()] |= bit;
        self.castling_mask[rook.idx()] |= bit;
        self.castling_rook[idx] = Some(rook);
        let (kto, rto) = castling_targets(c, queenside);
        self.castling_path[idx] = (between(rook, rto) | rto.bb() | between(king, kto) | kto.bb())
            & !(king.bb() | rook.bb());
    }

    /// Przelicza klucze, szachy i związania od zera (po wczytaniu FEN).
    pub(crate) fn finish_setup(&mut self) {
        let mut st = *self.state();
        st.key = 0;
        st.pawn_key = 0;
        st.non_pawn_key = [0; 2];
        for sq in Squares(self.occupied()) {
            xor_piece(&mut st, self.board[sq.idx()].unwrap(), sq);
        }
        if self.stm == Color::Black {
            st.key ^= KEYS.side;
        }
        st.key ^= KEYS.castling[st.castling as usize];
        if let Some(ep) = st.ep {
            st.key ^= KEYS.ep_file[ep.file() as usize];
        }
        *self.state_mut() = st;
        *self
            .keys
            .last_mut()
            .expect("stos kluczy nigdy nie jest pusty") = st.key;
        self.update_checkers(true);
        self.compute_check_info();
    }

    /// Wylicza `checkers` bieżącej strony; `maybe_check == false` gwarantuje brak szacha.
    #[inline]
    fn update_checkers(&mut self, maybe_check: bool) {
        let us = self.stm;
        let them = !us;
        let occ = self.occupied();
        let checkers = if maybe_check {
            self.attackers_to(self.king_sq(us), occ) & self.pieces_c(them)
        } else {
            0
        };
        debug_assert_eq!(
            checkers,
            self.attackers_to(self.king_sq(us), occ) & self.pieces_c(them),
            "pominięte liczenie szachujących przy ruchu dającym szach"
        );
        self.state_mut().checkers = checkers;
    }

    #[inline]
    fn compute_check_squares(&self, them: Color, occ: Bitboard) -> [Bitboard; 6] {
        use PieceType::*;
        let ksq = self.king_sq(them);
        let mut cs = [0; 6];
        cs[Pawn.idx()] = pawn_attacks(them, ksq);
        cs[Knight.idx()] = knight_attacks(ksq);
        cs[Bishop.idx()] = bishop_attacks(ksq, occ);
        cs[Rook.idx()] = rook_attacks(ksq, occ);
        cs[Queen.idx()] = cs[Bishop.idx()] | cs[Rook.idx()];
        cs
    }

    /// Wszystkie pola atakowane przez bierki koloru `c` przy zajętości `occ`.
    pub(crate) fn attack_map(&self, c: Color, occ: Bitboard) -> Bitboard {
        use PieceType::*;
        let pieces = self.pieces_c(c);
        let mut attacks = pawn_attacks_bb(c, pieces & self.pieces_t(Pawn));
        for sq in Squares(pieces & self.pieces_t(Knight)) {
            attacks |= knight_attacks(sq);
        }
        for sq in Squares(pieces & (self.pieces_t(Bishop) | self.pieces_t(Queen))) {
            attacks |= bishop_attacks(sq, occ);
        }
        for sq in Squares(pieces & (self.pieces_t(Rook) | self.pieces_t(Queen))) {
            attacks |= rook_attacks(sq, occ);
        }
        attacks |= king_attacks(self.king_sq(c));
        attacks
    }

    /// Pola atakowane przez przeciwnika z pominięciem własnego króla (x-ray dla ruchów króla).
    /// Liczone na żądanie (generator legalny), poza gorącym `CheckInfo` wyszukiwania.
    pub(crate) fn king_danger(&self) -> Bitboard {
        let occ = self.occupied() ^ self.pieces_ct(self.stm, PieceType::King);
        self.attack_map(!self.stm, occ)
    }

    /// Związania (`blockers`/`pinners`) oraz pola szachów (`check_squares`) dla bieżącego stanu.
    fn compute_check_info(&mut self) {
        use PieceType::*;
        let occ = self.occupied();
        let rq = self.pieces_t(Rook) | self.pieces_t(Queen);
        let bq = self.pieces_t(Bishop) | self.pieces_t(Queen);
        let (bw, pw) = self.slider_blockers(Color::White, occ, rq, bq);
        let (bb, pb) = self.slider_blockers(Color::Black, occ, rq, bq);
        let cs = self.compute_check_squares(!self.stm, occ);
        self.checks.write_last(CheckInfo {
            blockers: [bw, bb],
            pinners: [pw, pb],
            check_squares: cs,
        });
        self.state_mut().check_info_ready = true;
    }

    /// Leniwie dopełnia `blockers`, `pinners` i `check_squares`, jeśli ruch był wykonany przez `do_move_lazy`.
    #[inline]
    pub fn ensure_check_info(&mut self) {
        if !self.state().check_info_ready {
            self.compute_check_info();
        }
    }

    /// (bierki zasłaniające króla `c`, figury przeciwnika wiążące je).
    #[inline]
    fn slider_blockers(
        &self,
        c: Color,
        occupied: Bitboard,
        rq: Bitboard,
        bq: Bitboard,
    ) -> (Bitboard, Bitboard) {
        let ksq = self.king_sq(c);
        let them = !c;
        let snipers = ((rook_pseudo_attacks(ksq) & rq) | (bishop_pseudo_attacks(ksq) & bq))
            & self.pieces_c(them);
        let occ = occupied ^ snipers;
        let (mut blockers, mut pinners) = (0, 0);
        for s in Squares(snipers) {
            let b = between(s, ksq) & occ;
            if b != 0 && !more_than_one(b) {
                blockers |= b;
                if b & self.pieces_c(c) != 0 {
                    pinners |= s.bb();
                }
            }
        }
        (blockers, pinners)
    }

    // ---------- ruchy ----------

    /// Wykonuje ruch pseudolegalny, który przeszedł `is_legal`.
    pub fn do_move(&mut self, m: Move) {
        self.do_move_inner(m, None, true);
    }

    /// Leniwie wykonuje ruch: aktualizuje `checkers`, lecz odracza `slider_blockers` i `check_squares`
    /// do momentu wywołania `ensure_check_info()`.
    #[inline]
    pub fn do_move_lazy(&mut self, m: Move, gives_check: Option<bool>) {
        self.do_move_inner(m, gives_check, false);
    }

    #[inline]
    fn do_move_inner(&mut self, m: Move, gives_check: Option<bool>, eager_check_info: bool) {
        let us = self.stm;
        let them = !us;
        let from = m.from();
        let to = m.to();
        let prev = self.state();
        let piece = self.piece_on(from).expect("brak bierki na polu startowym");
        debug_assert_eq!(piece.color, us);
        // Jak w `gives_check`: zwykły ruch szachuje tylko wprost (pole szachu dla tej
        // figury) albo odsłonięciem (bierka zasłaniała króla przeciwnika). Ruch króla
        // liczony zawsze w pełni (nielegalny ruch obok wrogiego króla „szachuje” królem).
        let maybe_check = match gives_check {
            Some(gc) => gc,
            None => {
                debug_assert!(
                    prev.check_info_ready,
                    "do_move bez check_info i bez gives_check"
                );
                let ci = self.check_info();
                m.kind() != MoveKind::Normal
                    || piece.kind == PieceType::King
                    || ci.check_squares[piece.kind.idx()] & to.bb() != 0
                    || ci.blockers[them.idx()] & from.bb() != 0
            }
        };

        let mut st = StateInfo {
            key: prev.key,
            pawn_key: prev.pawn_key,
            non_pawn_key: prev.non_pawn_key,
            castling: prev.castling,
            ep: None,
            rule50: prev.rule50.saturating_add(1),
            plies_from_null: prev.plies_from_null.saturating_add(1),
            captured: None,
            checkers: 0,
            check_info_ready: false,
            repetition: 0,
            last_move: m,
            prev_game_ply: self.game_ply,
        };
        if let Some(ep) = prev.ep {
            st.key ^= KEYS.ep_file[ep.file() as usize];
        }

        if m.kind() == MoveKind::Castling {
            let queenside = to.file() < from.file();
            let (kto, rto) = castling_targets(us, queenside);
            let rook = Piece::new(us, PieceType::Rook);
            self.remove_piece(from);
            self.remove_piece(to);
            self.put_piece(piece, kto);
            self.put_piece(rook, rto);
            xor_piece(&mut st, piece, from);
            xor_piece(&mut st, piece, kto);
            xor_piece(&mut st, rook, to);
            xor_piece(&mut st, rook, rto);
        } else {
            let cap_sq = if m.kind() == MoveKind::EnPassant {
                to.offset(-us.forward())
            } else {
                to
            };
            if let Some(cap) = self.piece_on(cap_sq) {
                debug_assert!(cap.color == them && cap.kind != PieceType::King);
                self.remove_piece(cap_sq);
                xor_piece(&mut st, cap, cap_sq);
                st.captured = Some(cap);
                st.rule50 = 0;
            }
            self.move_piece(from, to);
            xor_piece(&mut st, piece, from);
            xor_piece(&mut st, piece, to);
            if piece.kind == PieceType::Pawn {
                st.rule50 = 0;
                if m.kind() == MoveKind::Promotion {
                    let promo = Piece::new(us, m.promo());
                    self.remove_piece(to);
                    self.put_piece(promo, to);
                    xor_piece(&mut st, piece, to);
                    xor_piece(&mut st, promo, to);
                } else if to.0 ^ from.0 == 16 {
                    let ep = from.offset(us.forward());
                    if pawn_attacks(us, ep) & self.pieces_ct(them, PieceType::Pawn) != 0 {
                        st.ep = Some(ep);
                        st.key ^= KEYS.ep_file[ep.file() as usize];
                    }
                }
            }
        }

        let removed = self.castling_mask[from.idx()] | self.castling_mask[to.idx()];
        if st.castling & removed != 0 {
            st.key ^= KEYS.castling[st.castling as usize];
            st.castling &= !removed;
            st.key ^= KEYS.castling[st.castling as usize];
        }

        st.key ^= KEYS.side;
        self.stm = them;
        self.game_ply = self.game_ply.saturating_add(1);
        self.states.push(st);
        self.checks.push_uninit();
        self.keys.push(st.key);
        self.update_checkers(maybe_check);
        if eager_check_info {
            self.compute_check_info();
        }
        self.update_repetition();
    }

    /// Cofa ruch `m` (musi być ostatnim wykonanym ruchem).
    pub fn undo_move(&mut self, m: Move) {
        let st = self.states.pop().expect("brak ruchu do cofnięcia");
        self.checks.pop();
        self.keys.pop();
        debug_assert_eq!(st.last_move, m);
        self.stm = !self.stm;
        self.game_ply = st.prev_game_ply;
        let us = self.stm;
        let from = m.from();
        let to = m.to();
        match m.kind() {
            MoveKind::Castling => {
                let queenside = to.file() < from.file();
                let (kto, rto) = castling_targets(us, queenside);
                let king = self.remove_piece(kto);
                let rook = self.remove_piece(rto);
                self.put_piece(king, from);
                self.put_piece(rook, to);
            }
            kind => {
                if kind == MoveKind::Promotion {
                    self.remove_piece(to);
                    self.put_piece(Piece::new(us, PieceType::Pawn), to);
                }
                self.move_piece(to, from);
                if let Some(cap) = st.captured {
                    let cap_sq = if kind == MoveKind::EnPassant {
                        to.offset(-us.forward())
                    } else {
                        to
                    };
                    self.put_piece(cap, cap_sq);
                }
            }
        }
    }

    /// Ruch zerowy. Nie wolno go wykonać przy szachu.
    pub fn do_null_move(&mut self) {
        self.do_null_move_inner(true);
    }

    /// Leniwy ruch zerowy: odracza `check_squares`/`blockers` aż do `ensure_check_info()`.
    #[inline]
    pub fn do_null_move_lazy(&mut self) {
        self.do_null_move_inner(false);
    }

    #[inline]
    fn do_null_move_inner(&mut self, eager_check_info: bool) {
        debug_assert!(!self.in_check());
        let mut st = *self.state();
        let prev_ready = st.check_info_ready;
        let prev_ci = prev_ready.then(|| *self.check_info());
        if let Some(ep) = st.ep.take() {
            st.key ^= KEYS.ep_file[ep.file() as usize];
        }
        st.key ^= KEYS.side;
        // Licznik 50 ruchów bez zmian (lekcja z chess_v2); okno powtórzeń zaczyna się od nowa.
        st.plies_from_null = 0;
        st.captured = None;
        // Bez szacha przed ruchem zerowym przeciwnik też nie może być szachowany.
        st.checkers = 0;
        st.check_info_ready = false;
        st.repetition = 0;
        st.last_move = Move::NULL;
        self.stm = !self.stm;
        self.states.push(st);
        self.checks.push_uninit();
        self.keys.push(st.key);
        if eager_check_info {
            if let Some(prev_ci) = prev_ci {
                let cs = self.compute_check_squares(!self.stm, self.occupied());
                self.checks.write_last(CheckInfo {
                    blockers: prev_ci.blockers,
                    pinners: prev_ci.pinners,
                    check_squares: cs,
                });
                self.state_mut().check_info_ready = true;
            } else {
                self.compute_check_info();
            }
        }
    }

    pub fn undo_null_move(&mut self) {
        let st = self.states.pop().expect("brak ruchu zerowego do cofnięcia");
        self.checks.pop();
        self.keys.pop();
        debug_assert_eq!(st.last_move, Move::NULL);
        self.stm = !self.stm;
    }

    fn update_repetition(&mut self) {
        let st = self.state();
        let n = self.keys.len();
        let end = (st.rule50.min(st.plies_from_null) as usize).min(n - 1);
        let key = st.key;
        let mut rep = 0;
        if end >= 4 {
            // keys[last - i] dla i = 4, 6, ..., end: od najbliższego wstecz (bez narzutu iteratora).
            let last = n - 1;
            let mut i = 4usize;
            while i <= end {
                if self.keys[last - i] == key {
                    rep = if self.state_back(i).repetition != 0 {
                        -(i as i32)
                    } else {
                        i as i32
                    };
                    break;
                }
                i += 2;
            }
        }
        self.state_mut().repetition = rep;
    }

    /// Powtórzenie liczone jako remis w przeszukiwaniu na odległości `ply` od korzenia:
    /// poprzednie wystąpienie wewnątrz drzewa (2. raz) albo trzecie wystąpienie w partii.
    #[inline]
    pub fn is_repetition(&self, ply: usize) -> bool {
        let r = self.state().repetition;
        r != 0 && r < ply as i32
    }

    /// Remis według reguły 50 ruchów (mat w ostatnim ruchu ma pierwszeństwo) lub powtórzenia.
    pub fn is_draw(&self, ply: usize) -> bool {
        if self.rule50() >= 100 && (!self.in_check() || crate::movegen::has_legal_move(self)) {
            return true;
        }
        self.is_repetition(ply)
    }

    /// Materiał niewystarczający do mata: K-K, K+S-K, K+G-K, K+GG-K (gońce na polach
    /// tego samego koloru).
    pub fn is_insufficient_material(&self) -> bool {
        use PieceType::*;
        if self.pieces_t(Pawn) | self.pieces_t(Rook) | self.pieces_t(Queen) != 0 {
            return false;
        }
        let knights = self.pieces_t(Knight);
        let bishops = self.pieces_t(Bishop);
        if (knights | bishops).count_ones() <= 1 {
            return true;
        }
        if knights != 0 {
            return false;
        }
        // Wyłącznie gońce: mat możliwy tylko, gdy stoją na polach obu kolorów.
        const DARK_SQUARES: Bitboard = 0xAA55_AA55_AA55_AA55;
        let on_dark = bishops & DARK_SQUARES;
        on_dark == 0 || on_dark == bishops
    }

    // ---------- legalność ----------

    /// Czy ruch pseudolegalny nie zostawia własnego króla w szachu.
    #[inline]
    pub fn is_legal(&self, m: Move) -> bool {
        debug_assert!(
            self.state().check_info_ready,
            "is_legal bez ensure_check_info"
        );
        // Najczęstszy przypadek bez wywołania: zwykły ruch nie-królem, bierka niezwiązana,
        // a król nie jest w szachu.
        let from = m.from().bb();
        if m.kind() == MoveKind::Normal
            && (self.blockers(self.stm) | self.pieces_t(PieceType::King)) & from == 0
            && self.checkers() == 0
        {
            return true;
        }
        self.is_legal_slow(m)
    }

    #[inline(never)]
    fn is_legal_slow(&self, m: Move) -> bool {
        let us = self.stm;
        let them = !us;
        let from = m.from();
        let to = m.to();
        let ksq = self.king_sq(us);
        match m.kind() {
            MoveKind::EnPassant => {
                let cap = to.offset(-us.forward());
                let occ = (self.occupied() ^ from.bb() ^ cap.bb()) | to.bb();
                // Zbijany pion jest usunięty z `occ`, więc filtr `& occ` go wyklucza.
                self.attackers_to(ksq, occ) & self.pieces_c(them) & occ == 0
            }
            MoveKind::Castling => {
                let queenside = to.file() < from.file();
                let (kto, _) = castling_targets(us, queenside);
                // Roszada jest niedozwolona, gdy król jest biły na polu startowym.
                if self.is_attacked_by(from, them, self.occupied()) {
                    return false;
                }
                // Pola, przez które przechodzi król (z polem docelowym), nie mogą być atakowane.
                for s in Squares(between(from, kto) | kto.bb()) {
                    if self.is_attacked_by(s, them, self.occupied()) {
                        return false;
                    }
                }
                // Chess960: wieża mogła zasłaniać pole docelowe króla przed figurą dalekosiężną.
                self.blockers(us) & to.bb() == 0
            }
            _ if from == ksq => {
                self.attackers_to(to, self.occupied() ^ from.bb()) & self.pieces_c(them) == 0
            }
            _ => {
                if self.blockers(us) & from.bb() != 0 && !aligned(from, to, ksq) {
                    return false;
                }
                if self.checkers() == 0 {
                    return true;
                }
                // Ruch musi rozwiązać szach: zbić jedyną szachującą bierkę albo
                // zasłonić linię między królem a szachującym.
                if more_than_one(self.checkers()) {
                    return false;
                }
                let checker = lsb(self.checkers());
                to == checker || (between(ksq, checker) & to.bb() != 0)
            }
        }
    }

    /// Czy ruch (pseudolegalny) daje szach.
    #[inline]
    pub fn gives_check(&self, m: Move) -> bool {
        debug_assert!(
            self.state().check_info_ready,
            "gives_check bez ensure_check_info"
        );
        if m.kind() == MoveKind::Normal {
            // Zwykły ruch: szach wprost z pola docelowego albo odsłonięty.
            let (from, to) = (m.from(), m.to());
            let pt = self.piece_on(from).expect("brak bierki").kind;
            let ci = self.check_info();
            return ci.check_squares[pt.idx()] & to.bb() != 0
                || (ci.blockers[(!self.stm).idx()] & from.bb() != 0
                    && !aligned(from, to, self.king_sq(!self.stm)));
        }
        self.gives_check_slow(m)
    }

    #[inline(never)]
    fn gives_check_slow(&self, m: Move) -> bool {
        use PieceType::*;
        let us = self.stm;
        let them = !us;
        let from = m.from();
        let to = m.to();
        let eksq = self.king_sq(them);
        let pt = self.piece_on(from).expect("brak bierki").kind;
        if m.kind() == MoveKind::Castling {
            let queenside = to.file() < from.file();
            let (kto, rto) = castling_targets(us, queenside);
            let occ = (self.occupied() ^ from.bb() ^ to.bb()) | kto.bb() | rto.bb();
            let rq = (self.pieces_ct(us, Rook) ^ to.bb() | rto.bb()) | self.pieces_ct(us, Queen);
            let bq = self.pieces_ct(us, Bishop) | self.pieces_ct(us, Queen);
            return rook_attacks(eksq, occ) & rq != 0 || bishop_attacks(eksq, occ) & bq != 0;
        }
        if self.check_info().check_squares[pt.idx()] & to.bb() != 0
            && m.kind() != MoveKind::Promotion
        {
            return true;
        }
        if self.blockers(them) & from.bb() != 0 && !aligned(from, to, eksq) {
            return true;
        }
        match m.kind() {
            MoveKind::Normal | MoveKind::Castling => false,
            MoveKind::Promotion => {
                attacks(m.promo(), to, self.occupied() ^ from.bb()) & eksq.bb() != 0
            }
            MoveKind::EnPassant => {
                let cap = to.offset(-us.forward());
                let occ = (self.occupied() ^ from.bb() ^ cap.bb()) | to.bb();
                rook_attacks(eksq, occ) & (self.pieces_ct(us, Rook) | self.pieces_ct(us, Queen))
                    != 0
                    || bishop_attacks(eksq, occ)
                        & (self.pieces_ct(us, Bishop) | self.pieces_ct(us, Queen))
                        != 0
            }
        }
    }

    /// Wykrycie zbliżającego się powtórzenia (algorytm cuckoo, jak `upcoming_repetition`
    /// w Stockfishu): istnieje ruch odwracalny prowadzący do pozycji, która już była.
    pub fn has_game_cycle(&self, ply: usize) -> bool {
        let st = self.state();
        let end = (st.rule50.min(st.plies_from_null) as usize).min(self.keys.len() - 1);
        if end < 3 {
            return false;
        }
        let key = |n: usize| self.keys[self.keys.len() - 1 - n];
        let original = st.key;
        let mut other = original ^ key(1) ^ KEYS.side;
        let mut i = 3;
        while i <= end {
            other ^= key(i - 1) ^ key(i) ^ KEYS.side;
            if other == 0 {
                let move_key = original ^ key(i);
                if let Some(m) = crate::cuckoo::lookup(move_key) {
                    let (s1, s2) = (m.from(), m.to());
                    if between(s1, s2) & self.occupied() == 0 {
                        if ply > i {
                            return true;
                        }
                        let sq = if self.piece_on(s1).is_none() { s2 } else { s1 };
                        if self.piece_on(sq).map(|p| p.color) == Some(self.stm)
                            && self.state_back(i).repetition != 0
                        {
                            return true;
                        }
                    }
                }
            }
            i += 2;
        }
        false
    }

    /// Przelicza klucze od zera (do testów spójności kluczy inkrementalnych).
    pub fn recompute_keys(&self) -> (u64, u64, [u64; 2]) {
        let mut st = StateInfo::EMPTY;
        for sq in Squares(self.occupied()) {
            xor_piece(&mut st, self.board[sq.idx()].unwrap(), sq);
        }
        let mut key = st.key ^ KEYS.castling[self.castling_rights() as usize];
        if self.stm == Color::Black {
            key ^= KEYS.side;
        }
        if let Some(ep) = self.ep_square() {
            key ^= KEYS.ep_file[ep.file() as usize];
        }
        (key, st.pawn_key, st.non_pawn_key)
    }

    /// Klucze bieżącego stanu w tej samej postaci co `recompute_keys`.
    pub fn keys(&self) -> (u64, u64, [u64; 2]) {
        let s = self.state();
        (s.key, s.pawn_key, s.non_pawn_key)
    }
}

/// Pola docelowe króla i wieży przy roszadzie.
#[inline]
pub fn castling_targets(c: Color, queenside: bool) -> (Square, Square) {
    let rank = if c == Color::White { 0 } else { 7 };
    if queenside {
        (Square::new(2, rank), Square::new(3, rank))
    } else {
        (Square::new(6, rank), Square::new(5, rank))
    }
}

#[inline]
fn xor_piece(st: &mut StateInfo, p: Piece, sq: Square) {
    let k = piece_key(p, sq);
    st.key ^= k;
    match p.kind {
        PieceType::Pawn => st.pawn_key ^= k,
        _ => st.non_pawn_key[p.color.idx()] ^= k,
    }
}

impl std::fmt::Display for Position {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, " +---+---+---+---+---+---+---+---+")?;
        for rank in (0..8).rev() {
            for file in 0..8 {
                let c = self
                    .piece_on(Square::new(file, rank))
                    .map_or(' ', Piece::to_char);
                write!(f, " | {c}")?;
            }
            writeln!(f, " | {}", rank + 1)?;
            writeln!(f, " +---+---+---+---+---+---+---+---+")?;
        }
        writeln!(f, "   a   b   c   d   e   f   g   h")?;
        writeln!(f)?;
        writeln!(f, "Fen: {}", self.to_fen())?;
        writeln!(f, "Key: {:016X}", self.key())?;
        write!(f, "Checkers:")?;
        for s in Squares(self.checkers()) {
            write!(f, " {s}")?;
        }
        writeln!(f)
    }
}

#[cfg(test)]
mod reserve_tests {
    use super::*;

    #[test]
    fn reserve_plies_grows_storage_without_changing_position() {
        let mut pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let before = pos.clone();
        let (states_len, keys_len) = (pos.states.len(), pos.keys.len());
        pos.reserve_plies(200);
        assert!(pos.states.capacity() >= states_len + 200);
        assert!(pos.keys.capacity() >= keys_len + 200);
        assert!(pos.checks.slots.capacity() >= states_len + 200);
        assert_eq!(pos, before);
        // Ta sama zdolność przy kolejnym wywołaniu (bez reallokacji).
        let cap = pos.states.capacity();
        pos.reserve_plies(200);
        assert_eq!(pos.states.capacity(), cap);
    }
}
