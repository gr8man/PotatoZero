//! Podstawowe typy: kolor, figura, pole, ruch, lista ruchów.

use std::fmt;
use std::mem::MaybeUninit;

/// Bitboard: bit `i` = pole `i` (a1 = 0, h8 = 63).
pub type Bitboard = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::White, Color::Black];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    /// Kierunek ruchu pionów: +8 dla białych, -8 dla czarnych.
    #[inline]
    pub const fn forward(self) -> i8 {
        match self {
            Color::White => 8,
            Color::Black => -8,
        }
    }
}

impl std::ops::Not for Color {
    type Output = Color;
    #[inline]
    fn not(self) -> Color {
        self.flip()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_idx(i: usize) -> PieceType {
        match i {
            0 => PieceType::Pawn,
            1 => PieceType::Knight,
            2 => PieceType::Bishop,
            3 => PieceType::Rook,
            4 => PieceType::Queen,
            _ => PieceType::King,
        }
    }

    pub const fn to_char(self) -> char {
        match self {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
        }
    }

    pub fn from_char(c: char) -> Option<PieceType> {
        Some(match c.to_ascii_lowercase() {
            'p' => PieceType::Pawn,
            'n' => PieceType::Knight,
            'b' => PieceType::Bishop,
            'r' => PieceType::Rook,
            'q' => PieceType::Queen,
            'k' => PieceType::King,
            _ => return None,
        })
    }
}

/// Bierka: kolor + typ. Indeks 0..12 (`kolor * 6 + typ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Piece {
    pub color: Color,
    pub kind: PieceType,
}

impl Piece {
    #[inline]
    pub const fn new(color: Color, kind: PieceType) -> Piece {
        Piece { color, kind }
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self.color.idx() * 6 + self.kind.idx()
    }

    pub fn to_char(self) -> char {
        let c = self.kind.to_char();
        match self.color {
            Color::White => c.to_ascii_uppercase(),
            Color::Black => c,
        }
    }

    pub fn from_char(c: char) -> Option<Piece> {
        let kind = PieceType::from_char(c)?;
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        Some(Piece::new(color, kind))
    }
}

/// Pole 0..64 (a1 = 0, b1 = 1, ..., h8 = 63).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Square(pub u8);

impl Square {
    #[inline]
    pub const fn new(file: u8, rank: u8) -> Square {
        Square(rank * 8 + file)
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    #[inline]
    pub const fn bb(self) -> Bitboard {
        1u64 << self.0
    }

    /// Lustro pionowe (a1 <-> a8).
    #[inline]
    pub const fn flip_rank(self) -> Square {
        Square(self.0 ^ 56)
    }

    /// Linia z punktu widzenia koloru (0 = własna pierwsza linia).
    #[inline]
    pub const fn relative_rank(self, c: Color) -> u8 {
        match c {
            Color::White => self.rank(),
            Color::Black => 7 - self.rank(),
        }
    }

    /// Pole przesunięte o `delta` (bez sprawdzania zawijania; wywołujący odpowiada za zakres).
    #[inline]
    pub const fn offset(self, delta: i8) -> Square {
        Square((self.0 as i8 + delta) as u8)
    }

    pub fn parse(s: &str) -> Option<Square> {
        let b = s.as_bytes();
        if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
            return None;
        }
        Some(Square::new(b[0] - b'a', b[1] - b'1'))
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}",
            (b'a' + self.file()) as char,
            (b'1' + self.rank()) as char
        )
    }
}

impl fmt::Debug for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

/// Rodzaj ruchu (2 najwyższe bity kodu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveKind {
    Normal,
    Promotion,
    EnPassant,
    /// Roszada kodowana jako „król bierze własną wieżę” (`to` = pole wieży), także w trybie
    /// standardowym. Notacja UCI zależy od trybu (patrz `notation`).
    Castling,
}

/// Ruch w 16 bitach: `from` (6) | `to` (6) | figura promocji (2) | rodzaj (2).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Move(pub u16);

impl Move {
    /// Brak ruchu (a1a1 nie jest legalnym ruchem).
    pub const NONE: Move = Move(0);
    /// Ruch zerowy (b1b1).
    pub const NULL: Move = Move(65);

    #[inline]
    pub const fn new(from: Square, to: Square) -> Move {
        Move(from.0 as u16 | (to.0 as u16) << 6)
    }

    #[inline]
    pub const fn promotion(from: Square, to: Square, pt: PieceType) -> Move {
        Move(from.0 as u16 | (to.0 as u16) << 6 | ((pt as u16 - 1) << 12) | (1 << 14))
    }

    #[inline]
    pub const fn en_passant(from: Square, to: Square) -> Move {
        Move(from.0 as u16 | (to.0 as u16) << 6 | (2 << 14))
    }

    /// Roszada: `king` = pole króla, `rook` = pole wieży.
    #[inline]
    pub const fn castling(king: Square, rook: Square) -> Move {
        Move(king.0 as u16 | (rook.0 as u16) << 6 | (3 << 14))
    }

    #[inline]
    pub const fn from(self) -> Square {
        Square((self.0 & 63) as u8)
    }

    #[inline]
    pub const fn to(self) -> Square {
        Square(((self.0 >> 6) & 63) as u8)
    }

    #[inline]
    pub const fn kind(self) -> MoveKind {
        match self.0 >> 14 {
            0 => MoveKind::Normal,
            1 => MoveKind::Promotion,
            2 => MoveKind::EnPassant,
            _ => MoveKind::Castling,
        }
    }

    /// Figura promocji (ważne tylko dla `MoveKind::Promotion`).
    #[inline]
    pub const fn promo(self) -> PieceType {
        PieceType::from_idx(((self.0 >> 12) & 3) as usize + 1)
    }

    #[inline]
    pub const fn is_some(self) -> bool {
        self.0 != Move::NONE.0 && self.0 != Move::NULL.0
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Move::NONE {
            return write!(f, "none");
        }
        if *self == Move::NULL {
            return write!(f, "null");
        }
        write!(f, "{}{}", self.from(), self.to())?;
        match self.kind() {
            MoveKind::Promotion => write!(f, "{}", self.promo().to_char()),
            MoveKind::EnPassant => write!(f, "(ep)"),
            MoveKind::Castling => write!(f, "(O)"),
            MoveKind::Normal => Ok(()),
        }
    }
}

/// Największa liczba ruchów w pozycji (znane maksimum to 218 dla legalnych pozycji).
pub const MAX_MOVES: usize = 256;

/// Lista ruchów na stosie. Pierwsze `len` elementów `moves` jest zainicjalizowane;
/// reszta pozostaje niezainicjalizowana (unikamy zerowania 512 B przy `MoveList::new`).
#[derive(Clone)]
pub struct MoveList {
    moves: [MaybeUninit<Move>; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline]
    pub const fn new() -> MoveList {
        MoveList {
            moves: [const { MaybeUninit::uninit() }; MAX_MOVES],
            len: 0,
        }
    }

    #[inline]
    #[allow(unsafe_code)]
    pub fn push(&mut self, m: Move) {
        assert!(self.len < MAX_MOVES, "MoveList: przekroczono MAX_MOVES");
        // SAFETY: `len < MAX_MOVES` sprawdzone w runtime przez `assert!` powyżej,
        // więc `get_unchecked_mut(len)` jest w granicach tablicy, a element `len`
        // nie był jeszcze zainicjalizowany.
        unsafe {
            self.moves.get_unchecked_mut(self.len).write(m);
        }
        self.len += 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[allow(unsafe_code)]
    pub fn as_slice(&self) -> &[Move] {
        // SAFETY: pierwsze `self.len` elementów zostało zainicjalizowanych przez `push`
        // (lub skopiowanych z pewnego `Move`); `len <= MAX_MOVES`.
        unsafe { std::slice::from_raw_parts(self.moves.as_ptr().cast::<Move>(), self.len) }
    }

    #[inline]
    #[allow(unsafe_code)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        // SAFETY: jak w `as_slice`; `self.len` elementów jest zainicjalizowanych.
        unsafe { std::slice::from_raw_parts_mut(self.moves.as_mut_ptr().cast::<Move>(), self.len) }
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }

    #[inline]
    pub fn contains(&self, m: Move) -> bool {
        self.as_slice().contains(&m)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Skraca listę do `len` ruchów (nic nie robi, gdy jest krótsza).
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Zostawia tylko ruchy spełniające warunek.
    #[allow(unsafe_code)]
    pub fn retain(&mut self, mut keep: impl FnMut(Move) -> bool) {
        let len = self.len;
        // SAFETY: `len` pierwszych elementów jest zainicjalizowanych; `moves` ma
        // co najmniej `len <= MAX_MOVES` elementów.
        let slice =
            unsafe { std::slice::from_raw_parts_mut(self.moves.as_mut_ptr().cast::<Move>(), len) };
        let mut j = 0;
        for i in 0..len {
            let m = slice[i];
            if keep(m) {
                slice[j] = m;
                j += 1;
            }
        }
        self.len = j;
    }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_encoding_round_trips() {
        let (a, b) = (Square(12), Square(60));
        assert_eq!(Move::new(a, b).from(), a);
        assert_eq!(Move::new(a, b).to(), b);
        assert_eq!(Move::new(a, b).kind(), MoveKind::Normal);
        for pt in [
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
        ] {
            let m = Move::promotion(a, b, pt);
            assert_eq!(
                (m.kind(), m.promo(), m.from(), m.to()),
                (MoveKind::Promotion, pt, a, b)
            );
        }
        assert_eq!(Move::en_passant(a, b).kind(), MoveKind::EnPassant);
        assert_eq!(Move::castling(a, b).kind(), MoveKind::Castling);
        assert!(!Move::NONE.is_some() && !Move::NULL.is_some());
    }

    #[test]
    fn square_parse_and_display() {
        for i in 0..64u8 {
            let s = Square(i);
            assert_eq!(Square::parse(&s.to_string()), Some(s));
        }
        assert_eq!(Square::parse("i1"), None);
        assert_eq!(Square::parse("a9"), None);
        assert_eq!(Square::parse("a"), None);
    }
}
