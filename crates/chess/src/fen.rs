//! FEN: wczytywanie z walidacją (standard, X-FEN, Shredder-FEN) i zapis.

use std::fmt;

use crate::attacks::{RANK_1, RANK_8, Squares, pawn_attacks};
use crate::position::{Position, castling_index};
use crate::types::{Color, Piece, PieceType, Square};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    Fields,
    Board(String),
    SideToMove(String),
    Castling(String),
    Clock(String),
    Invalid(&'static str),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fields => write!(f, "FEN wymaga co najmniej 4 pól"),
            Self::Board(s) => write!(f, "zły opis planszy: {s}"),
            Self::SideToMove(s) => write!(f, "zła strona na ruchu: {s}"),
            Self::Castling(s) => write!(f, "złe prawa roszady: {s}"),
            Self::Clock(s) => write!(f, "zły licznik: {s}"),
            Self::Invalid(s) => write!(f, "niemożliwa pozycja: {s}"),
        }
    }
}

impl std::error::Error for FenError {}

impl Position {
    pub fn startpos() -> Position {
        Position::from_fen(crate::STARTPOS_FEN).expect("pozycja startowa jest poprawna")
    }

    /// Wczytuje FEN. Pola zegarów są opcjonalne (domyślnie `0 1`).
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() < 4 || fields.len() > 6 {
            return Err(FenError::Fields);
        }
        let mut pos = Position::empty();

        // 1. Plansza.
        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(FenError::Board("potrzeba 8 linii".into()));
        }
        for (i, row) in ranks.iter().enumerate() {
            let rank = 7 - i as u8;
            let mut file = 0u8;
            for ch in row.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if !(1..=8).contains(&d) {
                        return Err(FenError::Board(format!("cyfra {d}")));
                    }
                    file += d as u8;
                } else {
                    let p = Piece::from_char(ch)
                        .ok_or_else(|| FenError::Board(format!("znak `{ch}`")))?;
                    if file >= 8 {
                        return Err(FenError::Board(format!("linia {} za długa", rank + 1)));
                    }
                    pos.put_piece(p, Square::new(file, rank));
                    file += 1;
                }
                if file > 8 {
                    return Err(FenError::Board(format!("linia {} za długa", rank + 1)));
                }
            }
            if file != 8 {
                return Err(FenError::Board(format!("linia {} ma {file} pól", rank + 1)));
            }
        }

        // Walidacja materiału przed użyciem pozycji króla.
        for c in Color::ALL {
            if pos.pieces_ct(c, PieceType::King).count_ones() != 1 {
                return Err(FenError::Invalid(
                    "każda strona musi mieć dokładnie jednego króla",
                ));
            }
            if pos.pieces_c(c).count_ones() > 16 {
                return Err(FenError::Invalid("więcej niż 16 bierek jednego koloru"));
            }
            if pos.pieces_ct(c, PieceType::Pawn).count_ones() > 8 {
                return Err(FenError::Invalid("więcej niż 8 pionów jednego koloru"));
            }
        }
        if pos.pieces_t(PieceType::Pawn) & (RANK_1 | RANK_8) != 0 {
            return Err(FenError::Invalid("pion na pierwszej lub ostatniej linii"));
        }

        // 2. Strona na ruchu.
        let stm = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            s => return Err(FenError::SideToMove(s.into())),
        };
        pos.set_side_to_move(stm);

        // 3. Roszady.
        let mut chess960 = false;
        if fields[2] != "-" {
            for ch in fields[2].chars() {
                let c = if ch.is_ascii_uppercase() {
                    Color::White
                } else {
                    Color::Black
                };
                let back = if c == Color::White { 0 } else { 7 };
                let king = pos.king_sq(c);
                if king.rank() != back {
                    return Err(FenError::Castling(format!(
                        "{ch}: król nie stoi na swojej linii"
                    )));
                }
                if king.file() == 0 || king.file() == 7 {
                    return Err(FenError::Castling(format!("{ch}: król na skraju planszy")));
                }
                let rook_bb = pos.pieces_ct(c, PieceType::Rook) & crate::attacks::rank_bb(back);
                let rook = match ch.to_ascii_lowercase() {
                    'k' => Squares(rook_bb).filter(|s| s.file() > king.file()).last(),
                    'q' => Squares(rook_bb).find(|s| s.file() < king.file()),
                    f @ 'a'..='h' => {
                        let sq = Square::new(f as u8 - b'a', back);
                        (rook_bb & sq.bb() != 0).then_some(sq)
                    }
                    _ => return Err(FenError::Castling(format!("znak `{ch}`"))),
                };
                let rook = rook.ok_or_else(|| FenError::Castling(format!("{ch}: brak wieży")))?;
                if rook.file() == king.file() {
                    return Err(FenError::Castling(format!("{ch}: wieża na polu króla")));
                }
                let queenside = rook.file() < king.file();
                if pos.castling_rook(castling_index(c, queenside)).is_some() {
                    return Err(FenError::Castling(format!("{ch}: powtórzone prawo")));
                }
                if king.file() != 4 || (rook.file() != 0 && rook.file() != 7) {
                    chess960 = true;
                }
                pos.add_castling_right(c, rook);
            }
        }
        pos.chess960 = chess960;

        // 4. Bicie w przelocie: zapisywane tylko, gdy możliwe (jak w Stockfishu).
        if fields[3] != "-" {
            let ep = Square::parse(fields[3]).ok_or_else(|| {
                FenError::Board(format!("pole bicia w przelocie `{}`", fields[3]))
            })?;
            let them = !stm;
            let expected_rank = if stm == Color::White { 5 } else { 2 };
            let pushed = ep.offset(them.forward());
            let origin = ep.offset(-them.forward());
            let valid = ep.rank() == expected_rank
                && pos.piece_on(ep).is_none()
                && pos.piece_on(origin).is_none()
                && pos.piece_on(pushed) == Some(Piece::new(them, PieceType::Pawn))
                && pawn_attacks(them, ep) & pos.pieces_ct(stm, PieceType::Pawn) != 0;
            if valid {
                pos.set_ep(Some(ep));
            }
        }

        // 5–6. Zegary.
        let rule50: u16 = match fields.get(4) {
            Some(s) => s.parse().map_err(|_| FenError::Clock((*s).into()))?,
            None => 0,
        };
        let fullmove: u32 = match fields.get(5) {
            Some(s) => s.parse().map_err(|_| FenError::Clock((*s).into()))?,
            None => 1,
        };
        pos.set_rule50(rule50);
        let game_ply = fullmove
            .max(1)
            .saturating_sub(1)
            .saturating_mul(2)
            .saturating_add((stm == Color::Black) as u32);
        pos.set_game_ply(game_ply);

        pos.finish_setup();

        // Strona, która nie jest na ruchu, nie może być w szachu.
        let them = !stm;
        if pos.is_attacked_by(pos.king_sq(them), stm, pos.occupied()) {
            return Err(FenError::Invalid(
                "strona, która nie jest na ruchu, jest w szachu",
            ));
        }
        if pos.checkers().count_ones() > 2 {
            return Err(FenError::Invalid("więcej niż dwie bierki szachują"));
        }
        Ok(pos)
    }

    /// Zapis FEN. W trybie Chess960 prawa roszady w notacji Shredder (litery kolumn).
    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.piece_on(Square::new(file, rank)) {
                    Some(p) => {
                        if empty > 0 {
                            s.push(char::from(b'0' + empty));
                            empty = 0;
                        }
                        s.push(p.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                s.push(char::from(b'0' + empty));
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side_to_move() == Color::White {
            'w'
        } else {
            'b'
        });
        s.push(' ');
        let cr = self.castling_rights();
        if cr == 0 {
            s.push('-');
        } else {
            for (idx, std_char) in [(0, 'K'), (1, 'Q'), (2, 'k'), (3, 'q')] {
                if cr & (1 << idx) == 0 {
                    continue;
                }
                if self.chess960 {
                    let rook = self.castling_rook(idx).expect("prawo bez wieży");
                    let f = (b'a' + rook.file()) as char;
                    s.push(if idx < 2 { f.to_ascii_uppercase() } else { f });
                } else {
                    s.push(std_char);
                }
            }
        }
        s.push(' ');
        match self.ep_square() {
            Some(ep) => s.push_str(&ep.to_string()),
            None => s.push('-'),
        }
        s.push_str(&format!(" {} {}", self.rule50(), self.fullmove()));
        s
    }

    /// Lustrzane odbicie z zamianą kolorów (do testów symetrii oceny).
    pub fn flipped(&self) -> Position {
        let fen = self.to_fen();
        let f: Vec<&str> = fen.split_whitespace().collect();
        let board: Vec<String> = f[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(swap_case).collect())
            .collect();
        let stm = if f[1] == "w" { "b" } else { "w" };
        let castling: String = if f[2] == "-" {
            "-".into()
        } else {
            let mut v: Vec<char> = f[2].chars().map(swap_case).collect();
            v.sort_by_key(|c| (c.is_ascii_lowercase(), *c));
            v.into_iter().collect()
        };
        let ep = match Square::parse(f[3]) {
            Some(sq) => sq.flip_rank().to_string(),
            None => "-".into(),
        };
        let mut p = Position::from_fen(&format!(
            "{} {stm} {castling} {ep} {} {}",
            board.join("/"),
            f[4],
            f[5]
        ))
        .expect("odbicie poprawnej pozycji jest poprawne");
        p.chess960 = self.chess960;
        p
    }
}

fn swap_case(c: char) -> char {
    if c.is_ascii_uppercase() {
        c.to_ascii_lowercase()
    } else {
        c.to_ascii_uppercase()
    }
}
