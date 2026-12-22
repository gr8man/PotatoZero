//! `pgn2dane`: positions from own engine games (PGN) to datagen format for `przelicz`.
//!
//! `potatozero pgn2dane --out WYJ.txt [--chunk N] [--skip-plies 16] [--exclude stockfish,halogen]
//!  PLIK.pgn... | -`
//!
//! Every position after the first `--skip-plies` plies (opening book; none when the game
//! starts from a `[FEN]`, which is already after the book / random opening) is written as
//! `FEN | 0 | result` (result from White's point of view, as in datagen); the score is a
//! placeholder: `przelicz` computes it with our own net. Games are skipped when a player
//! name contains an excluded word (other engines: training uses only own data), when they
//! start from a FEN / are not standard chess, have no result, or contain an illegal move
//! (the rest of that game is dropped). Positions in check are skipped; `przelicz` applies
//! the remaining datagen filters. Repeated positions (board + side to move) are written
//! once per output file (per chunk with `--chunk`, which keeps the memory bounded). `--chunk N` splits the output into WYJ-000.txt, ... of N lines.

use std::collections::HashSet;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use chess::{Move, MoveKind, PieceType, Position, Square, generate_legal};

use crate::przelicz::dedup_key;

/// `pgn2dane` settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub inputs: Vec<PathBuf>,
    pub out: PathBuf,
    pub chunk: u64,
    pub skip_plies: usize,
    pub exclude: Vec<String>,
}

impl Config {
    pub fn parse(args: &[String]) -> Result<Config, String> {
        let mut c = Config {
            inputs: Vec::new(),
            out: PathBuf::new(),
            chunk: 0,
            skip_plies: 16,
            exclude: vec!["stockfish".into(), "halogen".into()],
        };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut val = || it.next().cloned().ok_or(format!("{a} wymaga wartości"));
            match a.as_str() {
                "--out" => c.out = PathBuf::from(val()?),
                "--chunk" => c.chunk = val()?.parse().map_err(|_| "--chunk: liczba")?,
                "--skip-plies" => {
                    c.skip_plies = val()?.parse().map_err(|_| "--skip-plies: liczba")?
                }
                "--exclude" => {
                    c.exclude = val()?
                        .split(',')
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect()
                }
                s if s.starts_with("--") => return Err(format!("nieznana opcja {s}")),
                _ => c.inputs.push(PathBuf::from(a)),
            }
        }
        if c.inputs.is_empty() || c.out.as_os_str().is_empty() {
            return Err("podaj --out i pliki PGN".into());
        }
        Ok(c)
    }
}

/// Run statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Summary {
    pub games: u64,
    pub used: u64,
    pub excluded_player: u64,
    pub nonstandard: u64,
    pub no_result: u64,
    pub illegal: u64,
    pub positions: u64,
    pub duplicates: u64,
}

/// One game: headers we need and the movetext.
#[derive(Debug, Default)]
struct Game {
    white: String,
    black: String,
    result: String,
    nonstandard: bool,
    /// Start position (`[FEN]`: after the book / random opening).
    fen: Option<String>,
    moves: String,
}

/// Movetext tokens without comments, variations, NAGs, move numbers and results.
fn san_tokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let b = text.as_bytes();
    let (mut i, mut depth) = (0, 0usize);
    while i < b.len() {
        match b[i] {
            b'{' => {
                while i < b.len() && b[i] != b'}' {
                    i += 1;
                }
                i += 1;
            }
            b';' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            c if c.is_ascii_whitespace() => i += 1,
            _ => {
                let start = i;
                while i < b.len() && !b[i].is_ascii_whitespace() && !b"{}();".contains(&b[i]) {
                    i += 1;
                }
                let tok = &text[start..i];
                if depth > 0
                    || tok.starts_with('$')
                    || matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*")
                {
                    continue;
                }
                // "12." / "12..." / "12.e4"
                let tok = tok.trim_start_matches(|c: char| c.is_ascii_digit());
                let tok = tok.trim_start_matches('.');
                if tok.is_empty() {
                    continue;
                }
                out.push(tok);
            }
        }
    }
    out
}

fn piece_of(c: u8) -> Option<PieceType> {
    Some(match c {
        b'N' => PieceType::Knight,
        b'B' => PieceType::Bishop,
        b'R' => PieceType::Rook,
        b'Q' => PieceType::Queen,
        b'K' => PieceType::King,
        _ => return None,
    })
}

/// Legal move for a SAN token in `pos` (`None` when unknown or ambiguous).
pub fn parse_san(pos: &Position, san: &str) -> Option<Move> {
    let s = san.trim_end_matches(['+', '#', '!', '?']);
    let legal = generate_legal(pos);
    if s == "O-O" || s == "0-0" || s == "O-O-O" || s == "0-0-0" {
        let long = s.len() > 3;
        return legal.iter().copied().find(|m| {
            m.kind() == MoveKind::Castling && ((m.to().file() < m.from().file()) == long)
        });
    }
    let b = s.as_bytes();
    let (piece, rest) = match piece_of(*b.first()?) {
        Some(p) => (p, &b[1..]),
        None => (PieceType::Pawn, b),
    };
    // Promotion "e8=Q" / "e8Q".
    let (rest, promo) = match rest {
        [r @ .., b'=', p] => (r, Some(piece_of(*p)?)),
        [r @ .., p] if piece == PieceType::Pawn && piece_of(*p).is_some() => (r, piece_of(*p)),
        r => (r, None),
    };
    let rest: Vec<u8> = rest
        .iter()
        .copied()
        .filter(|&c| c != b'x' && c != b'-')
        .collect();
    if rest.len() < 2 {
        return None;
    }
    let (hint, dest) = rest.split_at(rest.len() - 2);
    let (f, r) = (dest[0].wrapping_sub(b'a'), dest[1].wrapping_sub(b'1'));
    if f > 7 || r > 7 {
        return None;
    }
    let to = Square::new(f, r);
    let mut hint_file = None;
    let mut hint_rank = None;
    for &c in hint {
        match c {
            b'a'..=b'h' => hint_file = Some(c - b'a'),
            b'1'..=b'8' => hint_rank = Some(c - b'1'),
            _ => return None,
        }
    }
    let mut found = None;
    for &m in legal.iter() {
        if m.kind() == MoveKind::Castling || m.to() != to {
            continue;
        }
        if pos.piece_on(m.from()).map(|p| p.kind) != Some(piece) {
            continue;
        }
        if hint_file.is_some_and(|x| m.from().file() != x)
            || hint_rank.is_some_and(|x| m.from().rank() != x)
        {
            continue;
        }
        let m_promo = (m.kind() == MoveKind::Promotion).then(|| m.promo());
        if m_promo != promo {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(m);
    }
    found
}

struct Writer {
    base: PathBuf,
    chunk: u64,
    lines: u64,
    part: u32,
    out: BufWriter<File>,
}

impl Writer {
    fn path(base: &Path, chunk: u64, part: u32) -> PathBuf {
        if chunk == 0 {
            return base.to_path_buf();
        }
        let stem = base
            .file_stem()
            .map_or("dane".into(), |s| s.to_string_lossy().into_owned());
        let ext = base
            .extension()
            .map_or("txt".into(), |s| s.to_string_lossy().into_owned());
        base.with_file_name(format!("{stem}-{part:03}.{ext}"))
    }

    fn new(base: &Path, chunk: u64) -> io::Result<Writer> {
        Ok(Writer {
            base: base.to_path_buf(),
            chunk,
            lines: 0,
            part: 0,
            out: BufWriter::new(File::create(Writer::path(base, chunk, 0))?),
        })
    }

    fn line(&mut self, s: &str) -> io::Result<()> {
        if self.chunk > 0 && self.lines == self.chunk {
            self.out.flush()?;
            self.part += 1;
            self.lines = 0;
            self.out = BufWriter::new(File::create(Writer::path(
                &self.base, self.chunk, self.part,
            ))?);
        }
        self.lines += 1;
        writeln!(self.out, "{s}")
    }
}

fn result_label(r: &str) -> Option<&'static str> {
    match r {
        "1-0" => Some("1.0"),
        "0-1" => Some("0.0"),
        "1/2-1/2" => Some("0.5"),
        _ => None,
    }
}

fn header(line: &str) -> Option<(&str, &str)> {
    let l = line.strip_prefix('[')?.strip_suffix(']')?;
    let (k, v) = l.split_once(' ')?;
    Some((k, v.trim().trim_matches('"')))
}

fn process(
    g: &Game,
    cfg: &Config,
    seen: &mut HashSet<u64>,
    part: &mut u32,
    w: &mut Writer,
    sum: &mut Summary,
) -> io::Result<()> {
    sum.games += 1;
    let players = format!("{} {}", g.white, g.black).to_ascii_lowercase();
    if cfg.exclude.iter().any(|x| players.contains(x.as_str())) {
        sum.excluded_player += 1;
        return Ok(());
    }
    if g.nonstandard {
        sum.nonstandard += 1;
        return Ok(());
    }
    let Some(label) = result_label(&g.result) else {
        sum.no_result += 1;
        return Ok(());
    };
    sum.used += 1;
    // From a [FEN] the opening is already behind (book / random plies): keep every position.
    let (mut pos, skip) = match &g.fen {
        Some(f) => match Position::from_fen(f) {
            Ok(p) => (p, 0),
            Err(_) => {
                sum.illegal += 1;
                return Ok(());
            }
        },
        None => (Position::startpos(), cfg.skip_plies),
    };
    for (ply, tok) in san_tokens(&g.moves).into_iter().enumerate() {
        let Some(m) = parse_san(&pos, tok) else {
            sum.illegal += 1;
            return Ok(());
        };
        pos.do_move(m);
        if ply + 1 < skip || pos.in_check() {
            continue;
        }
        let fen = pos.to_fen();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        dedup_key(&fen).unwrap_or(&fen).hash(&mut h);
        if w.part != *part {
            // A new chunk: repeats are removed per chunk (bounded memory; across chunks
            // they are rare, ~1-2% of the positions in the chess_v2 games).
            seen.clear();
            *part = w.part;
        }
        if !seen.insert(h.finish()) {
            sum.duplicates += 1;
            continue;
        }
        sum.positions += 1;
        w.line(&format!("{fen} | 0 | {label}"))?;
    }
    Ok(())
}

pub fn run(cfg: &Config) -> io::Result<Summary> {
    let mut sum = Summary::default();
    let mut seen = HashSet::new();
    let mut part = 0;
    let mut w = Writer::new(&cfg.out, cfg.chunk)?;
    for path in &cfg.inputs {
        let reader: Box<dyn BufRead> = if path.as_os_str() == "-" {
            Box::new(BufReader::new(io::stdin()))
        } else {
            Box::new(BufReader::new(File::open(path)?))
        };
        let mut g = Game::default();
        let mut in_moves = false;
        for line in reader.split(b'\n') {
            let line = String::from_utf8_lossy(&line?).into_owned();
            let t = line.trim();
            if t.starts_with('[') {
                if in_moves {
                    process(&g, cfg, &mut seen, &mut part, &mut w, &mut sum)?;
                    g = Game::default();
                    in_moves = false;
                }
                if let Some((k, v)) = header(t) {
                    match k {
                        "White" => g.white = v.to_string(),
                        "Black" => g.black = v.to_string(),
                        "Result" => g.result = v.to_string(),
                        "FEN" => g.fen = Some(v.to_string()),
                        "Variant" => g.nonstandard |= !v.eq_ignore_ascii_case("standard"),
                        _ => {}
                    }
                }
            } else if !t.is_empty() {
                in_moves = true;
                g.moves.push_str(t);
                g.moves.push('\n');
            }
        }
        if in_moves || !g.result.is_empty() {
            process(&g, cfg, &mut seen, &mut part, &mut w, &mut sum)?;
        }
        eprintln!(
            "{}: partii {}, użytych {}, pozycji {}",
            path.display(),
            sum.games,
            sum.used,
            sum.positions
        );
    }
    w.out.flush()?;
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(sans: &[&str]) -> Position {
        let mut p = Position::startpos();
        for s in sans {
            let m = parse_san(&p, s).unwrap_or_else(|| panic!("{s}"));
            p.do_move(m);
        }
        p
    }

    #[test]
    fn san_basic_castling_promotion_disambiguation() {
        let p = play(&[
            "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7",
        ]);
        assert_eq!(
            p.to_fen(),
            "r1bqk2r/1pppbppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 4 6"
        );
        // Disambiguation by file: knights on b1 and f3 can both reach d2.
        let p = Position::from_fen("4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1").unwrap();
        assert!(parse_san(&p, "Nd2").is_none(), "ambiguous");
        assert_eq!(p.move_to_uci(parse_san(&p, "Nbd2").unwrap()), "b1d2");
        assert_eq!(p.move_to_uci(parse_san(&p, "Nfxd2").unwrap()), "f3d2");
        // Promotion and long castling.
        let p = Position::from_fen("r3k3/1P6/8/8/8/8/8/4K3 w q - 0 1").unwrap();
        assert_eq!(p.move_to_uci(parse_san(&p, "bxa8=N+").unwrap()), "b7a8n");
        assert_eq!(p.move_to_uci(parse_san(&p, "b8Q").unwrap()), "b7b8q");
        let p = Position::from_fen("r3k3/8/8/8/8/8/8/4K3 b q - 0 1").unwrap();
        assert_eq!(p.move_to_uci(parse_san(&p, "O-O-O").unwrap()), "e8c8");
        assert!(parse_san(&p, "Qd4").is_none());
    }

    #[test]
    fn tokens_skip_comments_variations_and_numbers() {
        let t = "1. e4 {+0.3/12 1.2s} e5 (1... c5 2. Nf3) 2. Nf3 $1 Nc6 ; koniec\n3.Bb5 1/2-1/2";
        assert_eq!(san_tokens(t), vec!["e4", "e5", "Nf3", "Nc6", "Bb5"]);
    }

    #[test]
    fn run_filters_games_and_dedups() {
        let dir = std::env::temp_dir().join(format!("pgn2dane_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pgn = dir.join("a.pgn");
        let game = |w: &str, b: &str, res: &str, extra: &str| {
            format!(
                "[White \"{w}\"]\n[Black \"{b}\"]\n[Result \"{res}\"]\n{extra}\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 {res}\n\n"
            )
        };
        let text = [
            game("chess_v2", "chess_v2", "1-0", ""),
            game("chess_v2", "chess_v2", "0-1", ""), // same positions: duplicates
            game("nasz", "Stockfish-19", "1-0", ""),
            game("chess_v2", "chess_v2", "*", ""),
            game("chess_v2", "chess_v2", "1-0", "[Variant \"Chess960\"]"),
            // From a FEN (after 1. e4 e5 2. Nf3 Nc6): all 4 plies kept, none seen before.
            "[White \"chess_v2\"]\n[Black \"chess_v2\"]\n[Result \"0-1\"]\n[SetUp \"1\"]\n\
             [FEN \"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\"]\n\
             3. Bc4 Bc5 4. Bb5 a6 0-1\n\n"
                .to_string(),
        ]
        .concat();
        std::fs::write(&pgn, text).unwrap();
        let out = dir.join("o.txt");
        let cfg = Config {
            inputs: vec![pgn],
            out: out.clone(),
            chunk: 0,
            skip_plies: 2,
            exclude: vec!["stockfish".into()],
        };
        let s = run(&cfg).unwrap();
        assert_eq!(
            (
                s.games,
                s.used,
                s.excluded_player,
                s.no_result,
                s.nonstandard,
                s.illegal
            ),
            (6, 3, 1, 1, 1, 0)
        );
        assert_eq!(
            s.positions, 9,
            "plies 2..=6 of the first game + 4 from the FEN game"
        );
        assert_eq!(s.duplicates, 5);
        let body = std::fs::read_to_string(&out).unwrap();
        let first = body.lines().next().unwrap();
        assert_eq!(
            first,
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2 | 0 | 1.0"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
