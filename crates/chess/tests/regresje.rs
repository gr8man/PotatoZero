//! Błędy, które w chess_v2 wracały w kolejnych audytach (PLAN.md część 1C i 4).

use chess::{Move, MoveKind, PieceType, Position, Square, generate_legal};

fn play(pos: &mut Position, moves: &[&str]) -> Vec<Move> {
    moves
        .iter()
        .map(|s| {
            let m = pos
                .parse_uci_move(s)
                .unwrap_or_else(|| panic!("nielegalny ruch {s} w {}", pos.to_fen()));
            pos.do_move(m);
            m
        })
        .collect()
}

fn mv(pos: &Position, s: &str) -> Move {
    pos.parse_uci_move(s)
        .unwrap_or_else(|| panic!("nielegalny ruch {s} w {}", pos.to_fen()))
}

// ---------- powtórzenia ----------

#[test]
fn second_occurrence_inside_tree_is_draw() {
    // Korzeń = pozycja startowa; w drzewie: Nf3 Nf6 Ng1 Ng8 Nf3.
    let mut pos = Position::startpos();
    play(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]);
    // Pozycja po Nf3 była na ply 1 (w drzewie), teraz ply 5.
    assert!(pos.is_repetition(5));
    assert!(pos.is_draw(5));
}

#[test]
fn second_occurrence_before_root_is_not_draw() {
    // Historia partii: Nf3 Nf6 Ng1 Ng8, korzeń po nich; w drzewie jeden ruch: Nf3.
    let mut pos = Position::startpos();
    play(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]);
    assert!(
        !pos.is_repetition(1),
        "drugie wystąpienie sprzed korzenia to jeszcze nie remis"
    );
    // Powrót do pozycji startowej po raz drugi (korzeń = pozycja startowa, ply 4) też nie.
    let mut pos = Position::startpos();
    play(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8"]);
    assert!(!pos.is_repetition(4));
}

#[test]
fn third_occurrence_is_draw_regardless_of_root() {
    let mut pos = Position::startpos();
    play(
        &mut pos,
        &[
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ],
    );
    assert!(pos.is_repetition(0));
    assert!(pos.is_repetition(1));
}

#[test]
fn irreversible_move_resets_repetition_window() {
    let mut pos = Position::startpos();
    play(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8", "e2e4", "e7e5"]);
    play(&mut pos, &["g1f3", "g8f6", "f3g1", "f6g8"]);
    assert!(pos.is_repetition(5), "powtórzenie po ruchach pionów");
    assert_eq!(pos.rule50(), 4);
}

// ---------- ruch zerowy ----------

#[test]
fn null_move_keeps_fifty_counter_and_history() {
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/R3K1N1 w - - 10 30").unwrap();
    let before = pos.clone();
    let start_key = pos.key();
    let a = mv(&pos, "g1f3");
    pos.do_move(a);
    pos.do_null_move();
    assert_eq!(
        pos.rule50(),
        11,
        "ruch zerowy nie zmienia licznika 50 ruchów"
    );
    let b = mv(&pos, "f3g1");
    pos.do_move(b);
    pos.do_null_move();
    assert_eq!(pos.key(), start_key, "ta sama pozycja co na starcie");
    assert_eq!(pos.rule50(), 12);
    assert!(
        !pos.is_repetition(100),
        "powtórzenie przez ruch zerowy nie jest liczone"
    );
    assert!(!pos.has_game_cycle(100));
    pos.undo_null_move();
    pos.undo_move(b);
    pos.undo_null_move();
    pos.undo_move(a);
    assert_eq!(pos, before);
}

#[test]
fn null_move_clears_en_passant_and_restores_it() {
    let mut pos =
        Position::from_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3").unwrap();
    assert!(pos.ep_square().is_some());
    let fen = pos.to_fen();
    let key = pos.key();
    pos.do_null_move();
    assert_eq!(pos.ep_square(), None);
    pos.undo_null_move();
    assert_eq!((pos.to_fen(), pos.key()), (fen, key));
}

// ---------- parse_uci_move ----------

#[test]
fn parse_uci_move_accepts_uppercase_and_whitespace() {
    let pos = Position::startpos();
    let e2e4 = mv(&pos, "e2e4");
    assert_eq!(pos.parse_uci_move("  E2E4 "), Some(e2e4));
    assert_eq!(pos.parse_uci_move("E2e4\t"), Some(e2e4));
    let p = Position::from_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let promo = p
        .parse_uci_move("B7B8Q")
        .expect("promocja wielkimi literami");
    assert_eq!(promo.kind(), MoveKind::Promotion);
    assert_eq!(promo.promo(), PieceType::Queen);
    assert_eq!(p.move_to_uci(promo), "b7b8q");
}

#[test]
fn parse_uci_move_rejects_malformed_input() {
    let pos = Position::startpos();
    for s in [
        "", " ", "e2e", "e2e44", "i2i4", "e2e9", "e2e4x", "e2é4", "e2 e4", "e2e4\nq", "0000",
    ] {
        assert_eq!(pos.parse_uci_move(s), None, "powinno odrzucić `{s}`");
    }
}

#[test]
fn parse_uci_move_validates_promotion_piece() {
    let pos = Position::from_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    for (c, pt) in [
        ("q", PieceType::Queen),
        ("r", PieceType::Rook),
        ("b", PieceType::Bishop),
        ("n", PieceType::Knight),
    ] {
        for ch in [c.to_string(), c.to_uppercase()] {
            let s = format!("b7b8{ch}");
            let m = pos
                .parse_uci_move(&s)
                .unwrap_or_else(|| panic!("nielegalna promocja {s}"));
            assert_eq!(m.kind(), MoveKind::Promotion);
            assert_eq!(m.promo(), pt);
        }
    }
    for bad in ["b7b8k", "b7b8K", "b7b8p", "b7b8x", "b7b8"] {
        assert_eq!(pos.parse_uci_move(bad), None, "`{bad}`");
    }
    // Litera promocji przy zwykłym ruchu też jest odrzucana.
    assert_eq!(Position::startpos().parse_uci_move("e2e4q"), None);
}

#[test]
fn parse_uci_move_requires_legality() {
    let pos = Position::startpos();
    assert_eq!(pos.parse_uci_move("e2e5"), None, "pion nie skacze o 3 pola");
    assert_eq!(pos.parse_uci_move("e7e5"), None, "ruch czarnych");
    assert_eq!(pos.parse_uci_move("e4d5"), None, "puste pole");
    // Pion na linii szachu może iść wzdłuż niej (nadal zasłania króla).
    let pinned_pawn = Position::from_fen("4r2k/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    assert!(pinned_pawn.parse_uci_move("e2e4").is_some());
    // Skoczek związany wieżą na linii 1 nie może zejść z linii.
    let pinned_knight = Position::from_fen("7k/8/8/8/8/8/8/rNK5 w - - 0 1").unwrap();
    assert_eq!(pinned_knight.parse_uci_move("b1d2"), None);
    assert_eq!(pinned_knight.parse_uci_move("b1a3"), None);
    assert!(pinned_knight.parse_uci_move("c1b2").is_some());
}

#[test]
fn parse_uci_move_standard_castling_king_takes_rook_encoding() {
    let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let e1 = Square::new(4, 0);
    let oo = Move::castling(e1, Square::new(7, 0));
    let ooo = Move::castling(e1, Square::new(0, 0));
    assert_eq!(pos.parse_uci_move("e1g1"), Some(oo));
    assert_eq!(pos.parse_uci_move("e1c1"), Some(ooo));
    assert_eq!(
        pos.parse_uci_move("e1g1").unwrap().kind(),
        MoveKind::Castling
    );
    assert_eq!(pos.move_to_uci(oo), "e1g1");
    assert_eq!(pos.move_to_uci(ooo), "e1c1");
    assert_eq!(pos.parse_uci_move("e1h1"), None, "wieża zamiast pola króla");
    assert_eq!(pos.parse_uci_move("e1a1"), None);
    // Bez praw do roszady e1g1 nie jest ruchem.
    let no_rights = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1").unwrap();
    assert_eq!(no_rights.parse_uci_move("e1g1"), None);
}

#[test]
fn parse_uci_move_encodes_en_passant() {
    let pos = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2").unwrap();
    let ep = Move::en_passant(Square::new(4, 4), Square::new(3, 5));
    let m = pos.parse_uci_move("e5d6").expect("bicie w przelocie");
    assert_eq!(m, ep);
    assert_eq!(m.kind(), MoveKind::EnPassant);
    assert_eq!(pos.parse_uci_move("E5D6"), Some(ep));
    assert_eq!(pos.move_to_uci(ep), "e5d6");
    assert_eq!(pos.parse_uci_move(&pos.move_to_uci(ep)), Some(ep));
    // Zwykły ruch na to samo pole (bez typu ep) nie istnieje.
    assert_ne!(m, Move::new(Square::new(4, 4), Square::new(3, 5)));
}

#[test]
fn parse_uci_move_rejects_null_move() {
    let pos = Position::startpos();
    assert_eq!(pos.parse_uci_move("0000"), None);
    assert_eq!(pos.parse_uci_move("a1a1"), None);
    assert_eq!(pos.move_to_uci(Move::NONE), "0000");
    assert_eq!(pos.parse_uci_move(&pos.move_to_uci(Move::NONE)), None);
}

// ---------- SEE ----------

fn see(fen: &str, m: &str) -> i32 {
    let pos = Position::from_fen(fen).unwrap();
    pos.see(mv(&pos, m))
}

#[test]
fn see_handles_en_passant() {
    assert_eq!(see("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6"), 100);
    assert_eq!(see("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6"), 0);
}

#[test]
fn see_handles_promotions() {
    assert_eq!(see("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7b8q"), 800);
    assert_eq!(see("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7b8q"), -100);
    assert_eq!(see("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8q"), 1300);
    assert_eq!(see("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7b8n"), -100);
}

#[test]
fn see_respects_pins_and_xrays() {
    // Skoczek d7 związany przez gońca e8 z królem a4 nie odbija na e5.
    assert_eq!(see("4B3/3n4/8/4p3/k7/8/8/4R2K w - - 0 1", "e1e5"), 100);
    assert_eq!(see("8/3n4/8/4p3/k7/8/8/4R2K w - - 0 1", "e1e5"), -400);
    // X-ray: druga wieża za pierwszą.
    assert_eq!(see("k3r3/8/8/4p3/8/8/4R3/K3R3 w - - 0 1", "e2e5"), 100);
    assert_eq!(see("k3r3/8/8/4p3/8/8/4R3/K7 w - - 0 1", "e2e5"), -400);
    // Król nie bije na bronione pole.
    assert_eq!(see("4k3/8/8/8/8/3p4/3PK3/8 w - - 0 1", "e2d3"), 100);
    assert_eq!(see("4k3/8/8/2p5/8/3r4/3PK3/8 b - - 0 1", "d3d2"), -400);
    // Zbicie wiążącego na polu `to` odblokowuje zasłoniętą bierkę do odbicia.
    assert_eq!(see("6k1/8/8/r3r3/3Q4/8/4R3/4K3 w - - 0 1", "d4e5"), 100);
    // Bierka związana wzdłuż linii ataku może bić na polu `to`.
    assert_eq!(see("4r1k1/8/8/8/3q4/8/4R3/4K3 b - - 0 1", "d4e5"), -400);
}

#[test]
fn see_quiet_move_into_attack() {
    // Hetman na pole atakowane przez piona: −900.
    assert_eq!(see("4k3/8/8/2p5/8/8/8/3QK3 w - - 0 1", "d1d4"), -900);
    assert_eq!(see("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", "d1d4"), 0);
}

// ---------- FEN + Chess960 ----------

#[test]
fn chess960_fen_variants_set_mode() {
    use chess::position::castling_index;
    use chess::{Color, Square};
    // Shredder-FEN: król d1, wieże b1 i g1.
    assert!(
        Position::from_fen("1r1k2r1/pppppppp/8/8/8/8/PPPPPPPP/1R1K2R1 w Ca - 0 1").is_err(),
        "prawo `C` bez wieży na c1"
    );
    let pos = Position::from_fen("1r1k2r1/pppppppp/8/8/8/8/PPPPPPPP/1R1K2R1 w GBgb - 0 1").unwrap();
    assert!(pos.chess960);
    assert_eq!(
        pos.castling_rook(castling_index(Color::White, false)),
        Some(Square(6))
    );
    assert_eq!(
        pos.castling_rook(castling_index(Color::White, true)),
        Some(Square(1))
    );
    // X-FEN: KQkq na tej samej pozycji wybiera skrajne wieże.
    let x = Position::from_fen("1r1k2r1/pppppppp/8/8/8/8/PPPPPPPP/1R1K2R1 w KQkq - 0 1").unwrap();
    assert_eq!(x.key(), pos.key());
    assert_eq!(x.to_fen(), pos.to_fen());
    // X-FEN przy dwóch wieżach po jednej stronie: K = skrajna, litera = wskazana.
    let k = Position::from_fen("4k3/8/8/8/8/8/8/4KR1R w K - 0 1").unwrap();
    assert_eq!(k.castling_rook(0), Some(Square(7)));
    let f = Position::from_fen("4k3/8/8/8/8/8/8/4KR1R w F - 0 1").unwrap();
    assert_eq!(f.castling_rook(0), Some(Square(5)));
    assert!(f.chess960, "wieża spoza a/h = Chess960");
    // Standardowe ustawienie w notacji Shredder nie włącza trybu 960.
    let s = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha - 0 1").unwrap();
    assert!(!s.chess960);
    assert_eq!(s.key(), Position::startpos().key());
}

#[test]
fn chess960_castling_is_king_takes_rook() {
    let book = include_str!("../../../books/chess960.epd");
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut castles = 0;
    for line in book.lines().filter(|l| !l.trim().is_empty()) {
        let mut pos = Position::from_fen(line).unwrap();
        pos.chess960 = true;
        for _ in 0..40 {
            let moves = generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            for &m in moves.iter() {
                let s = pos.move_to_uci(m);
                assert_eq!(pos.parse_uci_move(&s), Some(m), "{s} w {}", pos.to_fen());
                if m.kind() == chess::MoveKind::Castling {
                    castles += 1;
                    assert_eq!(&s[2..4], m.to().to_string(), "król bierze wieżę");
                }
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let m = moves.as_slice()[(rng % moves.len() as u64) as usize];
            pos.do_move(m);
        }
    }
    assert!(castles > 100, "za mało roszad w próbie: {castles}");
}

#[test]
fn standard_castling_notation_is_king_to_target() {
    let pos = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let oo = pos.parse_uci_move("e1g1").unwrap();
    let ooo = pos.parse_uci_move("e1c1").unwrap();
    assert_eq!(oo.kind(), chess::MoveKind::Castling);
    assert_eq!(ooo.kind(), chess::MoveKind::Castling);
    assert_eq!(
        pos.parse_uci_move("e1h1"),
        None,
        "w trybie standardowym tylko e1g1"
    );
    let mut p960 = pos.clone();
    p960.chess960 = true;
    assert_eq!(p960.parse_uci_move("e1h1"), Some(oo));
    assert_eq!(p960.parse_uci_move("e1g1"), None);
}

#[test]
fn chess960_king_and_rook_swap_and_shielding_rook() {
    // Król g1, wieża h1: O-O przesuwa tylko wieżę (pole f1 musi być puste).
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/6KR w H - 0 1").unwrap();
    pos.chess960 = true;
    let m = pos.parse_uci_move("g1h1").expect("roszada bez ruchu króla");
    let before = pos.clone();
    pos.do_move(m);
    assert_eq!(pos.to_fen(), "4k3/8/8/8/8/8/8/5RK1 b - - 1 1");
    pos.undo_move(m);
    assert_eq!(pos, before);
    // Król c1, wieża b1 zasłania linię a1-c1 przed wieżą a1: O-O-O nielegalne.
    let mut p = Position::from_fen("4k3/8/8/8/8/8/8/rRK5 w B - 0 1").unwrap();
    p.chess960 = true;
    assert_eq!(p.parse_uci_move("c1b1"), None);
}

// ---------- cuckoo ----------

#[test]
fn cuckoo_detects_upcoming_repetition() {
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    let mut checked = 0;
    let mut cycles = 0;
    for _game in 0..200 {
        let mut pos =
            Position::from_fen("r1b1k2r/ppp2ppp/2n2n2/8/8/2N2N2/PPP2PPP/R1B1K2R w KQkq - 0 1")
                .unwrap();
        let mut history = vec![pos.key()];
        for _ in 0..60 {
            let moves = generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            // Brute force: istnieje legalny ruch odwracalny prowadzący do pozycji sprzed
            // nieparzystej liczby półruchów (>= 3) w oknie 50 ruchów.
            let end = pos.rule50() as usize;
            let brute = moves.iter().any(|&m| {
                let p = pos.piece_on(m.from()).unwrap().kind;
                if p == PieceType::Pawn
                    || pos.piece_on(m.to()).is_some()
                    || m.kind() != chess::MoveKind::Normal
                {
                    return false;
                }
                let mut q = pos.clone();
                q.do_move(m);
                (3..=end.min(history.len() - 1))
                    .step_by(2)
                    .any(|i| history[history.len() - 1 - i] == q.key())
            });
            let fast = pos.has_game_cycle(1000);
            checked += 1;
            if brute {
                cycles += 1;
                assert!(fast, "cuckoo przegapił cykl w {}", pos.to_fen());
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            // Częściej ruchy figur do tyłu i do przodu, żeby powstawały cykle.
            let quiet: Vec<Move> = moves
                .iter()
                .copied()
                .filter(|m| {
                    pos.piece_on(m.from()).unwrap().kind != PieceType::Pawn
                        && pos.piece_on(m.to()).is_none()
                })
                .collect();
            let pool = if rng % 10 < 9 && !quiet.is_empty() {
                &quiet[..]
            } else {
                moves.as_slice()
            };
            let m = pool[((rng >> 8) % pool.len() as u64) as usize];
            pos.do_move(m);
            history.push(pos.key());
        }
    }
    assert!(checked > 5000);
    assert!(cycles > 100, "za mało cykli w próbie: {cycles}");
}

// ---------- walidacja FEN ----------

#[test]
fn fen_rejects_impossible_positions() {
    let bad = [
        ("8/8/8/8/8/8/8/4K3 w - - 0 1", "brak czarnego króla"),
        ("4k3/8/8/8/8/8/8/3KK3 w - - 0 1", "dwóch białych królów"),
        ("4k3/8/8/8/8/8/8/P3K3 w - - 0 1", "pion na 1. linii"),
        ("P3k3/8/8/8/8/8/8/4K3 w - - 0 1", "pion na 8. linii"),
        ("4k3/8/8/8/8/PPPPPPPP/P7/4K3 w - - 0 1", "9 pionów"),
        (
            "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",
            "strona nie na ruchu w szachu",
        ),
        ("4k3/8/8/8/8/8/8/4K3 x - - 0 1", "zła strona na ruchu"),
        ("4k3/8/8/8/8/8/8/4K3 w K - 0 1", "prawo roszady bez wieży"),
        (
            "4k3/8/8/8/8/8/8/K6R w K - 0 1",
            "król na skraju planszy z prawem roszady",
        ),
        (
            "4k3/8/8/8/8/8/8/R6K w Q - 0 1",
            "król na skraju planszy z prawem roszady",
        ),
        ("4k3/8/8/8/8/8/8/4K3", "za mało pól"),
        ("4k3/8/8/8/8/8/8/4K4 w - - 0 1", "za długa linia"),
        ("4k3/8/8/8/8/8/8 w - - 0 1", "7 linii"),
        ("4k3/8/8/8/8/8/8/4K3 w - - x 1", "zły licznik"),
        (
            "QQQQQQQQ/QQQQQQQQ/4k3/8/8/8/8/4K3 w - - 0 1",
            "więcej niż 16 bierek",
        ),
    ];
    for (fen, why) in bad {
        assert!(Position::from_fen(fen).is_err(), "{why}: {fen}");
    }
    // Pole bicia w przelocie bez możliwości bicia jest ignorowane, a nie błędem.
    let p = Position::from_fen("4k3/8/8/4p3/8/8/8/4K3 w - e6 0 1").unwrap();
    assert_eq!(p.ep_square(), None);
}

#[test]
fn extreme_fen_clocks_do_not_overflow() {
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 65535 4294967295")
        .expect("FEN z maksymalnymi zegarami powinien być akceptowany");
    let before = pos.clone();
    let m = pos
        .parse_uci_move("e1e2")
        .expect("legalny cichy ruch króla");
    pos.do_move(m);
    assert_eq!(pos.rule50(), u16::MAX, "licznik 50 ruchów nasyca się");
    pos.undo_move(m);
    assert_eq!(pos, before, "undo_move przywraca stan sprzed ruchu");
}

#[test]
fn castling_out_of_check_is_illegal() {
    let pos = Position::from_fen("4k3/8/8/8/8/8/4r3/R3K2R w KQ - 0 1").unwrap();
    assert!(pos.in_check(), "biały król jest w szachu wieżą e2");
    let m = Move::castling(Square::new(4, 0), Square::new(7, 0));
    assert!(!pos.is_legal(m));
    assert_eq!(pos.parse_uci_move("e1g1"), None);
}

#[test]
fn en_passant_cannot_evade_knight_check() {
    let pos = Position::from_fen("4k3/8/8/3pP3/8/5n2/8/4K3 w - d6 0 2").unwrap();
    assert!(pos.in_check(), "biały król jest w szachu skoczkiem f3");
    let m = Move::en_passant(Square::new(4, 4), Square::new(3, 5));
    assert!(!pos.is_legal(m));
}
