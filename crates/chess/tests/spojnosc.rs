//! Spójność stanu na losowych partiach: klucze, cofanie ruchów, szachy, legalność,
//! podział generatora, odbicie lustrzane, remisy.

use chess::{
    GenType, Move, MoveList, PieceType, Position, Square, generate, generate_legal,
    generate_legal_moves,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

const STARTS: &[&str] = &[
    chess::STARTPOS_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
];

/// Rozgrywa losowe partie i dla każdej pozycji wywołuje `check`.
fn random_walk(games_per_start: usize, plies: usize, mut check: impl FnMut(&mut Position)) {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    for fen in STARTS {
        for _ in 0..games_per_start {
            let mut pos = Position::from_fen(fen).unwrap();
            for _ in 0..plies {
                check(&mut pos);
                let moves = generate_legal(&pos);
                if moves.is_empty() {
                    break;
                }
                let m = moves.as_slice()[(rng.next() % moves.len() as u64) as usize];
                pos.do_move(m);
            }
        }
    }
}

fn pseudo(pos: &Position) -> MoveList {
    let mut list = MoveList::new();
    let gt = if pos.in_check() {
        GenType::Evasions
    } else {
        GenType::All
    };
    generate(pos, gt, &mut list);
    list
}

#[test]
fn incremental_keys_match_recomputed() {
    random_walk(40, 120, |pos| {
        assert_eq!(pos.keys(), pos.recompute_keys(), "{}", pos.to_fen());
        // FEN w obie strony daje ten sam klucz.
        let again = Position::from_fen(&pos.to_fen()).unwrap();
        assert_eq!(again.key(), pos.key(), "{}", pos.to_fen());
    });
}

fn legal_set(pos: &Position, gt: GenType) -> Vec<u16> {
    let mut direct = MoveList::new();
    generate_legal_moves(pos, gt, &mut direct);
    let mut want = MoveList::new();
    let want_gt = if pos.in_check() {
        GenType::Evasions
    } else {
        gt
    };
    generate(pos, want_gt, &mut want);
    let want: Vec<u16> = want
        .iter()
        .filter(|&&m| pos.is_legal(m))
        .map(|m| m.0)
        .collect();
    let got: Vec<u16> = direct.iter().map(|m| m.0).collect();
    assert_eq!(got, want, "gt={gt:?} w {}", pos.to_fen());
    got
}

#[test]
fn direct_legal_generator_matches_pseudo_filter() {
    random_walk(8, 80, |pos| {
        let all = legal_set(pos, GenType::All);
        if pos.in_check() {
            let ev = legal_set(pos, GenType::Evasions);
            assert_eq!(ev, all, "Evasions w {}", pos.to_fen());
        } else {
            let noisy = legal_set(pos, GenType::Noisy);
            let quiet = legal_set(pos, GenType::Quiet);
            let mut union = noisy.clone();
            union.extend_from_slice(&quiet);
            union.sort_unstable();
            let mut all_sorted = all.clone();
            all_sorted.sort_unstable();
            assert_eq!(union, all_sorted, "Noisy+Quiet w {}", pos.to_fen());
            let mut ns = noisy.clone();
            ns.sort_unstable();
            ns.dedup();
            assert_eq!(ns.len(), noisy.len(), "duplikat noisy");
            let mut qs = quiet.clone();
            qs.sort_unstable();
            qs.dedup();
            assert_eq!(qs.len(), quiet.len(), "duplikat quiet");
        }
    });
}

#[test]
fn do_undo_restores_everything() {
    random_walk(20, 100, |pos| {
        let before = pos.clone();
        for &m in generate_legal(pos).iter() {
            pos.do_move(m);
            pos.undo_move(m);
            assert_eq!(*pos, before, "ruch {m:?} w {}", before.to_fen());
        }
        if !pos.in_check() {
            pos.do_null_move();
            pos.undo_null_move();
            assert_eq!(*pos, before);
        }
    });
}

#[test]
fn is_legal_matches_king_safety_after_move() {
    random_walk(20, 100, |pos| {
        let us = pos.side_to_move();
        for &m in pseudo(pos).iter() {
            let legal = pos.is_legal(m);
            pos.do_move(m);
            let king_safe = !pos.is_attacked_by(pos.king_sq(us), !us, pos.occupied());
            pos.undo_move(m);
            // Dla roszad bezpieczeństwo pól przejścia sprawdza is_legal, a nie samo pole końcowe.
            if m.kind() != chess::MoveKind::Castling {
                assert_eq!(legal, king_safe, "ruch {m:?} w {}", pos.to_fen());
            } else if legal {
                assert!(king_safe, "roszada {m:?} w {}", pos.to_fen());
            }
        }
    });
}

#[test]
fn is_legal_rejects_moves_not_resolving_check() {
    // Otwarty szach wieżą wzdłuż linii e: ruch pionkiem a2 nie zasłania i nie bije wieży.
    let pos = Position::from_fen("4k3/4r3/8/8/8/8/P3K3/8 w - - 0 1").unwrap();
    assert!(pos.in_check());
    for to in [Square::parse("a3").unwrap(), Square::parse("a4").unwrap()] {
        let m = Move::new(Square::parse("a2").unwrap(), to);
        assert!(!pos.is_legal(m), "ruch {m:?} nie rozwiązuje szacha");
    }

    // Promocja w szachu skoczkiem: żadna promocja b7b8 nie rozwiązuje szacha.
    let promo = Position::from_fen("4k3/1P6/8/8/8/5n2/8/4K3 w - - 0 1").unwrap();
    assert!(promo.in_check());
    let b7 = Square::parse("b7").unwrap();
    let b8 = Square::parse("b8").unwrap();
    for pt in [
        PieceType::Queen,
        PieceType::Knight,
        PieceType::Rook,
        PieceType::Bishop,
    ] {
        let m = Move::promotion(b7, b8, pt);
        assert!(!promo.is_legal(m), "promocja {m:?} w szachu");
    }
    assert_eq!(promo.parse_uci_move("b7b8q"), None);

    // Podwójny szach: żaden ruch nie-królem nie może rozwiązać obu szachów.
    let double = Position::from_fen("4k3/8/8/8/8/8/P3r3/4K2r w - - 0 1").unwrap();
    assert!(double.in_check());
    assert_eq!(double.checkers().count_ones(), 2);
    let king = double.king_sq(double.side_to_move());
    for &m in pseudo_moves_all(&double).iter() {
        if m.from() != king {
            assert!(
                !double.is_legal(m),
                "ruch nie-królem {m:?} w podwójnym szachu"
            );
        }
    }
    assert!(
        !generate_legal(&double).is_empty(),
        "król ma ucieczkę z podwójnego szachu"
    );

    // Ogólnie: w pozycjach z szachem is_legal musi zgadzać się z bezpieczeństwem króla
    // po ruchu, także dla pseudolegalnych ruchów niebędących ucieczkami z szacha.
    for fen in [
        "4k3/4r3/8/8/8/8/P3K3/8 w - - 0 1",
        "4k3/1P6/8/8/8/5n2/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/P3r3/4K2r w - - 0 1",
        "4k3/8/8/8/8/8/4r3/4K2r w - - 0 1",
    ] {
        let mut pos = Position::from_fen(fen).unwrap();
        assert!(pos.in_check(), "{fen}");
        let us = pos.side_to_move();
        for &m in pseudo_moves_all(&pos).iter() {
            let legal = pos.is_legal(m);
            pos.do_move(m);
            let king_safe = !pos.is_attacked_by(pos.king_sq(us), !us, pos.occupied());
            pos.undo_move(m);
            if m.kind() != chess::MoveKind::Castling {
                assert_eq!(legal, king_safe, "ruch {m:?} w {fen}");
            } else if legal {
                assert!(king_safe, "roszada {m:?} w {fen}");
            }
        }
    }
}

/// Wszystkie ruchy pseudolegalne także w szachu. `GenType::All` ma w produkcji
/// `debug_assert!` zabraniający go w szachu, więc łączymy `Noisy` i `Quiet`.
fn pseudo_moves_all(pos: &Position) -> MoveList {
    let mut all = MoveList::new();
    for gt in [GenType::Noisy, GenType::Quiet] {
        let mut list = MoveList::new();
        generate(pos, gt, &mut list);
        for &m in list.iter() {
            all.push(m);
        }
    }
    all
}

#[test]
fn gives_check_matches_checkers_after_move() {
    random_walk(20, 100, |pos| {
        for &m in generate_legal(pos).iter() {
            let predicted = pos.gives_check(m);
            pos.do_move(m);
            let actual = pos.in_check();
            pos.undo_move(m);
            assert_eq!(predicted, actual, "ruch {m:?} w {}", pos.to_fen());
        }
    });
}

#[test]
fn noisy_and_quiet_partition_all_moves() {
    random_walk(20, 100, |pos| {
        if pos.in_check() {
            return;
        }
        let (mut all, mut noisy, mut quiet) = (MoveList::new(), MoveList::new(), MoveList::new());
        generate(pos, GenType::All, &mut all);
        generate(pos, GenType::Noisy, &mut noisy);
        generate(pos, GenType::Quiet, &mut quiet);
        let mut a: Vec<u16> = all.iter().map(|m| m.0).collect();
        let mut nq: Vec<u16> = noisy.iter().chain(quiet.iter()).map(|m| m.0).collect();
        a.sort_unstable();
        nq.sort_unstable();
        assert_eq!(a, nq, "{}", pos.to_fen());
        for &m in noisy.iter() {
            let capture = pos.piece_on(m.to()).is_some()
                || matches!(
                    m.kind(),
                    chess::MoveKind::EnPassant | chess::MoveKind::Promotion
                );
            assert!(capture, "{m:?} w Noisy: {}", pos.to_fen());
        }
    });
}

#[test]
fn pseudo_legal_check_agrees_with_generator_on_all_codes() {
    let mut n = 0;
    random_walk(2, 60, |pos| {
        n += 1;
        if n % 3 != 0 {
            return;
        }
        let list = pseudo(pos);
        for code in 0..=u16::MAX {
            let m = Move(code);
            assert_eq!(
                chess::is_pseudo_legal(pos, m),
                list.contains(m) && m.is_some()
            );
        }
    });
}

#[test]
fn flipped_position_is_symmetric() {
    random_walk(10, 80, |pos| {
        let f = pos.flipped();
        assert_eq!(f.flipped().to_fen(), pos.to_fen());
        assert_eq!(
            generate_legal(&f).len(),
            generate_legal(pos).len(),
            "{}",
            pos.to_fen()
        );
        assert_eq!(f.in_check(), pos.in_check());
        let mut a = pos.clone();
        let mut b = f.clone();
        assert_eq!(
            chess::perft(&mut a, 2),
            chess::perft(&mut b, 2),
            "{}",
            pos.to_fen()
        );
    });
}

#[test]
fn fifty_move_rule_yields_to_checkmate() {
    // Mat w ostatnim ruchu przed 50. ruchem: nie remis.
    let mate = Position::from_fen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80").unwrap();
    assert!(mate.in_check() && !chess::has_legal_move(&mate));
    assert!(!mate.is_draw(1));
    let quiet = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 b - - 100 80").unwrap();
    assert!(quiet.is_draw(1));
    let not_yet = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 b - - 99 80").unwrap();
    assert!(!not_yet.is_draw(1));
}

#[test]
fn insufficient_material() {
    for (fen, draw) in [
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", true),
        ("4k3/8/8/8/8/8/8/4KN2 w - - 0 1", true),
        ("4k3/8/8/8/8/8/8/4KB2 w - - 0 1", true),
        ("4k3/8/8/8/8/8/8/3NKN2 w - - 0 1", false),
        // Gońce na polach tego samego koloru: K+G-K i K+GG-K to remis.
        ("4k1b1/8/8/8/8/8/8/4KB2 w - - 0 1", true),
        ("4k3/8/8/8/8/8/8/B1B1K3 w - - 0 1", true),
        // Gońce na polach różnych kolorów: mat możliwy.
        ("4kb2/8/8/8/8/8/8/4KB2 w - - 0 1", false),
        // K+NN-K: nie jest automatycznym remisem materiałowym (choć mat nie jest
        // wymuszalny), bo pozycja mate'owa jest możliwa.
        ("4k3/8/8/8/8/8/8/1NN1K3 w - - 0 1", false),
        ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", false),
        ("4k3/8/8/8/8/8/8/4KR2 w - - 0 1", false),
    ] {
        let p = Position::from_fen(fen).unwrap();
        assert_eq!(p.is_insufficient_material(), draw, "{fen}");
    }
}

#[test]
fn has_legal_move_matches_generate_legal() {
    fn check(pos: &mut Position) {
        pos.ensure_check_info();
        let legal = generate_legal(pos);
        let count = legal.len();
        assert_eq!(
            chess::has_legal_move(pos),
            count > 0,
            "has_legal_move != !generate_legal.is_empty() w {}",
            pos.to_fen()
        );
        if count > 0 {
            assert!(count > 0);
            for &m in legal.iter() {
                assert!(
                    chess::is_pseudo_legal(pos, m) && pos.is_legal(m),
                    "legalny ruch {m:?} nie jest pseudolegalny/legalny w {}",
                    pos.to_fen()
                );
            }
        }
    }

    let book = include_str!("../../../books/chess960.epd");
    let mut positions = Vec::new();
    let mut start = Position::startpos();
    start.ensure_check_info();
    positions.push(start);
    for line in book.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let mut pos = Position::from_fen(line).unwrap();
        pos.chess960 = true;
        pos.ensure_check_info();
        positions.push(pos);
    }
    assert!(positions.len() > 1, "książka chess960 jest pusta");

    for pos in positions.iter_mut() {
        check(pos);
    }

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for pos in positions.iter_mut().skip(1).take(5) {
        for _ in 0..10 {
            check(pos);
            let legal = generate_legal(pos);
            if legal.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let m = legal.as_slice()[(rng % legal.len() as u64) as usize];
            pos.do_move(m);
            pos.ensure_check_info();
        }
    }
}

#[test]
fn stalemate_and_checkmate_have_no_moves() {
    let stalemate = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    assert!(!stalemate.in_check() && generate_legal(&stalemate).is_empty());
    let mate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    assert!(mate.in_check() && generate_legal(&mate).is_empty());
}

#[test]
fn see_ge_matches_see_across_random_and_tactical_positions() {
    let tactical = [
        "6k1/8/8/r3r3/3Q4/8/4R3/4K3 w - - 0 1",
        "4r1k1/8/8/8/3q4/8/4R3/4K3 b - - 0 1",
        "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
        "r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 2",
        "4k3/1P6/8/8/8/8/1p6/r3K3 w - - 0 1",
        "4k3/8/8/2p5/8/3r4/3PK3/8 b - - 0 1",
    ];
    let thresholds = [
        -1200, -900, -500, -300, -100, -1, 0, 1, 100, 300, 500, 900, 1200,
    ];
    let check_pos = |pos: &Position| {
        for &m in pseudo(pos).iter() {
            let s = pos.see(m);
            for &t in &thresholds {
                assert_eq!(
                    pos.see_ge(m, t),
                    s >= t,
                    "see_ge({m:?}, {t}) != ({s} >= {t}) w {}",
                    pos.to_fen()
                );
            }
            for t in [s - 1, s, s + 1] {
                assert_eq!(
                    pos.see_ge(m, t),
                    s >= t,
                    "granica see_ge({m:?}, {t}) != ({s} >= {t}) w {}",
                    pos.to_fen()
                );
            }
        }
    };
    for fen in tactical {
        check_pos(&Position::from_fen(fen).unwrap());
    }
    let mut checked = 0;
    random_walk(25, 80, |pos| {
        check_pos(pos);
        checked += 1;
    });
    assert!(checked > 1000);
}

#[test]
fn is_attacked_by_matches_attackers_to_on_all_squares() {
    use chess::{Color, Square};
    let mut checked = 0;
    random_walk(15, 60, |pos| {
        let occ = pos.occupied();
        for sq_idx in 0..64u8 {
            let sq = Square(sq_idx);
            let all = pos.attackers_to(sq, occ);
            for c in Color::ALL {
                assert_eq!(
                    pos.is_attacked_by(sq, c, occ),
                    (all & pos.pieces_c(c)) != 0,
                    "pole {sq} kolor {c:?} w {}",
                    pos.to_fen()
                );
            }
        }
        checked += 1;
    });
    assert!(checked > 500);
}

#[test]
fn do_move_lazy_and_ensure_check_info_match_eager() {
    let fens = [
        chess::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        // Chess960 z roszadami i potencjalnym biciem w przelocie.
        "r1b1k1qr/ppppnppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/R1BQK2R w KQkq - 2 5",
        "rk2r3/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/RK2R3 w KQkq - 0 1",
    ];
    let mut tested_moves = 0usize;
    let mut tested_nulls = 0usize;

    let compare_check_info = |eager: &Position, lazy: &Position, ctx: &str| {
        assert_eq!(lazy.state().key, eager.state().key, "key: {ctx}");
        assert_eq!(
            lazy.state().checkers,
            eager.state().checkers,
            "checkers: {ctx}"
        );
        assert_eq!(lazy.in_check(), eager.in_check(), "in_check: {ctx}");
        assert_eq!(
            lazy.check_info().blockers,
            eager.check_info().blockers,
            "blockers: {ctx}"
        );
        assert_eq!(
            lazy.check_info().pinners,
            eager.check_info().pinners,
            "pinners: {ctx}"
        );
        assert_eq!(
            lazy.check_info().check_squares,
            eager.check_info().check_squares,
            "check_squares: {ctx}"
        );
        assert_eq!(lazy.check_info(), eager.check_info(), "CheckInfo: {ctx}");
        assert_eq!(
            lazy.state().repetition,
            eager.state().repetition,
            "repetition: {ctx}"
        );
        assert_eq!(lazy.state(), eager.state(), "StateInfo: {ctx}");
    };

    for fen in fens {
        let mut eager = Position::from_fen(fen).unwrap();
        if fen.contains("rk2r3") {
            eager.chess960 = true;
        }
        let mut lazy_gc = eager.clone();
        let mut lazy_none = eager.clone();

        let mut list = MoveList::new();
        generate(&eager, GenType::All, &mut list);
        for &m in list.as_slice() {
            if !eager.is_legal(m) {
                continue;
            }
            let gc = eager.gives_check(m);

            eager.do_move(m);
            lazy_gc.do_move_lazy(m, Some(gc));
            lazy_none.do_move_lazy(m, None);

            // Bez ensure_check_info checkers/in_check/key/repetition muszą już się zgadzać.
            assert_eq!(lazy_gc.state().checkers, eager.state().checkers);
            assert_eq!(lazy_gc.in_check(), eager.in_check());
            assert_eq!(lazy_none.state().checkers, eager.state().checkers);
            assert_eq!(lazy_none.in_check(), eager.in_check());
            assert!(!lazy_gc.check_info_ready());
            assert!(!lazy_none.check_info_ready());

            // Ruch zerowy na dziecku zanim policzymy check_info (symulacja NMP po do_move_lazy).
            if !eager.in_check() {
                eager.do_null_move();
                lazy_gc.do_null_move_lazy();
                assert!(!lazy_gc.check_info_ready());
                lazy_gc.ensure_check_info();
                assert!(lazy_gc.check_info_ready());
                compare_check_info(&eager, &lazy_gc, &format!("null po {m:?} w {fen}"));
                eager.undo_null_move();
                lazy_gc.undo_null_move();
                tested_nulls += 1;
            }

            lazy_gc.ensure_check_info();
            lazy_none.ensure_check_info();
            assert!(lazy_gc.check_info_ready());
            assert!(lazy_none.check_info_ready());
            compare_check_info(&eager, &lazy_gc, &format!("Some({gc}) {m:?} w {fen}"));
            compare_check_info(&eager, &lazy_none, &format!("None {m:?} w {fen}"));

            eager.undo_move(m);
            lazy_gc.undo_move(m);
            lazy_none.undo_move(m);
            tested_moves += 1;
        }
    }
    assert!(tested_moves > 100);
    assert!(tested_nulls > 80);
}
