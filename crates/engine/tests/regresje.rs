//! Błędy przeszukiwania z chess_v2 (PLAN.md część 1C i 4).
//! Każdy test musi zacząć przechodzić w etapie podanym w `ignore`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use chess::{Move, Position, generate_legal};
use engine::eval::evaluate;
use engine::score::{DRAW, MATE, TB_WIN, mate_in, mated_in};
use engine::search::{Features, searcher_with_hash};
use engine::time::Limits;
use engine::tt::{Bound, Tt, score_from_tt, score_to_tt};

fn qsearch_at_ply1(fen: &str) -> i32 {
    let mut pos = Position::from_fen(fen).unwrap();
    let mut s = searcher_with_hash(1);
    s.qsearch(&mut pos, -32_001, 32_001, 1)
}

#[test]
fn qsearch_returns_draw_for_insufficient_material() {
    // Po Gxc3 / Sxc3 zostaje K+G-K / K+S-K: remis, mimo przewagi lekkiej figury.
    let mut s = searcher_with_hash(1);
    for fen in [
        "4k3/8/8/8/8/2r5/1B6/4K3 w - - 0 1",
        "4k3/8/8/8/8/2r5/4N3/4K3 w - - 0 1",
    ] {
        let mut pos = Position::from_fen(fen).unwrap();
        assert_eq!(s.qsearch(&mut pos, -32_001, 32_001, 0), DRAW, "{fen}");
    }
    // Sam K-K w węźle wewnętrznym.
    assert_eq!(qsearch_at_ply1("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), DRAW);
}

#[test]
fn qsearch_returns_draw_at_fifty_moves() {
    // Trzy hetmany przewagi, ale licznik 50 ruchów się wyczerpał.
    assert_eq!(qsearch_at_ply1("4k3/8/8/8/8/8/8/QQQ1K3 w - - 100 80"), DRAW);
    // Mat ma pierwszeństwo przed regułą 50 ruchów.
    assert_eq!(
        qsearch_at_ply1("R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80"),
        mated_in(1)
    );
}

#[test]
fn tt_round_trips_mate_and_tb_scores_across_ply() {
    for ply in 0..120 {
        for s in [
            mate_in(ply + 1),
            mated_in(ply + 2),
            TB_WIN - ply - 3,
            -TB_WIN + ply + 4,
            0,
            999,
            -999,
        ] {
            let stored = score_to_tt(s, ply);
            assert_eq!(score_from_tt(stored, ply, 0), s, "ply {ply} wynik {s}");
            // Symetria znaków.
            assert_eq!(score_to_tt(-s, ply), -stored, "ply {ply} wynik {s}");
        }
    }
    let tt = Tt::new(1);
    tt.store(
        7,
        Move::NONE,
        score_to_tt(mate_in(9), 5),
        0,
        4,
        Bound::Exact,
        true,
    );
    let e = tt.probe(7).unwrap();
    // Ten sam węzeł osiągnięty na ply 3: mat o 2 półruchy bliżej korzenia.
    assert_eq!(score_from_tt(e.score, 3, 0), mate_in(7));
    assert_eq!(MATE - score_from_tt(e.score, 3, 0), 7);
}

fn mix(i: u64) -> u64 {
    let mut z = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn flood(tt: &Tt) {
    for i in 1..400_000u64 {
        tt.store(mix(i), Move::NONE, 0, 0, 1, Bound::Exact, false);
    }
}

#[test]
fn tt_age_does_not_wrap_into_fresh_entries() {
    let key = mix(0);
    // Bez starzenia głęboki wpis przeżywa zalew płytkich.
    let tt = Tt::new(1);
    tt.store(key, Move::NONE, 0, 0, 30, Bound::Exact, false);
    flood(&tt);
    assert!(tt.probe(key).is_some());

    // Po > 256 wyszukiwaniach (licznik generacji zawija się wiele razy) stary wpis
    // ustępuje świeżym, zamiast wyglądać na „nowy”.
    let tt = Tt::new(1);
    tt.store(key, Move::NONE, 0, 0, 30, Bound::Exact, false);
    for _ in 0..301 {
        tt.new_search();
    }
    flood(&tt);
    assert!(tt.probe(key).is_none());
}

#[test]
fn limits_are_respected_from_first_iteration() {
    for (fen, limits) in [
        (chess::STARTPOS_FEN, Limits::parse("nodes 1")),
        (chess::STARTPOS_FEN, Limits::parse("movetime 1")),
        (chess::STARTPOS_FEN, Limits::parse("depth 1")),
        (engine::BENCH_FENS[3], Limits::parse("wtime 1 btime 1")),
        (engine::BENCH_FENS[11], Limits::parse("wtime 0 btime 0")),
    ] {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut s = searcher_with_hash(1);
        let start = Instant::now();
        let r = s.search(&mut pos, &limits, &mut |_| {});
        assert!(start.elapsed() < Duration::from_millis(200), "{limits:?}");
        assert!(
            generate_legal(&pos).contains(r.best),
            "{fen} {limits:?}: {:?}",
            r.best
        );
        assert!(r.depth >= 1);
    }
}

#[test]
#[ignore = "etap 2+: parametry pojawią się z pierwszą heurystyką przycinania"]
fn todo_search_params_are_validated() {
    todo!("dzielniki > 0, aspiration_delta > 0; zła wartość odrzucona, nie dzielenie przez zero")
}

#[test]
#[ignore = "etap 3: singular"]
fn todo_singular_with_single_legal_move_does_not_extend() {
    todo!("jedyny legalny ruch: brak rozszerzenia singularnego, brak -INF")
}

#[test]
fn eval_is_color_symmetric() {
    // Losowe partie z pozycji bench (deterministyczny generator).
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    let mut checked = 0;
    for fen in engine::BENCH_FENS.iter().cycle() {
        if checked >= 10_000 {
            break;
        }
        let mut pos = Position::from_fen(fen).unwrap();
        for _ in 0..60 {
            let moves = generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            pos.do_move(moves.as_slice()[(rng % moves.len() as u64) as usize]);
            let flipped = pos.flipped();
            assert_eq!(evaluate(&pos), evaluate(&flipped), "{}", pos.to_fen());
            checked += 1;
        }
    }
}

#[test]
#[ignore = "etap 4: Syzygy"]
fn todo_corrupted_tablebase_is_an_error_not_a_panic() {
    todo!("uszkodzony .rtbw/.rtbz => Err przy otwarciu, silnik gra dalej bez tablic")
}

#[test]
#[ignore = "etap 4: Syzygy"]
fn todo_tablebase_io_never_blocks_search_past_deadline() {
    todo!("sonda z zimnym cache nie przekracza movetime")
}

#[test]
fn stale_pv_from_previous_search_is_not_reported() {
    let mut s = searcher_with_hash(4);
    let cases = [
        (chess::STARTPOS_FEN, 5i32),
        ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", 2),
    ];
    let mut saw_nonempty_pv = false;
    for (fen, depth) in cases {
        let root = Position::from_fen(fen).unwrap();
        let mut pos = root.clone();
        let mut pvs: Vec<Vec<Move>> = Vec::new();
        let r = s.search(&mut pos, &Limits::depth(depth), &mut |info| {
            pvs.push(info.pv.clone())
        });
        assert!(
            generate_legal(&root).contains(r.best),
            "{fen}: nielegalny best {:?}",
            r.best
        );
        for pv in pvs {
            saw_nonempty_pv |= !pv.is_empty();
            let mut walk = root.clone();
            for &m in &pv {
                assert!(
                    generate_legal(&walk).contains(m),
                    "{fen}: nielegalny/stary ruch {m:?} w PV {pv:?}"
                );
                walk.do_move(m);
            }
        }
    }
    assert!(saw_nonempty_pv, "brak niepustej PV w raportach");
}

#[test]
fn hidden_one_network_does_not_overflow_accumulator() {
    let root = Position::startpos();
    let mut pos = root.clone();
    let mut s = searcher_with_hash(1);
    s.set_network(Some(Arc::new(nnue::random_network(1, 7))));
    let r = s.search(&mut pos, &Limits::depth(3), &mut |_| {});
    assert!(r.depth >= 1);
    assert!(generate_legal(&root).contains(r.best), "{:?}", r.best);
}

#[test]
fn nmp_on_depth_three_subtree_stays_safe() {
    // Cicha pozycja z materiałem figur: przy głębokości 4 potomkowie mają depth 3,
    // więc NMP może się uruchomić; wcześniej redukcja mogła przekroczyć głębokość.
    let root =
        Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")
            .unwrap();
    let mut pos = root.clone();
    let mut s = searcher_with_hash(2);
    let r = s.search(&mut pos, &Limits::depth(4), &mut |_| {});
    assert!(r.depth >= 1);
    assert!(generate_legal(&root).contains(r.best), "{:?}", r.best);
}

#[test]
fn features_all_disabled_still_searches_legally() {
    let default = Features::default();
    assert!(default.aspiration);
    assert!(default.nmp);
    assert!(default.rfp);
    assert!(default.lmr);
    assert!(default.lmp);
    assert!(default.futility);
    assert!(default.see_pruning);
    assert!(default.check_extension);
    assert!(default.qsearch_see);

    let features = Features {
        aspiration: false,
        nmp: false,
        rfp: false,
        lmr: false,
        lmp: false,
        futility: false,
        see_pruning: false,
        check_extension: false,
        singular: false,
        iir: false,
        razoring: false,
        probcut: false,
        history_pruning: false,
        qsearch_see: false,
    };
    let mut s = searcher_with_hash(4);
    s.set_features(features);
    assert_eq!(s.features(), features);

    for fen in [chess::STARTPOS_FEN, "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"] {
        let root = Position::from_fen(fen).unwrap();
        let mut pos = root.clone();
        let r = s.search(&mut pos, &Limits::depth(4), &mut |_| {});
        assert!(r.depth >= 1, "{fen}: {r:?}");
        assert!(
            generate_legal(&root).contains(r.best),
            "{fen}: nielegalny best {:?}",
            r.best
        );
    }
}
