//! Regresje oceny sieci: bezpieczeństwo przy skrajnych stałych kwantyzacji.

#[test]
fn output_saturates_instead_of_overflowing_at_extreme_quantization() {
    let net = nnue::Network {
        hidden: 1,
        pairwise: false,
        scale: i32::MAX,
        qa: i32::MAX,
        qb: 1,
        w0: vec![0; nnue::INPUTS].into(),
        b0: vec![0],
        w1: vec![32767, 32767],
        b1: i32::MAX,
        v3: None,
        v4: None,
    };
    assert_eq!(net.output(&[30000], &[30000]), i32::MAX);
}

#[test]
fn output_handles_zero_quantization_constants_without_panicking() {
    let net = nnue::Network {
        hidden: 1,
        pairwise: false,
        scale: i32::MAX,
        qa: 0,
        qb: 0,
        w0: vec![0; nnue::INPUTS].into(),
        b0: vec![0],
        w1: vec![32767, 32767],
        b1: i32::MAX,
        v3: None,
        v4: None,
    };
    // qa == 0 omija dzielenie przez zero, zerowy mianownik skali daje 0.
    assert_eq!(net.output(&[30000], &[30000]), 0);
}

#[test]
fn small_for_cache_recomputes_when_network_mutates_or_reuses_address() {
    let pos = chess::Position::startpos();
    let mut net = nnue::random_network(32, 7);
    assert!(net.small_output_weights());

    let mut acc = nnue::AccStack::new(net.hidden, 4);
    acc.refresh(0, &pos, &net);
    let initial = acc.evaluate(0, pos.side_to_move(), &net);
    assert_eq!(
        initial,
        net.output(
            acc.get(0, pos.side_to_move()),
            acc.get(0, !pos.side_to_move())
        )
    );

    // Mutacja w tym samym miejscu w pamięci (symulacja ponownego użycia adresu po EvalFile).
    net.w1[0] = 500;
    assert!(!net.small_output_weights());
    acc.refresh(0, &pos, &net);
    let updated = acc.evaluate(0, pos.side_to_move(), &net);
    assert_eq!(
        updated,
        net.output(
            acc.get(0, pos.side_to_move()),
            acc.get(0, !pos.side_to_move())
        )
    );
}

#[test]
fn v3_round_trip_and_lazy_accumulator_match_refresh() {
    let net = nnue::random_network_v3(32, 9);
    let bytes = net.to_bytes();
    let loaded = nnue::Network::from_bytes(&bytes).expect("poprawny plik v3");
    assert_eq!(loaded, net);
    assert!(format!("{loaded:?}").contains("v3"));
    assert_eq!(loaded.hidden, 32);

    let fens = [
        chess::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    ];
    let mut acc = nnue::AccStack::new(net.hidden, 16);
    let mut fresh = nnue::AccStack::new(net.hidden, 1);
    for fen in fens {
        let mut pos = chess::Position::from_fen(fen).unwrap();
        acc.refresh(0, &pos, &net);
        let flipped = pos.flipped();
        let mut acc_flip = nnue::AccStack::new(net.hidden, 1);
        acc_flip.refresh(0, &flipped, &net);
        assert_eq!(
            acc.evaluate(0, pos.side_to_move(), &net),
            acc_flip.evaluate(0, flipped.side_to_move(), &net)
        );
        for ply in 0..12 {
            let moves = chess::generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            let mut chosen = moves.as_slice()[0];
            // Prefer ruch króla, żeby przejść przez zmianę kubełka/lustra.
            for &m in moves.as_slice() {
                if pos
                    .piece_on(m.from())
                    .is_some_and(|p| p.kind == chess::PieceType::King)
                {
                    chosen = m;
                    break;
                }
            }
            let d = nnue::move_delta(&pos, chosen);
            acc.apply(ply, &d, &net);
            pos.do_move(chosen);
            fresh.refresh(0, &pos, &net);
            assert_eq!(
                acc.evaluate(ply + 1, pos.side_to_move(), &net),
                fresh.evaluate(0, pos.side_to_move(), &net),
                "{}",
                pos.to_fen()
            );
            for c in chess::Color::ALL {
                assert_eq!(acc.get(ply + 1, c), fresh.get(0, c));
            }
        }
    }

    let mut bad = bytes;
    let last = bad.len() - 1;
    bad[last] ^= 0x40;
    assert!(nnue::Network::from_bytes(&bad).is_err());
}

struct V3Slabs {
    w0: Vec<i16>,
    b0: Vec<i16>,
    w1: Vec<i16>,
    b1: Vec<i32>,
    w2: Vec<i16>,
    b2: Vec<i32>,
    w3: Vec<i16>,
    b3: Vec<i32>,
}

fn v3_slabs(h: usize, seed: i64) -> V3Slabs {
    let seq_i16 = |n: usize, salt: i64| -> Vec<i16> {
        (0..n)
            .map(|i| (((i as i64 * 37 + salt * 101) % 241) - 120) as i16)
            .collect()
    };
    let seq_i32 = |n: usize, salt: i64| -> Vec<i32> {
        (0..n)
            .map(|i| (((i as i64 * 131 + salt * 17) % 4001) - 2000) as i32)
            .collect()
    };
    V3Slabs {
        w0: seq_i16(nnue::INPUT_BUCKETS * nnue::INPUTS * h, seed),
        b0: seq_i16(h, seed + 1),
        w1: seq_i16(h * nnue::L1, seed + 2),
        b1: seq_i32(nnue::L1, seed + 3),
        w2: seq_i16(nnue::L1 * nnue::L2, seed + 4),
        b2: seq_i32(nnue::L2, seed + 5),
        w3: seq_i16(nnue::L2 * nnue::OUTPUT_BUCKETS, seed + 6),
        b3: seq_i32(nnue::OUTPUT_BUCKETS, seed + 7),
    }
}

fn build_v3(s: &V3Slabs, h: usize) -> Result<nnue::Network, String> {
    nnue::Network::v3(h, &s.w0, &s.b0, &s.w1, &s.b1, &s.w2, &s.b2, &s.w3, &s.b3)
}

fn v3_payload(s: &V3Slabs) -> Vec<u8> {
    let mut out = Vec::new();
    for &x in &s.w0 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.b0 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.w1 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.b1 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.w2 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.b2 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.w3 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &s.b3 {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn set_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn refresh_crc(b: &mut [u8]) {
    let crc = nnue::crc32(&b[28..]);
    b[24..28].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn v3_round_trip_h2_and_h16_preserves_exact_payload() {
    for h in [2usize, 16] {
        let s = v3_slabs(h, h as i64 + 3);
        let net = build_v3(&s, h).unwrap();
        let bytes = net.to_bytes();
        assert_eq!(u32_at(&bytes, 4), nnue::FORMAT_VERSION_V3, "H={h}");
        assert_eq!(u32_at(&bytes, 8) as usize, h, "H={h}");
        assert_eq!(u32_at(&bytes, 12) as i32, 400, "H={h}");
        assert_eq!(u32_at(&bytes, 16) as i32, 255, "H={h}");
        assert_eq!(u32_at(&bytes, 20) as i32, 64, "H={h}");
        assert_eq!(&bytes[28..], v3_payload(&s).as_slice(), "H={h}");
        assert_eq!(bytes.len(), 28 + v3_payload(&s).len(), "H={h}");

        let loaded = nnue::Network::from_bytes(&bytes).unwrap();
        assert_eq!(loaded, net, "H={h}");
        assert_eq!(loaded.w0.as_slice(), s.w0.as_slice(), "H={h}");
        assert_eq!(loaded.b0.as_slice(), s.b0.as_slice(), "H={h}");
        assert!(loaded.v3.is_some());
        assert_eq!(loaded.hidden, h);
        assert_eq!(loaded.to_bytes(), bytes, "H={h}");
    }
}

#[test]
fn v3_constructors_reject_wrong_length_of_each_layer() {
    let h = 4;
    let mut s = v3_slabs(h, 5);
    assert!(build_v3(&s, h).is_ok());

    assert!(s.w0.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("w0"));
    s.w0.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.w0.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("w0"));
    assert!(s.w0.pop().is_some());

    assert!(s.b0.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("b0"));
    s.b0.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.b0.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("b0"));
    assert!(s.b0.pop().is_some());

    assert!(s.w1.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("w1"));
    s.w1.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.w1.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("w1"));
    assert!(s.w1.pop().is_some());

    assert!(s.b1.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("b1"));
    s.b1.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.b1.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("b1"));
    assert!(s.b1.pop().is_some());

    assert!(s.w2.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("w2"));
    s.w2.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.w2.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("w2"));
    assert!(s.w2.pop().is_some());

    assert!(s.b2.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("b2"));
    s.b2.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.b2.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("b2"));
    assert!(s.b2.pop().is_some());

    assert!(s.w3.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("w3"));
    s.w3.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.w3.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("w3"));
    assert!(s.w3.pop().is_some());

    assert!(s.b3.pop().is_some());
    assert!(build_v3(&s, h).unwrap_err().contains("b3"));
    s.b3.push(0);
    assert!(build_v3(&s, h).is_ok());
    s.b3.push(0);
    assert!(build_v3(&s, h).unwrap_err().contains("b3"));
    assert!(s.b3.pop().is_some());
    assert!(build_v3(&s, h).is_ok());
}

#[test]
fn v3_constructors_reject_odd_and_out_of_range_hidden() {
    for h in [0usize, 1, 3, 15] {
        assert!(build_v3(&v3_slabs(h, 7), h).is_err(), "H={h}");
    }
    assert!(
        nnue::Network::v3(nnue::MAX_HIDDEN + 2, &[], &[], &[], &[], &[], &[], &[], &[]).is_err()
    );
    // Odd H z poprawnymi długościami warstw odrzucone z jasnym komunikatem.
    let s = v3_slabs(7, 9);
    let err = build_v3(&s, 7).unwrap_err();
    assert!(
        err.contains("szerokość") || err.contains("parzyst"),
        "{err}"
    );
    // Wartości graniczne stałych kwantyzacji.
    let h = 4;
    let s = v3_slabs(h, 11);
    for (scale, qa, qb) in [
        (-1, 255, 64),
        (400, -1, 64),
        (400, 255, -2),
        (400, 4097, 64),
        (400, 255, 4097),
        (400, i32::MAX, 64),
        (400, 255, i32::MAX),
    ] {
        assert!(
            nnue::Network::from_v3_weights(
                h, scale, qa, qb, &s.w0, &s.b0, &s.w1, &s.b1, &s.w2, &s.b2, &s.w3, &s.b3,
            )
            .is_err(),
            "scale={scale} qa={qa} qb={qb}"
        );
    }
}

#[test]
fn v3_from_bytes_rejects_corrupted_headers_and_payloads() {
    let h = 4;
    let net = build_v3(&v3_slabs(h, 13), h).unwrap();
    let bytes = net.to_bytes();

    for ver in [0u32, 6, 7, 100, u32::MAX] {
        let mut bad = bytes.clone();
        set_u32(&mut bad, 4, ver);
        refresh_crc(&mut bad);
        let err = nnue::Network::from_bytes(&bad).unwrap_err();
        assert!(err.contains("wersja"), "ver={ver}: {err}");
    }

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(nnue::Network::from_bytes(&bad_magic).is_err());
    for cut in [0usize, 27, 28] {
        assert!(
            nnue::Network::from_bytes(&bytes[..cut]).is_err(),
            "cut={cut}"
        );
    }
    for cut in [bytes.len() - 1, bytes.len() - 2, 40] {
        let err = nnue::Network::from_bytes(&bytes[..cut]).unwrap_err();
        assert!(err.contains("rozmiar"), "cut={cut}: {err}");
    }
    let mut too_long = bytes.clone();
    too_long.push(0);
    assert!(nnue::Network::from_bytes(&too_long).is_err());

    let mut bad_crc = bytes.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x20;
    assert!(
        nnue::Network::from_bytes(&bad_crc)
            .unwrap_err()
            .contains("suma")
    );
    let mut bad_crc_header = bytes.clone();
    bad_crc_header[24] ^= 1;
    assert!(
        nnue::Network::from_bytes(&bad_crc_header)
            .unwrap_err()
            .contains("suma")
    );

    for (off, name) in [(12usize, "scale"), (16, "qa"), (20, "qb")] {
        for v in [0u32, (-1i32) as u32, (-1000i32) as u32] {
            let mut bad = bytes.clone();
            set_u32(&mut bad, off, v);
            refresh_crc(&mut bad);
            assert!(nnue::Network::from_bytes(&bad).is_err(), "{name}={v}");
        }
    }
    for (off, name) in [(16usize, "qa"), (20, "qb")] {
        for v in [4097u32, 1_000_000, i32::MAX as u32] {
            let mut bad = bytes.clone();
            set_u32(&mut bad, off, v);
            refresh_crc(&mut bad);
            let err = nnue::Network::from_bytes(&bad).unwrap_err();
            assert!(err.contains("poza zakresem"), "{name}={v}: {err}");
        }
    }
    // Bardzo duża dodatnia skala jest dozwolona (arytmetyka finału ma ścieżkę i128
    // i nasycenie), ale nie może panikować przy inferencji.
    let mut huge_scale = bytes.clone();
    set_u32(&mut huge_scale, 12, i32::MAX as u32);
    refresh_crc(&mut huge_scale);
    let loaded = nnue::Network::from_bytes(&huge_scale).expect("dodatnia skala");
    assert_eq!(loaded.scale, i32::MAX);
    let pos = chess::Position::startpos();
    let mut acc = nnue::AccStack::new(h, 1);
    acc.refresh(0, &pos, &loaded);
    let _ = acc.evaluate(0, pos.side_to_move(), &loaded);

    for bad_h in [0u32, 1, 3, 15, (nnue::MAX_HIDDEN + 2) as u32, u32::MAX] {
        let mut bad = bytes.clone();
        set_u32(&mut bad, 8, bad_h);
        refresh_crc(&mut bad);
        let err = nnue::Network::from_bytes(&bad).unwrap_err();
        assert!(
            err.contains("szerokość") || err.contains("parzyst"),
            "H={bad_h}: {err}"
        );
    }
}

#[test]
fn v3_output_small_matches_exact_with_small_and_large_weights() {
    let us: Vec<i16> = vec![
        0,
        -50,
        60,
        255,
        300,
        i16::MAX,
        i16::MIN,
        127,
        -1,
        64,
        200,
        17,
        5,
        80,
        -127,
        121,
    ];
    let them: Vec<i16> = vec![
        255,
        254,
        0,
        -127,
        127,
        100,
        -60,
        i16::MIN,
        i16::MAX,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ];
    let net = nnue::random_network_v3(16, 21);
    assert!(net.small_output_weights());
    for bucket in 0..nnue::OUTPUT_BUCKETS {
        assert_eq!(
            net.output_small_with_bucket(&us, &them, bucket),
            net.output_with_bucket(&us, &them, bucket),
            "małe wagi, kubełek {bucket}"
        );
    }
    assert_eq!(net.output_small(&us, &them), net.output(&us, &them));
    assert_eq!(
        net.output_small_with_bucket(&us, &them, 0),
        net.output_small(&us, &them)
    );

    let h = 4;
    let mut s = v3_slabs(h, 23);
    s.w1[0] = 200;
    let duze = build_v3(&s, h).unwrap();
    assert!(!duze.small_output_weights());
    let us4 = &us[..h];
    let them4 = &them[..h];
    for bucket in 0..nnue::OUTPUT_BUCKETS {
        assert_eq!(
            duze.output_small_with_bucket(us4, them4, bucket),
            duze.output_with_bucket(us4, them4, bucket),
            "duże wagi, kubełek {bucket}"
        );
    }
    assert_eq!(duze.output_small(us4, them4), duze.output(us4, them4));
    // QA > 255 wyłącza szybką ścieżkę, ale wynik pozostaje identyczny.
    let mut s_qa = v3_slabs(h, 29);
    s_qa.w1[1] = -120;
    let duze_qa = nnue::Network::from_v3_weights(
        h, 400, 256, 64, &s_qa.w0, &s_qa.b0, &s_qa.w1, &s_qa.b1, &s_qa.w2, &s_qa.b2, &s_qa.w3,
        &s_qa.b3,
    )
    .unwrap();
    assert!(!duze_qa.small_output_weights());
    for bucket in 0..nnue::OUTPUT_BUCKETS {
        assert_eq!(
            duze_qa.output_small_with_bucket(us4, them4, bucket),
            duze_qa.output_with_bucket(us4, them4, bucket),
            "QA=256, kubełek {bucket}"
        );
    }
}

#[test]
fn v2_pairwise_network_remains_backwards_compatible() {
    let h = 16;
    let net = nnue::Network {
        hidden: h,
        pairwise: true,
        scale: 400,
        qa: 255,
        qb: 64,
        w0: (0..nnue::INPUTS * h)
            .map(|i| ((i * 17) % 121) as i16 - 60)
            .collect::<Vec<i16>>()
            .into(),
        b0: (0..h).map(|i| (i as i16) - 8).collect(),
        w1: (0..h).map(|i| ((i * 29) % 121) as i16 - 60).collect(),
        b1: 123,
        v3: None,
        v4: None,
    };
    assert!(net.small_output_weights());
    let bytes = net.to_bytes();
    assert_eq!(u32_at(&bytes, 4), nnue::FORMAT_VERSION_PAIRWISE);
    assert_eq!(bytes.len(), 28 + 2 * (nnue::INPUTS * h + h + h) + 4);
    let loaded = nnue::Network::from_bytes(&bytes).unwrap();
    assert_eq!(loaded, net);
    assert!(loaded.pairwise);
    assert!(loaded.v3.is_none());
    assert_eq!(loaded.to_bytes(), bytes);

    for fen in [
        chess::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    ] {
        let pos = chess::Position::from_fen(fen).unwrap();
        let mut acc = nnue::AccStack::new(h, 1);
        acc.refresh(0, &pos, &net);
        let us = acc.get(0, pos.side_to_move()).to_vec();
        let them = acc.get(0, !pos.side_to_move()).to_vec();
        assert_eq!(
            net.output_small(&us, &them),
            net.output(&us, &them),
            "{fen}"
        );
        assert_eq!(
            net.output_with_bucket(&us, &them, 7),
            net.output(&us, &them),
            "{fen}: v2 ignoruje kubełek"
        );
        assert_eq!(
            acc.evaluate(0, pos.side_to_move(), &net),
            net.output(&us, &them),
            "{fen}"
        );
    }

    // Ręcznie policzona ewaluacja pairwise H=2: w1[0] dla strony na ruchu, w1[1]
    // dla przeciwnej.
    let tiny = nnue::Network {
        hidden: 2,
        pairwise: true,
        scale: 400,
        qa: 255,
        qb: 64,
        w0: vec![0; nnue::INPUTS * 2].into(),
        b0: vec![0; 2],
        w1: vec![2, -3],
        b1: 10,
        v3: None,
        v4: None,
    };
    assert_eq!(tiny.output(&[300, 300], &[0, 0]), 12);
    assert_eq!(tiny.output_small(&[300, 300], &[0, 0]), 12);
    assert_eq!(tiny.output(&[0, 0], &[300, 300]), -18);
    assert_eq!(tiny.output_small(&[0, 0], &[300, 300]), -18);
}

#[test]
fn output_bucket_saturates_above_32_pieces() {
    for n in [33usize, 34, 40, 64, 1000, usize::MAX / 2, usize::MAX] {
        assert_eq!(nnue::output_bucket(n), nnue::OUTPUT_BUCKETS - 1, "n={n}");
    }
}

#[test]
fn king_bucket_and_feature_v3_match_reference_table() {
    use chess::{Color, Piece, PieceType, Square};
    let b = |f: u8, r: u8| nnue::king_bucket(Color::White, Square::new(f, r));
    assert_eq!(
        [
            b(0, 0),
            b(1, 0),
            b(2, 0),
            b(3, 0),
            b(4, 0),
            b(5, 0),
            b(6, 0),
            b(7, 0)
        ],
        [0, 1, 2, 3, 3, 2, 1, 0],
        "1. linia: lustro plików"
    );
    assert_eq!(
        [
            b(0, 1),
            b(1, 1),
            b(2, 1),
            b(3, 1),
            b(4, 1),
            b(5, 1),
            b(6, 1),
            b(7, 1)
        ],
        [4, 4, 5, 5, 5, 5, 4, 4],
        "2. linia"
    );
    for f in 0..8 {
        assert_eq!(b(f, 2), 6, "3. linia plik {f}");
        assert_eq!(b(f, 3), 7, "4. linia plik {f}");
        assert_eq!(b(f, 7), 7, "8. linia plik {f}");
    }
    let kb = |f: u8, r: u8| nnue::king_bucket(Color::Black, Square::new(f, r));
    for f in 0..8 {
        assert_eq!(kb(f, 7), b(f, 0), "czarne króle odbite pionowo");
        assert_eq!(kb(f, 6), b(f, 1));
        assert_eq!(kb(f, 0), 7);
    }

    let white_pawn = Piece::new(Color::White, PieceType::Pawn);
    let black_pawn = Piece::new(Color::Black, PieceType::Pawn);
    let e2 = Square::new(4, 1);
    let e7 = Square::new(4, 6);
    // Biały pion e2 z perspektywy białych: cecha 12.
    assert_eq!(nnue::feature(Color::White, white_pawn, e2), 12);
    // Król d1 (kubełek 3, flip 0) vs e1 (kubełek 3, flip 7).
    assert_eq!(
        nnue::feature_v3(Color::White, white_pawn, e2, Square::new(3, 0)),
        3 * 768 + 12
    );
    assert_eq!(
        nnue::feature_v3(Color::White, white_pawn, e2, Square::new(4, 0)),
        3 * 768 + (12 ^ 7)
    );
    // Król a8 (kubełek 7 z perspektywy białych, flip 0).
    assert_eq!(
        nnue::feature_v3(Color::White, white_pawn, e2, Square::new(0, 7)),
        7 * 768 + 12
    );
    // Czarny pion e7 z perspektywy czarnych: cecha 12.
    assert_eq!(nnue::feature(Color::Black, black_pawn, e7), 12);
    assert_eq!(
        nnue::feature_v3(Color::Black, black_pawn, e7, Square::new(3, 7)),
        3 * 768 + 12
    );
    assert_eq!(
        nnue::feature_v3(Color::Black, black_pawn, e7, Square::new(4, 7)),
        3 * 768 + (12 ^ 7)
    );
    assert_eq!(
        nnue::feature_v3(Color::Black, black_pawn, e7, Square::new(4, 0)),
        7 * 768 + (12 ^ 7)
    );
    // Biały pion e2 z perspektywy czarnych: cecha 384 + 52 = 436.
    assert_eq!(nnue::feature(Color::Black, white_pawn, e2), 436);
    assert_eq!(
        nnue::feature_v3(Color::Black, white_pawn, e2, Square::new(3, 7)),
        3 * 768 + 436
    );
}

fn panic_message(f: impl FnOnce()) -> String {
    let payload =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("oczekiwano paniki");
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default()
}

#[test]
fn v3_pairwise_products_runtime_bounds_guard() {
    // Dokładna długość graniczna: half=3 wymaga buforów długości 6.
    let us = [10i16, 20, 30, 40, 50, 60];
    let them = [70i16, 80, 90, 100, 110, 120];
    let mut out = [0i32; 6];
    nnue::simd::v3_pairwise_products(&us, &them, 3, 255, &mut out);
    assert_eq!(out, [400, 1000, 1800, 7000, 8800, 10800]);

    // Przycinanie QA również na granicy.
    let us_c = [300i16, -5, 100, 200, 255, 50];
    let them_c = [-1i16, 300, 0, 255, 40, 90];
    let mut out_c = [0i32; 6];
    nnue::simd::v3_pairwise_products(&us_c, &them_c, 3, 255, &mut out_c);
    assert_eq!(out_c, [255 * 200, 0, 100 * 50, 0, 255 * 40, 0]);

    let msg = panic_message(|| {
        let mut out = [0i32; 8];
        nnue::simd::v3_pairwise_products(&[0i16; 7], &[0i16; 8], 4, 255, &mut out);
    });
    assert!(
        msg.contains("v3_pairwise_products") && msg.contains("us=7"),
        "{msg}"
    );

    let msg = panic_message(|| {
        let mut out = [0i32; 8];
        nnue::simd::v3_pairwise_products(&[0i16; 8], &[0i16; 7], 4, 255, &mut out);
    });
    assert!(
        msg.contains("v3_pairwise_products") && msg.contains("them=7"),
        "{msg}"
    );

    let msg = panic_message(|| {
        let mut out = [0i32; 7];
        nnue::simd::v3_pairwise_products(&[0i16; 8], &[0i16; 8], 4, 255, &mut out);
    });
    assert!(
        msg.contains("v3_pairwise_products") && msg.contains("out=7"),
        "{msg}"
    );

    let msg = panic_message(|| {
        let mut out = [0i32; 8];
        nnue::simd::v3_pairwise_products(&[0i16; 8], &[0i16; 8], 1_000_000, 255, &mut out);
    });
    assert!(
        msg.contains("v3_pairwise_products") && msg.contains("half=1000000"),
        "{msg}"
    );

    // Ekstremalne half nie może przepełnić komunikatu błędu (saturating_mul).
    let msg = panic_message(|| {
        let mut out = [0i32; 2];
        nnue::simd::v3_pairwise_products(&[0i16; 2], &[0i16; 2], usize::MAX, 255, &mut out);
    });
    assert!(
        msg.contains("v3_pairwise_products") && msg.contains("half="),
        "{msg}"
    );
}

#[test]
fn v3_output_panics_on_short_accumulators_at_runtime() {
    let net = nnue::random_network_v3(4, 31);
    let h = net.hidden;
    assert_eq!(h, 4);
    let good = [10i16; 4];
    let short = [10i16; 3];

    for msg in [
        panic_message(|| {
            let _ = net.output(&[], &good);
        }),
        panic_message(|| {
            let _ = net.output(&good, &short);
        }),
    ] {
        assert!(
            msg.contains("output_v3") && msg.contains("H = 4"),
            "output: {msg}"
        );
    }

    let msg = panic_message(|| {
        let _ = net.output_small(&short, &good);
    });
    assert!(
        msg.contains("output_v3") && msg.contains("H = 4"),
        "output_small: {msg}"
    );

    let msg = panic_message(|| {
        let _ = net.output_with_bucket(&good, &short, 3);
    });
    assert!(
        msg.contains("output_v3") && msg.contains("H = 4"),
        "output_with_bucket: {msg}"
    );

    let msg = panic_message(|| {
        let _ = net.output_small_with_bucket(&[], &[], 7);
    });
    assert!(
        msg.contains("output_v3") && msg.contains("H = 4"),
        "output_small_with_bucket: {msg}"
    );

    // Poprawna długość dokładna i dłuższa niż H działa dla wszystkich ścieżek.
    for len in [h, h + 3] {
        let us = vec![100i16; len];
        let them = vec![60i16; len];
        assert_eq!(net.output_small(&us, &them), net.output(&us, &them));
        for bucket in 0..nnue::OUTPUT_BUCKETS {
            assert_eq!(
                net.output_small_with_bucket(&us, &them, bucket),
                net.output_with_bucket(&us, &them, bucket),
                "len={len} bucket={bucket}"
            );
        }
    }
}

#[test]
fn v3_output_i128_fallback_clamps_on_overflow() {
    let h = 2;
    let w0 = vec![0i16; nnue::INPUT_BUCKETS * nnue::INPUTS * h];
    let b0 = vec![0i16; h];
    let w1 = vec![32767i16; h * nnue::L1];
    let b1 = vec![0i32; nnue::L1];
    let w2 = vec![32767i16; nnue::L1 * nnue::L2];
    let b2 = vec![0i32; nnue::L2];
    let acc = [i16::MAX; 2];

    // Saturacja dodatnia: QA=QB=4096, skala=i32::MAX; jednostki L3 = 6_442_319_871,
    // więc units.checked_mul(i32::MAX) przepełnia i64 i trafia w ścieżkę i128.
    let units = 6_442_319_871i64;
    assert!(units.checked_mul(i64::from(i32::MAX)).is_none());
    let want_pos = (i128::from(units) * i128::from(i32::MAX)
        / (i128::from(4096) * i128::from(4096)))
    .clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32;
    assert_eq!(want_pos, i32::MAX);

    let w3_pos = vec![32767i16; nnue::L2 * nnue::OUTPUT_BUCKETS];
    let b3_pos = vec![i32::MAX; nnue::OUTPUT_BUCKETS];
    let net_pos = nnue::Network::from_v3_weights(
        h,
        i32::MAX,
        4096,
        4096,
        &w0,
        &b0,
        &w1,
        &b1,
        &w2,
        &b2,
        &w3_pos,
        &b3_pos,
    )
    .unwrap();
    for bucket in 0..nnue::OUTPUT_BUCKETS {
        assert_eq!(
            net_pos.output_with_bucket(&acc, &acc, bucket),
            i32::MAX,
            "bucket={bucket}"
        );
        assert_eq!(
            net_pos.output_small_with_bucket(&acc, &acc, bucket),
            i32::MAX,
            "bucket={bucket}"
        );
    }
    assert_eq!(net_pos.output(&acc, &acc), i32::MAX);
    assert_eq!(net_pos.output_small(&acc, &acc), i32::MAX);

    // Saturacja ujemna: ujemne w3 i b3 dają ujemny units, również poza i64.
    let units_neg = -6_442_450_944i64;
    assert!(units_neg.checked_mul(i64::from(i32::MAX)).is_none());
    let want_neg = (i128::from(units_neg) * i128::from(i32::MAX)
        / (i128::from(4096) * i128::from(4096)))
    .clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32;
    assert_eq!(want_neg, i32::MIN);

    let w3_neg = vec![-32768i16; nnue::L2 * nnue::OUTPUT_BUCKETS];
    let b3_neg = vec![i32::MIN; nnue::OUTPUT_BUCKETS];
    let net_neg = nnue::Network::from_v3_weights(
        h,
        i32::MAX,
        4096,
        4096,
        &w0,
        &b0,
        &w1,
        &b1,
        &w2,
        &b2,
        &w3_neg,
        &b3_neg,
    )
    .unwrap();
    for bucket in 0..nnue::OUTPUT_BUCKETS {
        assert_eq!(
            net_neg.output_with_bucket(&acc, &acc, bucket),
            i32::MIN,
            "bucket={bucket}"
        );
    }
    assert_eq!(net_neg.output(&acc, &acc), i32::MIN);
}

#[test]
fn v3_payload_layout_golden_matches_handcrafted_bytes() {
    use chess::{Color, Position, Square};

    let h = 2usize;
    let w0: Vec<i16> = (0..nnue::INPUT_BUCKETS * nnue::INPUTS * h)
        .map(|idx| {
            let bucket = idx / (nnue::INPUTS * h);
            let rem = idx % (nnue::INPUTS * h);
            let feature = rem / h;
            let hi = rem % h;
            (((bucket as i64 * 1000 + feature as i64 * 7 + hi as i64 * 31) % 113) - 56) as i16
        })
        .collect();
    let b0 = vec![7i16, -11];
    let w1: Vec<i16> = (0..h * nnue::L1)
        .map(|j| (((j as i64 * 37 + 5) % 41) - 20) as i16)
        .collect();
    let b1: Vec<i32> = (0..nnue::L1)
        .map(|o| ((o as i32 * 37) % 401) - 200)
        .collect();
    let w2: Vec<i16> = (0..nnue::L1 * nnue::L2)
        .map(|j| (((j as i64 * 53 + 9) % 43) - 21) as i16)
        .collect();
    let b2: Vec<i32> = (0..nnue::L2)
        .map(|o| ((o as i32 * 53) % 503) - 251)
        .collect();
    let w3: Vec<i16> = (0..nnue::L2 * nnue::OUTPUT_BUCKETS)
        .map(|j| (((j as i64 * 71 + 13) % 47) - 23) as i16)
        .collect();
    let b3: Vec<i32> = (0..nnue::OUTPUT_BUCKETS)
        .map(|k| ((k as i32 * 71) % 307) - 153)
        .collect();

    let mut payload = Vec::new();
    for &x in &w0 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &b0 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &w1 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &b1 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &w2 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &b2 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &w3 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &b3 {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    let mut bytes = Vec::with_capacity(28 + payload.len());
    bytes.extend_from_slice(b"PZNN");
    for v in [3u32, h as u32, 400, 255, 64, nnue::crc32(&payload)] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.extend_from_slice(&payload);
    let net = nnue::Network::from_bytes(&bytes).expect("ręcznie złożony PZNN v3");

    let rel_sq = |persp: Color, sq: Square| -> usize {
        if persp == Color::White {
            sq.idx()
        } else {
            sq.idx() ^ 56
        }
    };
    let indep_accum = |pos: &Position, persp: Color| -> Vec<i16> {
        let rel_k = rel_sq(persp, pos.king_sq(persp));
        let bucket = nnue::BUCKET_LAYOUT[(rel_k / 8) * 4 + (rel_k % 8).min(7 - rel_k % 8)];
        let flip = if rel_k % 8 > 3 { 7 } else { 0 };
        let mut acc = b0.clone();
        let mut occ = pos.occupied();
        while occ != 0 {
            let bit = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            let sq = Square(bit as u8);
            let p = pos.piece_on(sq).expect("zajęte pole");
            let feature =
                (if p.color != persp { 384 } else { 0 }) + 64 * p.kind.idx() + rel_sq(persp, sq);
            let idx = bucket * nnue::INPUTS + (feature ^ flip);
            for (hi, a) in acc.iter_mut().enumerate() {
                *a = a.wrapping_add(w0[idx * h + hi]);
            }
        }
        acc
    };
    let ref_output = |us: &[i16], them: &[i16], bucket: usize| -> i32 {
        let (qa, qb) = (255i64, 64i64);
        let s = qa * qb;
        let clamp_qa = |x: i16| i64::from(x).clamp(0, qa);
        let mut p = vec![0i64; h];
        let half = h / 2;
        for j in 0..half {
            p[j] = clamp_qa(us[j]) * clamp_qa(us[j + half]);
            p[half + j] = clamp_qa(them[j]) * clamp_qa(them[j + half]);
        }
        let screlu = |z: i64| -> i64 {
            let y = z.clamp(0, s);
            (y * y) / s
        };
        let mut a1 = [0i64; nnue::L1];
        for o in 0..nnue::L1 {
            let dot: i64 = (0..h).map(|i| p[i] * i64::from(w1[i * nnue::L1 + o])).sum();
            a1[o] = screlu(dot / qa + i64::from(b1[o]));
        }
        let mut a2 = [0i64; nnue::L2];
        for o in 0..nnue::L2 {
            let dot: i64 = (0..nnue::L1)
                .map(|i| a1[i] * i64::from(w2[i * nnue::L2 + o]))
                .sum();
            a2[o] = screlu(dot / qb + i64::from(b2[o]));
        }
        let k = bucket.min(nnue::OUTPUT_BUCKETS - 1);
        let dot: i64 = (0..nnue::L2)
            .map(|i| a2[i] * i64::from(w3[i * nnue::OUTPUT_BUCKETS + k]))
            .sum();
        let z = dot / qb + i64::from(b3[k]);
        let scaled = i128::from(z) * 400 / (i128::from(qa) * i128::from(qb));
        scaled.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    };

    let fens = [
        chess::STARTPOS_FEN,
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
        "r4k2/8/8/8/8/8/8/4K2R w - - 0 1",
    ];
    let mut acc = nnue::AccStack::new(h, 1);
    for fen in fens {
        let pos = Position::from_fen(fen).unwrap();
        acc.refresh(0, &pos, &net);
        for persp in Color::ALL {
            assert_eq!(
                acc.get(0, persp),
                indep_accum(&pos, persp).as_slice(),
                "akumulator {fen} {persp:?}"
            );
        }
        let us = indep_accum(&pos, pos.side_to_move());
        let them = indep_accum(&pos, !pos.side_to_move());
        for bucket in 0..nnue::OUTPUT_BUCKETS {
            let want = ref_output(&us, &them, bucket);
            assert_eq!(
                net.output_with_bucket(&us, &them, bucket),
                want,
                "golden {fen} bucket={bucket}"
            );
            assert_eq!(
                net.output_small_with_bucket(&us, &them, bucket),
                want,
                "golden small {fen} bucket={bucket}"
            );
        }
        let bucket = nnue::output_bucket(pos.occupied().count_ones() as usize);
        assert_eq!(
            net.output(&us, &them),
            ref_output(&us, &them, 0),
            "golden output {fen}"
        );
        assert_eq!(
            acc.evaluate(0, pos.side_to_move(), &net),
            ref_output(&us, &them, bucket),
            "golden AccStack {fen}"
        );
    }
}

fn ref_output_v4(us: &[i16], them: &[i16], net: &nnue::Network, bucket: usize) -> i32 {
    let v = net.v4.as_ref().unwrap();
    let h = net.hidden;
    let h2 = h / 2;
    let k = bucket.min(nnue::OUTPUT_BUCKETS - 1);
    let w1 = &v.w1[k * h..(k + 1) * h];
    let qa = i64::from(net.qa.max(0));
    let mut sum = 0i64;
    for j in 0..h2 {
        let ux = i64::from(us[j]).clamp(0, qa);
        let uy = i64::from(us[j + h2]).clamp(0, qa);
        sum += ux * uy * i64::from(w1[j]);
        let tx = i64::from(them[j]).clamp(0, qa);
        let ty = i64::from(them[j + h2]).clamp(0, qa);
        sum += tx * ty * i64::from(w1[h2 + j]);
    }
    let out = if net.qa == 0 {
        i128::from(v.b1[k])
    } else {
        i128::from(sum / i64::from(net.qa) + i64::from(v.b1[k]))
    };
    let denom = i128::from(net.qa) * i128::from(net.qb);
    if denom == 0 {
        0
    } else {
        (out * i128::from(net.scale) / denom).clamp(i128::from(i32::MIN), i128::from(i32::MAX))
            as i32
    }
}

#[test]
fn v4_round_trip_and_header_validation() {
    for h in [2usize, 16, 64] {
        let net = nnue::random_network_v4(h, 42 + h as u64);
        assert!(net.has_king_buckets());
        assert!(net.v4.is_some());
        assert!(net.v3.is_none());
        assert!(net.small_output_weights());
        assert!(format!("{net:?}").contains("v4"));

        let bytes = net.to_bytes();
        assert_eq!(u32_at(&bytes, 4), nnue::FORMAT_VERSION_V4, "H={h}");
        assert_eq!(u32_at(&bytes, 8) as usize, h, "H={h}");
        assert_eq!(
            bytes.len(),
            28 + 2 * (nnue::INPUT_BUCKETS * nnue::INPUTS * h + h + nnue::OUTPUT_BUCKETS * h)
                + 4 * nnue::OUTPUT_BUCKETS,
            "H={h}"
        );
        let loaded = nnue::Network::from_bytes(&bytes).expect("poprawny plik v4");
        assert_eq!(loaded, net, "H={h}");
        assert_eq!(loaded.to_bytes(), bytes, "H={h}");

        // Zły CRC, ucięty payload, nieparzyste/zerowe H, złe stałe.
        let mut bad_crc = bytes.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x10;
        assert!(nnue::Network::from_bytes(&bad_crc).is_err(), "CRC H={h}");
        assert!(
            nnue::Network::from_bytes(&bytes[..bytes.len() - 2]).is_err(),
            "ucięty H={h}"
        );
        let mut bad_h = bytes.clone();
        set_u32(&mut bad_h, 8, (h + 1) as u32);
        refresh_crc(&mut bad_h);
        assert!(
            nnue::Network::from_bytes(&bad_h).is_err(),
            "nieparzyste H={}",
            h + 1
        );
        let mut zero_h = bytes.clone();
        set_u32(&mut zero_h, 8, 0);
        refresh_crc(&mut zero_h);
        assert!(nnue::Network::from_bytes(&zero_h).is_err(), "H=0");
        for off in [12usize, 16, 20] {
            let mut bad_q = bytes.clone();
            set_u32(&mut bad_q, off, 0);
            refresh_crc(&mut bad_q);
            assert!(
                nnue::Network::from_bytes(&bad_q).is_err(),
                "zero constant off={off}"
            );
        }
    }

    // Konstruktory odrzucają złe długości i nieparzyste H.
    let h = 4;
    let w0 = vec![0i16; nnue::INPUT_BUCKETS * nnue::INPUTS * h];
    let b0 = vec![0i16; h];
    let w1 = vec![0i16; nnue::OUTPUT_BUCKETS * h];
    let b1 = vec![0i32; nnue::OUTPUT_BUCKETS];
    assert!(nnue::Network::v4(h, &w0, &b0, &w1, &b1).is_ok());
    assert!(nnue::Network::v4(3, &w0, &b0, &w1, &b1).is_err());
    assert!(nnue::Network::v4(h, &w0[1..], &b0, &w1, &b1).is_err());
    assert!(nnue::Network::v4(h, &w0, &b0[1..], &w1, &b1).is_err());
    assert!(nnue::Network::v4(h, &w0, &b0, &w1[1..], &b1).is_err());
    assert!(nnue::Network::v4(h, &w0, &b0, &w1, &b1[1..]).is_err());
}

#[test]
fn v4_output_matches_reference_across_buckets_and_weights() {
    for h in [2usize, 4, 16, 32, 64, 256] {
        let net = nnue::random_network_v4(h, 0xBEEF ^ h as u64);
        let us: Vec<i16> = (0..h)
            .map(|i| (((i as i32 * 73 + 19) % 401) - 100) as i16)
            .collect();
        let them: Vec<i16> = (0..h)
            .map(|i| (((i as i32 * 53 + 11) % 401) - 100) as i16)
            .collect();
        assert!(net.small_output_weights(), "H={h}");
        for bucket in 0..nnue::OUTPUT_BUCKETS {
            let want = ref_output_v4(&us, &them, &net, bucket);
            assert_eq!(
                net.output_with_bucket(&us, &them, bucket),
                want,
                "H={h} bucket={bucket}"
            );
            assert_eq!(
                net.output_small_with_bucket(&us, &them, bucket),
                want,
                "small H={h} bucket={bucket}"
            );
        }
        assert_eq!(
            net.output(&us, &them),
            ref_output_v4(&us, &them, &net, 0),
            "output H={h}"
        );
        assert_eq!(
            net.output_small(&us, &them),
            ref_output_v4(&us, &them, &net, 0),
            "output_small H={h}"
        );
    }

    // Duże wagi w1 (poza ±127) wyłączają small_output_weights, wynik dalej dokładny
    // (AccStack::evaluate i output_with_bucket wybierają ścieżkę ogólną).
    let h = 16;
    let mut net = nnue::random_network_v4(h, 99);
    net.v4.as_mut().unwrap().w1[0] = 500;
    assert!(!net.small_output_weights());
    let us: Vec<i16> = (0..h).map(|i| (i as i16) * 20 - 80).collect();
    let them: Vec<i16> = (0..h).map(|i| 255 - (i as i16) * 15).collect();
    for bucket in 0..nnue::OUTPUT_BUCKETS {
        let want = ref_output_v4(&us, &them, &net, bucket);
        assert_eq!(net.output_with_bucket(&us, &them, bucket), want);
    }
    let pos = chess::Position::startpos();
    let mut acc = nnue::AccStack::new(h, 1);
    acc.refresh(0, &pos, &net);
    let eval_fallback = acc.evaluate(0, pos.side_to_move(), &net);
    let want_fallback = ref_output_v4(
        acc.get(0, pos.side_to_move()),
        acc.get(0, !pos.side_to_move()),
        &net,
        nnue::output_bucket(32),
    );
    assert_eq!(eval_fallback, want_fallback);
}

#[test]
fn v4_lazy_accumulator_finny_copy_up_and_output_buckets_match_refresh() {
    let net = nnue::random_network_v4(32, 77);
    let fens = [
        chess::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    ];
    let mut acc = nnue::AccStack::new(net.hidden, 64);
    let mut fresh = nnue::AccStack::new(net.hidden, 1);
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    for fen in fens {
        let mut pos = chess::Position::from_fen(fen).unwrap();
        acc.refresh(0, &pos, &net);
        let mut ply = 0usize;
        while ply < 40 {
            if !pos.in_check() && ply % 9 == 4 {
                acc.copy_up(ply);
                pos.do_null_move();
                ply += 1;
            } else {
                let moves = chess::generate_legal(&pos);
                if moves.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let m = moves.as_slice()[(rng % moves.len() as u64) as usize];
                let d = nnue::move_delta(&pos, m);
                acc.apply(ply, &d, &net);
                pos.do_move(m);
                ply += 1;
            }
            fresh.refresh(0, &pos, &net);
            assert_eq!(
                acc.evaluate(ply, pos.side_to_move(), &net),
                fresh.evaluate(0, pos.side_to_move(), &net),
                "{fen} ply={ply} {}",
                pos.to_fen()
            );
            for c in chess::Color::ALL {
                assert_eq!(acc.get(ply, c), fresh.get(0, c), "{fen} ply={ply}");
            }
        }
    }

    // Zależność oceny od kubełka materiałowego (2 vs 32 bierki).
    let mut net_b = nnue::random_network_v4(4, 15);
    let v4 = net_b.v4.as_mut().unwrap();
    v4.w1.fill(0);
    v4.b1 = [100, 200, 300, 400, 500, 600, 700, 800];
    let pos_2 = chess::Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let pos_32 = chess::Position::startpos();
    let mut a = nnue::AccStack::new(4, 1);
    a.refresh(0, &pos_2, &net_b);
    let e2 = a.evaluate(0, pos_2.side_to_move(), &net_b);
    a.refresh(0, &pos_32, &net_b);
    let e32 = a.evaluate(0, pos_32.side_to_move(), &net_b);
    assert_eq!(e2, 100 * 400 / (255 * 64));
    assert_eq!(e32, 800 * 400 / (255 * 64));
    assert_ne!(e2, e32);
}

#[test]
fn v4_handles_extreme_and_zero_quantization_without_panicking() {
    let h = 2;
    let net_max = nnue::Network::from_v4_weights(
        h,
        i32::MAX,
        i32::MAX,
        1,
        &vec![0i16; nnue::INPUT_BUCKETS * nnue::INPUTS * h],
        &vec![0i16; h],
        &vec![32767i16; nnue::OUTPUT_BUCKETS * h],
        &[i32::MAX; nnue::OUTPUT_BUCKETS],
    )
    .unwrap();
    assert_eq!(net_max.output(&[30000, 30000], &[30000, 30000]), i32::MAX);

    let net_zero = nnue::Network {
        hidden: h,
        pairwise: true,
        scale: i32::MAX,
        qa: 0,
        qb: 0,
        w0: vec![0; nnue::INPUT_BUCKETS * nnue::INPUTS * h].into(),
        b0: vec![0; h],
        w1: Vec::new(),
        b1: 0,
        v3: None,
        v4: Some(Box::new(nnue::V4Weights {
            w1: vec![32767; nnue::OUTPUT_BUCKETS * h],
            b1: [i32::MAX; nnue::OUTPUT_BUCKETS],
        })),
    };
    assert_eq!(net_zero.output(&[30000, 30000], &[30000, 30000]), 0);
}

#[test]
fn v5_round_trip_and_header_validation() {
    for h in [2usize, 16, 64] {
        let mut s = 0x517C_C1B7_2722_0A95u64 ^ h as u64;
        let mut next = |lim: i32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % (2 * lim as u64 + 1)) as i32) - lim
        };
        let w0: Vec<i16> = (0..nnue::INPUTS * h).map(|_| next(60) as i16).collect();
        let b0: Vec<i16> = (0..h).map(|_| next(40) as i16).collect();
        let w1: Vec<i16> = (0..nnue::OUTPUT_BUCKETS * h)
            .map(|_| next(100) as i16)
            .collect();
        let b1: Vec<i32> = (0..nnue::OUTPUT_BUCKETS).map(|_| next(5000)).collect();

        let net = nnue::Network::v5(h, &w0, &b0, &w1, &b1).unwrap();
        assert!(!net.has_king_buckets(), "H={h}");
        assert!(net.has_output_buckets(), "H={h}");
        assert!(net.v4.is_some(), "H={h}");
        assert!(net.v3.is_none(), "H={h}");
        assert!(format!("{net:?}").starts_with("Network(v5 "), "{net:?}");

        let bytes = net.to_bytes();
        assert_eq!(u32_at(&bytes, 4), nnue::FORMAT_VERSION_V5, "H={h}");
        assert_eq!(u32_at(&bytes, 8) as usize, h, "H={h}");
        let loaded = nnue::Network::from_bytes(&bytes).unwrap();
        assert_eq!(loaded, net, "H={h}");
        assert!(!loaded.has_king_buckets(), "H={h}");
        assert!(loaded.has_output_buckets(), "H={h}");

        // Zły CRC zostaje odrzucony.
        let mut bad_crc = bytes.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x01;
        assert!(nnue::Network::from_bytes(&bad_crc).is_err(), "H={h}");

        // Zła długość payloadu zostaje odrzucona.
        assert!(
            nnue::Network::from_bytes(&bytes[..bytes.len() - 2]).is_err(),
            "H={h}"
        );
    }

    // Błędne długości wag i nieparzyste H.
    assert!(nnue::Network::v5(3, &[], &[], &[], &[]).is_err());
    assert!(
        nnue::Network::v5(
            4,
            &vec![0i16; nnue::INPUT_BUCKETS * nnue::INPUTS * 4],
            &[0i16; 4],
            &[0i16; nnue::OUTPUT_BUCKETS * 4],
            &[0i32; nnue::OUTPUT_BUCKETS],
        )
        .is_err()
    );
}

#[test]
fn v5_incremental_matches_refresh_and_uses_output_buckets() {
    let h = 32;
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |lim: i32| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s % (2 * lim as u64 + 1)) as i32) - lim
    };
    let w0: Vec<i16> = (0..nnue::INPUTS * h).map(|_| next(60) as i16).collect();
    let b0: Vec<i16> = (0..h).map(|_| next(40) as i16).collect();
    let w1: Vec<i16> = (0..nnue::OUTPUT_BUCKETS * h)
        .map(|_| next(100) as i16)
        .collect();
    let b1: Vec<i32> = (0..nnue::OUTPUT_BUCKETS).map(|_| next(5000)).collect();
    let net = nnue::Network::v5(h, &w0, &b0, &w1, &b1).unwrap();
    assert!(net.small_output_weights());

    for fen in [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ] {
        let mut pos = chess::Position::from_fen(fen).unwrap();
        let mut acc = nnue::AccStack::new(h, 64);
        let mut fresh = nnue::AccStack::new(h, 1);
        acc.refresh(0, &pos, &net);
        let mut ply = 0usize;
        for step in 0..24 {
            if step == 4 && !pos.in_check() {
                let mut null_pos = pos.clone();
                null_pos.do_null_move();
                acc.copy_up(ply);
                ply += 1;
                fresh.refresh(0, &null_pos, &net);
                assert_eq!(
                    acc.evaluate(ply, null_pos.side_to_move(), &net),
                    fresh.evaluate(0, null_pos.side_to_move(), &net),
                    "null {fen} ply={ply}"
                );
                pos = null_pos;
                continue;
            }
            let moves = chess::generate_legal(&pos);
            if moves.is_empty() {
                break;
            }
            let idx = ((s >> 8) as usize) % moves.len();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let m = moves.as_slice()[idx];
            let delta = nnue::move_delta(&pos, m);
            pos.do_move(m);
            acc.apply(ply, &delta, &net);
            ply += 1;
            fresh.refresh(0, &pos, &net);
            let stm = pos.side_to_move();
            let got = acc.evaluate(ply, stm, &net);
            let want = fresh.evaluate(0, stm, &net);
            assert_eq!(got, want, "{fen} ply={ply} m={m:?}");
            let pc = pos.occupied().count_ones() as usize;
            let bucket = nnue::output_bucket(pc);
            assert_eq!(
                got,
                net.output_with_bucket(fresh.get(0, stm), fresh.get(0, !stm), bucket),
                "output_with_bucket {fen} ply={ply} pc={pc} bucket={bucket}"
            );
        }
    }

    // Zależność oceny v5 od kubełka materiałowego (2 vs 32 bierki).
    let net_b = nnue::Network::v5(
        4,
        &vec![0i16; nnue::INPUTS * 4],
        &[0i16; 4],
        &[0i16; nnue::OUTPUT_BUCKETS * 4],
        &[100, 200, 300, 400, 500, 600, 700, 800],
    )
    .unwrap();
    let pos_2 = chess::Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let pos_32 = chess::Position::startpos();
    let mut a = nnue::AccStack::new(4, 1);
    a.refresh(0, &pos_2, &net_b);
    assert_eq!(
        a.evaluate(0, pos_2.side_to_move(), &net_b),
        100 * 400 / (255 * 64)
    );
    a.refresh(0, &pos_32, &net_b);
    assert_eq!(
        a.evaluate(0, pos_32.side_to_move(), &net_b),
        800 * 400 / (255 * 64)
    );
}
