//! Testy sondowania Syzygy na prawdziwych plikach z `data/syzygy` (albo z `SYZYGY_PATH`);
//! pomijane, gdy tablic nie ma.

use chess::{MoveKind, Position, generate_legal};
use engine::syzygy::Tablebase;

fn tb() -> Option<Tablebase> {
    let dir = std::env::var("SYZYGY_PATH")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/syzygy").into());
    Tablebase::open(&dir)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Losowa legalna pozycja o podanym materiale, np. "KQvK" (piony tylko na rzędach 2–7).
fn random_position(material: &str, rng: &mut Rng) -> Position {
    let (w, b) = material.split_once('v').unwrap();
    loop {
        let mut board = [' '; 64];
        let mut ok = true;
        for (white, pieces) in [(true, w), (false, b)] {
            for ch in pieces.chars() {
                let sq = (rng.next() % 64) as usize;
                let rank = sq / 8;
                if board[sq] != ' ' || (ch == 'P' && (rank == 0 || rank == 7)) {
                    ok = false;
                    break;
                }
                board[sq] = if white { ch } else { ch.to_ascii_lowercase() };
            }
        }
        if !ok {
            continue;
        }
        let mut fen = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match board[rank * 8 + file] {
                    ' ' => empty += 1,
                    c => {
                        if empty > 0 {
                            fen.push_str(&empty.to_string());
                            empty = 0;
                        }
                        fen.push(c);
                    }
                }
            }
            if empty > 0 {
                fen.push_str(&empty.to_string());
            }
            if rank > 0 {
                fen.push('/');
            }
        }
        fen.push_str(if rng.next().is_multiple_of(2) {
            " w - - 0 1"
        } else {
            " b - - 0 1"
        });
        // Strona nie na ruchu nie może być w szachu.
        if let Ok(p) = Position::from_fen(&fen) {
            let mut flipped = fen.clone();
            let n = flipped.len();
            let stm = if fen.contains(" w ") { "b" } else { "w" };
            flipped.replace_range(n - 9..n - 8, stm);
            if Position::from_fen(&flipped).is_ok_and(|q| !q.in_check()) {
                return p;
            }
        }
    }
}

#[test]
fn kqk_is_a_win_for_the_queen_side() {
    let Some(tb) = tb() else { return };
    let mut pos = Position::from_fen("8/8/8/8/8/2k5/8/K2Q4 w - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&mut pos), Some(2));
    let mut pos = Position::from_fen("8/8/8/8/8/2k5/8/K2Q4 b - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&mut pos), Some(-2));
    // Pat: czarny król w rogu bez ruchów.
    let mut pos = Position::from_fen("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&mut pos), Some(0), "pat");
    // Roszada w pozycji: tablice jej nie obejmują.
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
    assert_eq!(tb.probe_wdl(&mut pos), None);
}

/// WDL musi się zgadzać z minimaksem po ruchach (bicia prowadzą do mniejszych tablic).
fn check_wdl_consistency(material: &str, samples: usize) {
    let Some(tb) = tb() else { return };
    let mut rng = Rng(0x5EED + material.len() as u64);
    let mut checked = 0;
    for _ in 0..samples {
        let mut pos = random_position(material, &mut rng);
        let Some(wdl) = tb.probe_wdl(&mut pos) else {
            continue;
        };
        let list = generate_legal(&pos);
        if list.is_empty() {
            let expected = if pos.in_check() { -2 } else { 0 };
            assert_eq!(wdl, expected, "{} bez ruchów", pos.to_fen());
            continue;
        }
        // Porównujemy znak (wygrana / remis / przegrana): przeklęte wygrane zależą od licznika.
        let mut best = -2;
        for &m in list.iter() {
            pos.do_move(m);
            let child = if generate_legal(&pos).is_empty() {
                Some(if pos.in_check() { -2 } else { 0 })
            } else {
                tb.probe_wdl(&mut pos)
            };
            pos.undo_move(m);
            let promo = m.kind() == MoveKind::Promotion;
            let Some(c) = child else {
                // Promocja może prowadzić do materiału bez tablicy tylko poza zakresem.
                assert!(promo, "{}: dziecko {m:?} bez tablicy", pos.to_fen());
                continue;
            };
            best = best.max(-c);
        }
        assert_eq!(
            wdl.signum(),
            best.signum(),
            "{}: WDL {wdl}, z potomków {best}",
            pos.to_fen()
        );
        checked += 1;
    }
    assert!(
        checked > samples / 2,
        "{material}: zbyt mało sprawdzonych pozycji ({checked})"
    );
}

#[test]
fn wdl_is_consistent_with_children_pieceless() {
    for m in [
        "KQvK", "KRvK", "KBvK", "KNvK", "KQvKR", "KRvKB", "KRvKN", "KBBvK", "KBNvK", "KNNvK",
        "KQQvK", "KQRvK", "KRRvK", "KQvKQ", "KRvKR", "KBvKN", "KQBvK",
    ] {
        check_wdl_consistency(m, 1000);
    }
}

#[test]
fn wdl_is_consistent_with_children_with_pawns() {
    for m in [
        "KPvK", "KBPvK", "KNPvK", "KRPvK", "KPPvK", "KPvKP", "KPvKB", "KRvKP", "KQvKP", "KRPvKR",
        "KPPvKP",
    ] {
        check_wdl_consistency(m, 1000);
    }
}

/// Każda tablica w katalogu: WDL zgodne z wartościami po ruchach.
#[test]
#[ignore = "wszystkie tablice, kilka minut; uruchamiać po zmianach w syzygy.rs"]
fn wdl_is_consistent_with_children_for_every_table() {
    let dir = std::env::var("SYZYGY_PATH")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/syzygy").into());
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut materials: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            name.strip_suffix(".rtbw").map(str::to_string)
        })
        .collect();
    materials.sort();
    let failed: Vec<&String> = materials
        .iter()
        .filter(|m| std::panic::catch_unwind(|| check_wdl_consistency(m, 300)).is_err())
        .collect();
    println!("sprawdzonych tablic: {}", materials.len());
    assert!(failed.is_empty(), "niezgodne tablice: {failed:?}");
}
