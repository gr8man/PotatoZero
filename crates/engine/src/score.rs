//! Stałe ocen: maty, wygrane z tablic końcówek, nieskończoność.

/// Największa głębokość drzewa (ply).
pub const MAX_PLY: i32 = 246;
pub const INF: i32 = 32_001;
pub const MATE: i32 = 32_000;
pub const MATE_IN_MAX_PLY: i32 = MATE - MAX_PLY;
/// Wygrana z tablic końcówek (poniżej matów).
pub const TB_WIN: i32 = MATE_IN_MAX_PLY - 1;
pub const TB_WIN_IN_MAX_PLY: i32 = TB_WIN - MAX_PLY;
pub const DRAW: i32 = 0;

/// Mat dawany za `ply` półruchów od korzenia.
#[inline]
pub const fn mate_in(ply: i32) -> i32 {
    MATE - ply
}

/// Mat otrzymywany za `ply` półruchów od korzenia.
#[inline]
pub const fn mated_in(ply: i32) -> i32 {
    -MATE + ply
}

#[inline]
pub const fn is_mate(score: i32) -> bool {
    score.abs() >= MATE_IN_MAX_PLY
}

/// Wynik w formacie UCI: `cp N` albo `mate N` (N w ruchach, ujemne = dostajemy mata).
pub fn uci_score(score: i32) -> String {
    if is_mate(score) {
        let plies = MATE - score.abs();
        let moves = (plies + 1) / 2;
        format!("mate {}", if score > 0 { moves } else { -moves })
    } else {
        format!("cp {score}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uci_mate_format() {
        assert_eq!(uci_score(mate_in(1)), "mate 1");
        assert_eq!(uci_score(mate_in(3)), "mate 2");
        assert_eq!(uci_score(mated_in(2)), "mate -1");
        assert_eq!(uci_score(mated_in(0)), "mate 0");
        assert_eq!(uci_score(-35), "cp -35");
        const { assert!(TB_WIN_IN_MAX_PLY > 20_000) };
    }
}
