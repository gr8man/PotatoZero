//! Limity wyszukiwania i podstawowy podział czasu (PLAN.md 3.4).
//!
//! Wersja bazowa: miękki limit (po nim nie zaczyna się nowej iteracji) i twardy limit
//! (przerwanie w trakcie). Skalowanie miękkiego limitu stabilnością ruchu, spadkiem oceny
//! i udziałem węzłów — osobne zmiany przez SPRT na LTC.
//!
//! Ochrona przed przegraną na czas:
//! - zegar liczy się od odebrania `go` (`Limits::start`), nie od startu wątku,
//! - pula czasu odejmuje `Move Overhead` za każdy z przewidywanych ruchów, więc przy
//!   krótkim tempie z dodatkiem silnik utrzymuje zapas (przy 1+0,01 ok. 0,5 s),
//!   zamiast schodzić do kilkudziesięciu milisekund,
//! - twardy limit nigdy nie przekracza 60% czasu pozostałego po odjęciu narzutu.

use std::time::{Duration, Instant};

/// Przewidywana liczba ruchów do końca, gdy GUI nie podaje `movestogo`.
const DEFAULT_MTG: u64 = 50;

use chess::Color;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u32>,
    pub mate: Option<i32>,
    pub infinite: bool,
    pub ponder: bool,
    /// Chwila odebrania `go` (od niej liczy się czas); `None` = start wyszukiwania.
    pub start: Option<Instant>,
}

impl Limits {
    pub fn depth(d: i32) -> Limits {
        Limits {
            depth: Some(d),
            ..Limits::default()
        }
    }

    /// Wczytuje argumenty `go` (bez słowa `go`). Nieznane tokeny są pomijane.
    pub fn parse(args: &str) -> Limits {
        let mut l = Limits::default();
        let mut it = args.split_whitespace().peekable();
        while let Some(tok) = it.next() {
            let mut num = || it.next().and_then(|v| v.parse::<i64>().ok());
            match tok {
                "depth" => l.depth = num().map(|v| v.clamp(1, 240) as i32),
                "nodes" => l.nodes = num().map(|v| v.max(1) as u64),
                "movetime" => l.movetime = num().map(|v| v.max(0) as u64),
                "wtime" => l.wtime = num().map(|v| v.max(0) as u64),
                "btime" => l.btime = num().map(|v| v.max(0) as u64),
                "winc" => l.winc = num().map_or(0, |v| v.max(0) as u64),
                "binc" => l.binc = num().map_or(0, |v| v.max(0) as u64),
                "movestogo" => l.movestogo = num().map(|v| v.clamp(1, 1000) as u32),
                "mate" => l.mate = num().map(|v| v.clamp(1, 120) as i32),
                "infinite" => l.infinite = true,
                "ponder" => l.ponder = true,
                _ => {}
            }
        }
        l
    }
}

/// Zegar jednego wyszukiwania.
#[derive(Debug, Clone)]
pub struct TimeManager {
    start: Instant,
    soft: Option<Duration>,
    hard: Option<Duration>,
    fixed: bool,
}

impl TimeManager {
    pub fn new(limits: &Limits, stm: Color, overhead_ms: u64) -> TimeManager {
        let start = limits.start.unwrap_or_else(Instant::now);
        let (soft, hard) = budget(limits, stm, overhead_ms);
        TimeManager {
            start,
            soft: soft.map(Duration::from_millis),
            hard: hard.map(Duration::from_millis),
            fixed: limits.movetime.is_some(),
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    /// Czy można zacząć kolejną iterację.
    pub fn soft_expired(&self) -> bool {
        self.soft.is_some_and(|s| self.elapsed() >= s)
    }

    /// Jak [`soft_expired`](Self::soft_expired), ale z miękkim limitem przeskalowanym
    /// (stabilność ruchu, udział węzłów); nigdy ponad twardy limit.
    pub fn soft_expired_scaled(&self, scale: f64) -> bool {
        if self.fixed {
            return self.soft.is_some_and(|s| self.elapsed() >= s);
        }
        match (self.soft, self.hard) {
            (Some(s), Some(h)) => self.elapsed() >= s.mul_f64(scale.max(0.0)).min(h),
            (Some(s), None) => self.elapsed() >= s.mul_f64(scale.max(0.0)),
            _ => false,
        }
    }

    /// Czy trzeba przerwać natychmiast.
    pub fn hard_expired(&self) -> bool {
        self.hard.is_some_and(|h| self.elapsed() >= h)
    }
}

/// (miękki, twardy) limit w ms; `None` = bez limitu czasu.
pub fn budget(limits: &Limits, stm: Color, overhead_ms: u64) -> (Option<u64>, Option<u64>) {
    if limits.infinite || limits.ponder {
        return (None, None);
    }
    if let Some(mt) = limits.movetime {
        let t = mt.saturating_sub(overhead_ms).max(1);
        return (Some(t), Some(t));
    }
    let (time, inc) = match stm {
        Color::White => (limits.wtime, limits.winc),
        Color::Black => (limits.btime, limits.binc),
    };
    let Some(time) = time else {
        return (None, None);
    };
    let mtg = limits
        .movestogo
        .map_or(DEFAULT_MTG, |m| u64::from(m).clamp(1, 1000));
    // Czas, którego wolno użyć teraz: twardy sufit.
    let usable = time.saturating_sub(overhead_ms).max(1);
    let ceiling = (usable.saturating_mul(6) / 10).max(1);
    // Pula do podziału: obecny czas + przyszłe dodatki - narzut za każdy przyszły ruch.
    let pool = time
        .saturating_add(inc.saturating_mul(mtg.saturating_sub(1)))
        .saturating_sub(overhead_ms.saturating_mul(mtg.saturating_add(2)))
        .max(1);
    let soft = (pool / mtg).clamp(1, ceiling);
    let hard = soft.saturating_mul(4).clamp(soft, ceiling);
    (Some(soft), Some(hard))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_go() {
        let l = Limits::parse("wtime 60000 btime 50000 winc 600 binc 500 movestogo 20");
        assert_eq!(
            (l.wtime, l.btime, l.winc, l.binc, l.movestogo),
            (Some(60000), Some(50000), 600, 500, Some(20))
        );
        let l = Limits::parse("depth 0 nodes -5 movetime abc infinite");
        assert_eq!(
            (l.depth, l.nodes, l.movetime, l.infinite),
            (Some(1), Some(1), None, true)
        );
        assert_eq!(Limits::parse("mate 3").mate, Some(3));
    }

    #[test]
    fn budget_never_exceeds_remaining_time() {
        for time in [1u64, 10, 50, 100, 1000, 10_000, 600_000] {
            for inc in [0u64, 10, 100, 1000] {
                for mtg in [None, Some(1), Some(40)] {
                    let l = Limits {
                        wtime: Some(time),
                        winc: inc,
                        movestogo: mtg,
                        ..Limits::default()
                    };
                    let (s, h) = budget(&l, Color::White, 10);
                    let (s, h) = (s.unwrap(), h.unwrap());
                    assert!(s >= 1 && h >= s, "{time} {inc} {mtg:?}");
                    let usable = time.saturating_sub(10).max(1);
                    assert!(
                        h <= (usable * 6 / 10).max(1),
                        "twardy {h} > 60% czasu {time}"
                    );
                }
            }
        }
    }

    #[test]
    fn low_time_with_increment_keeps_a_reserve() {
        // 1+0,01: przy małym zapasie silnik gra szybciej niż dodatek, więc zapas rośnie.
        for time in [20u64, 50, 100, 200, 400] {
            let l = Limits {
                wtime: Some(time),
                winc: 10,
                ..Limits::default()
            };
            let (s, _) = budget(&l, Color::White, 10);
            assert!(s.unwrap() < 10, "przy {time} ms miękki {s:?} >= dodatek");
        }
        // Symulacja partii 1+0,01 (120 ruchów): czas nigdy nie spada poniżej 300 ms
        // przy założeniu, że silnik zużywa miękki limit + 5 ms opóźnienia.
        let mut clock: u64 = 1000;
        for _ in 0..120 {
            let l = Limits {
                wtime: Some(clock),
                winc: 10,
                ..Limits::default()
            };
            let (s, _) = budget(&l, Color::White, 10);
            clock = clock - (s.unwrap() + 5).min(clock) + 10;
            assert!(clock >= 300, "zapas spadł do {clock} ms");
        }
    }

    #[test]
    fn clock_starts_at_go() {
        let start = Instant::now() - Duration::from_millis(50);
        let l = Limits {
            movetime: Some(60),
            start: Some(start),
            ..Limits::default()
        };
        let tm = TimeManager::new(&l, Color::White, 0);
        assert!(tm.elapsed() >= Duration::from_millis(50));
        assert!(!tm.hard_expired());
        std::thread::sleep(Duration::from_millis(15));
        assert!(tm.hard_expired());
    }

    #[test]
    fn movetime_and_infinite() {
        let l = Limits {
            movetime: Some(100),
            ..Limits::default()
        };
        assert_eq!(budget(&l, Color::Black, 10), (Some(90), Some(90)));
        let l = Limits {
            infinite: true,
            wtime: Some(1000),
            ..Limits::default()
        };
        assert_eq!(budget(&l, Color::White, 10), (None, None));
        assert_eq!(budget(&Limits::depth(5), Color::White, 10), (None, None));
    }

    #[test]
    fn movestogo_above_50_is_not_clamped_to_default() {
        let l100 = Limits {
            wtime: Some(60_000),
            movestogo: Some(100),
            ..Limits::default()
        };
        let l50 = Limits {
            wtime: Some(60_000),
            movestogo: Some(50),
            ..Limits::default()
        };
        let (soft100, hard100) = budget(&l100, Color::White, 10);
        let (soft100, hard100) = (soft100.unwrap(), hard100.unwrap());
        let (soft50, _) = budget(&l50, Color::White, 10);
        let soft50 = soft50.unwrap();
        let ceiling = (60_000u64 - 10) * 6 / 10;
        assert!(soft100 <= 598, "miękki dla movestogo 100: {soft100}");
        assert!(soft100 >= 1);
        assert!(hard100 >= soft100 && hard100 <= ceiling);
        assert!(
            soft100 < soft50,
            "movestogo 100 ({soft100}) powinno dać mniej niż 50 ({soft50})"
        );
    }

    #[test]
    fn extreme_time_and_increment_inputs_do_not_overflow() {
        let cases = [
            Limits {
                wtime: Some(u64::MAX),
                winc: u64::MAX,
                movestogo: Some(1),
                ..Limits::default()
            },
            Limits {
                btime: Some(u64::MAX),
                binc: u64::MAX,
                movestogo: Some(2),
                ..Limits::default()
            },
            Limits {
                wtime: Some(u64::MAX),
                winc: u64::MAX,
                movestogo: None,
                ..Limits::default()
            },
            Limits {
                btime: Some(u64::MAX),
                binc: u64::MAX,
                movestogo: Some(u32::MAX),
                ..Limits::default()
            },
        ];
        for l in cases {
            let stm = if l.wtime.is_some() {
                Color::White
            } else {
                Color::Black
            };
            let overhead = 10u64;
            let (s, h) = budget(&l, stm, overhead);
            let (s, h) = (s.unwrap(), h.unwrap());
            let time = if stm == Color::White {
                l.wtime.unwrap()
            } else {
                l.btime.unwrap()
            };
            let usable = time.saturating_sub(overhead).max(1);
            let ceiling = (usable.saturating_mul(6) / 10).max(1);
            assert!(s >= 1 && h >= s, "{l:?}: {s} {h}");
            assert!(h <= ceiling, "{l:?}: twardy {h} > sufit {ceiling}");
        }
    }

    #[test]
    fn movetime_is_not_scaled_down() {
        let l = Limits {
            movetime: Some(500),
            start: Some(Instant::now() - Duration::from_millis(250)),
            ..Limits::default()
        };
        let tm = TimeManager::new(&l, Color::White, 0);
        // Stare skalowanie 500 * 0.4 = 200 ms uznałoby limit za wygasły.
        assert!(!tm.soft_expired_scaled(0.4));
        assert!(!tm.soft_expired_scaled(1.0));
        assert!(!tm.hard_expired());

        let l = Limits {
            movetime: Some(500),
            start: Some(Instant::now() - Duration::from_millis(600)),
            ..Limits::default()
        };
        let tm = TimeManager::new(&l, Color::White, 0);
        assert!(tm.soft_expired_scaled(0.4));
        assert!(tm.soft_expired_scaled(1.0));
        assert!(tm.hard_expired());
    }
}
