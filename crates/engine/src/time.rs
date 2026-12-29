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
                "movestogo" => {
                    l.movestogo = num().filter(|&v| v > 0).map(|v| v.clamp(1, 1000) as u32)
                }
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
    urgent: bool,
}

impl TimeManager {
    pub fn new(limits: &Limits, stm: Color, overhead_ms: u64) -> TimeManager {
        let start = limits.start.unwrap_or_else(Instant::now);
        let (soft, hard) = budget(limits, stm, overhead_ms);
        let hard = hard.map(Duration::from_millis);
        let urgent = hard.is_some_and(|h| h <= Duration::from_millis(100));
        TimeManager {
            start,
            soft: soft.map(Duration::from_millis),
            hard,
            fixed: limits.movetime.is_some(),
            urgent,
        }
    }

    /// Krótki twardy limit (<= 100 ms): częstsze sprawdzanie flagi stopu.
    #[inline]
    pub fn urgent(&self) -> bool {
        self.urgent
    }

    /// Czy `elapsed + est` przekracza twardy limit (z zapasem `margin`)?
    /// `false`, gdy nie ma twardego limitu (`infinite`, `ponder`, brak czasu).
    #[inline]
    pub fn exceeds_hard_after(&self, est: Duration, margin: f64) -> bool {
        match self.hard {
            None => false,
            Some(h) => self.elapsed().saturating_add(est) > h.mul_f64(margin.max(0.0)),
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
    // Ostatni ruch w partii (lub jedyny ruch do kontroli): nie oszczędzaj na przyszłość,
    // zachowaj tylko rezerwę na narzut i bezpieczeństwo.
    if mtg == 1 {
        let usable = time.saturating_sub(overhead_ms).max(1);
        let reserve = (((u128::from(usable) * 12) / 100) as u64)
            .max(overhead_ms)
            .max(1);
        let hard = usable.saturating_sub(reserve).max(1);
        let soft = (((u128::from(hard) * 9) / 10) as u64).max(1);
        return (Some(soft), Some(hard));
    }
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
                    if mtg == Some(1) {
                        assert!(h <= usable, "twardy {h} > usable {usable}");
                    } else {
                        assert!(
                            h <= (usable * 6 / 10).max(1),
                            "twardy {h} > 60% czasu {time}"
                        );
                    }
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
            assert!(s >= 1 && h >= s, "{l:?}: {s} {h}");
            if l.movestogo == Some(1) {
                assert!(h <= usable, "{l:?}: twardy {h} > usable {usable}");
            } else {
                let ceiling = (usable.saturating_mul(6) / 10).max(1);
                assert!(h <= ceiling, "{l:?}: twardy {h} > sufit {ceiling}");
            }
        }
    }

    #[test]
    fn movestogo_one_uses_almost_all_remaining_time() {
        for (time, inc) in [(60_000u64, 600u64), (1_000, 10)] {
            let with_mtg = |mtg: Option<u32>| {
                let l = Limits {
                    wtime: Some(time),
                    winc: inc,
                    movestogo: mtg,
                    ..Limits::default()
                };
                budget(&l, Color::White, 10)
            };
            let (soft1, hard1) = with_mtg(Some(1));
            let (soft1, hard1) = (soft1.unwrap(), hard1.unwrap());
            let usable = time - 10;
            assert!(
                soft1 > usable * 6 / 10,
                "{time}+{inc}: miękki {soft1} <= 60% z {usable}"
            );
            for other in [Some(2), Some(50), None] {
                let (s, h) = with_mtg(other);
                assert!(
                    soft1 > s.unwrap() && hard1 > h.unwrap(),
                    "{time}+{inc}: mtg 1 ({soft1},{hard1}) vs {other:?} ({s:?},{h:?})"
                );
            }
        }
    }

    #[test]
    fn movestogo_one_ignores_future_inc() {
        let mk = |inc: u64| {
            budget(
                &Limits {
                    wtime: Some(60_000),
                    winc: inc,
                    movestogo: Some(1),
                    ..Limits::default()
                },
                Color::White,
                10,
            )
        };
        assert_eq!(mk(0), mk(1_000_000));
    }

    #[test]
    fn movestogo_zero_parses_to_none() {
        assert_eq!(Limits::parse("movestogo 0").movestogo, None);
        assert_eq!(Limits::parse("movestogo -5").movestogo, None);
        assert_eq!(Limits::parse("movestogo abc").movestogo, None);
        assert_eq!(Limits::parse("movestogo 1").movestogo, Some(1));
        assert_eq!(Limits::parse("movestogo 3").movestogo, Some(3));
        assert_eq!(Limits::parse("movestogo 5000").movestogo, Some(1000));
    }

    #[test]
    fn movestogo_one_budget_grid_invariants() {
        for time in [0u64, 1, 5, 10, 20, 50, 100, 1000, 60_000, u64::MAX] {
            for overhead in [0u64, 10, 30, 50] {
                for inc in [0u64, 10, 600, u64::MAX] {
                    for stm in [Color::White, Color::Black] {
                        let mut l = Limits {
                            movestogo: Some(1),
                            ..Limits::default()
                        };
                        match stm {
                            Color::White => {
                                l.wtime = Some(time);
                                l.winc = inc;
                            }
                            Color::Black => {
                                l.btime = Some(time);
                                l.binc = inc;
                            }
                        }
                        let (s, h) = budget(&l, stm, overhead);
                        let (soft, hard) = (s.unwrap(), h.unwrap());
                        let usable = time.saturating_sub(overhead).max(1);
                        let reserve = (((u128::from(usable) * 12) / 100) as u64)
                            .max(overhead)
                            .max(1);
                        assert!(
                            1 <= soft && soft <= hard && hard <= usable,
                            "time={time} overhead={overhead} inc={inc} stm={stm:?}: soft={soft} hard={hard} usable={usable}"
                        );
                        assert_eq!(
                            hard,
                            usable.saturating_sub(reserve).max(1),
                            "time={time} overhead={overhead} inc={inc}"
                        );
                        if usable > reserve {
                            let expected_min_reserve =
                                (((u128::from(usable) * 12) / 100) as u64).max(overhead);
                            assert!(
                                hard <= usable - expected_min_reserve,
                                "time={time} overhead={overhead}: hard={hard} > usable - reserve"
                            );
                        }
                        assert_eq!(
                            soft,
                            (((u128::from(hard) * 9) / 10) as u64).max(1),
                            "time={time} overhead={overhead}"
                        );
                        // Przy movestogo=1 przyszły dodatek jest ignorowany.
                        let mut zero_inc = l.clone();
                        zero_inc.winc = 0;
                        zero_inc.binc = 0;
                        assert_eq!((s, h), budget(&zero_inc, stm, overhead));
                    }
                }
            }
        }
        // Skrajny przypadek: time == u64::MAX i brak narzutu (dawniej mnożenie w u64
        // nasycało się i zniekształcało rezerwę).
        let l = Limits {
            wtime: Some(u64::MAX),
            movestogo: Some(1),
            ..Limits::default()
        };
        let (s, h) = budget(&l, Color::White, 0);
        let (soft, hard) = (s.unwrap(), h.unwrap());
        let usable = u64::MAX;
        let expected_reserve = ((u128::from(usable) * 12) / 100) as u64;
        let expected_hard = usable - expected_reserve;
        let expected_soft = ((u128::from(expected_hard) * 9) / 10) as u64;
        assert_eq!(hard, expected_hard);
        assert_eq!(soft, expected_soft);
        // Rezerwa ~12% usable, twardy ~88%, miękki ~79% usable.
        assert!(u128::from(expected_reserve) * 100 / u128::from(usable) >= 11);
        assert!(u128::from(expected_reserve) * 100 / u128::from(usable) <= 12);
        assert_eq!(hard as u128 * 100 / u128::from(usable), 88);
        assert_eq!(soft as u128 * 100 / u128::from(usable), 79);
        assert_eq!(soft as u128 * 100 / u128::from(hard), 89);
    }

    #[test]
    fn movestogo_one_exceeds_mtg_two_and_none_when_guard_allows() {
        for (time, inc) in [(60_000u64, 600u64), (8_000, 80), (1_000, 10)] {
            let mk = |mtg| {
                budget(
                    &Limits {
                        wtime: Some(time),
                        winc: inc,
                        movestogo: mtg,
                        ..Limits::default()
                    },
                    Color::White,
                    10,
                )
            };
            let (s1, h1) = mk(Some(1));
            let (s1, h1) = (s1.unwrap(), h1.unwrap());
            for other in [Some(2), None] {
                let (so, ho) = mk(other);
                assert!(
                    h1 > ho.unwrap() && s1 > so.unwrap(),
                    "{time}+{inc}: mtg=1 ({s1},{h1}) vs {other:?} ({so:?},{ho:?})"
                );
            }
        }
        // Przy 20 ms + 10 ms narzutu rezerwa bezpieczeństwa sprowadza mtg=1 do 1 ms.
        let (_, h1) = budget(
            &Limits {
                wtime: Some(20),
                winc: 10,
                movestogo: Some(1),
                ..Limits::default()
            },
            Color::White,
            10,
        );
        let (_, h2) = budget(
            &Limits {
                wtime: Some(20),
                winc: 10,
                movestogo: Some(2),
                ..Limits::default()
            },
            Color::White,
            10,
        );
        assert!(h1.unwrap() <= h2.unwrap());
    }

    #[test]
    fn budget_regression_locks_mtg_above_one_and_default() {
        let mk = |time, inc, mtg| {
            budget(
                &Limits {
                    wtime: Some(time),
                    winc: inc,
                    movestogo: mtg,
                    ..Limits::default()
                },
                Color::White,
                10,
            )
        };
        assert_eq!(mk(60_000, 600, None), (Some(1777), Some(7108)));
        assert_eq!(mk(60_000, 600, Some(2)), (Some(30280), Some(35994)));
        assert_eq!(mk(8_000, 80, None), (Some(228), Some(912)));
        assert_eq!(mk(1_000, 10, None), (Some(19), Some(76)));
    }

    #[test]
    fn exceeds_hard_after_checks_est_and_margin() {
        // Start w przyszłości gwarantuje elapsed() == Duration::ZERO deterministycznie,
        // więc progi zależą tylko od est i margin (odporne na jitter CI).
        let future = Instant::now() + Duration::from_secs(3600);
        let l = Limits {
            movetime: Some(1000),
            start: Some(future),
            ..Limits::default()
        };
        let tm = TimeManager::new(&l, Color::White, 0);
        // hard = 1000 ms; po obu stronach progu zapasy >= 200 ms (margin 1.0 i 0.5).
        assert!(!tm.exceeds_hard_after(Duration::from_millis(700), 1.0));
        assert!(tm.exceeds_hard_after(Duration::from_millis(1300), 1.0));
        // margin 0.5 -> próg 500 ms.
        assert!(!tm.exceeds_hard_after(Duration::from_millis(300), 0.5));
        assert!(tm.exceeds_hard_after(Duration::from_millis(700), 0.5));
        // margin 0.0 -> próg 0 ms; elapsed == 0, więc ZERO nie przekracza, 1 ms tak.
        assert!(!tm.exceeds_hard_after(Duration::ZERO, 0.0));
        assert!(tm.exceeds_hard_after(Duration::from_millis(1), 0.0));

        let clock = Limits {
            wtime: Some(1000),
            btime: Some(1000),
            start: Some(future),
            ..Limits::default()
        };
        let tm = TimeManager::new(&clock, Color::White, 10);
        // hard z zegara to 36 ms; 0 ms jeszcze nie przekracza, 10 s wyraźnie tak.
        assert!(!tm.exceeds_hard_after(Duration::ZERO, 1.0));
        assert!(tm.exceeds_hard_after(Duration::from_secs(10), 1.0));

        for l in [
            Limits {
                infinite: true,
                wtime: Some(10),
                ..Limits::default()
            },
            Limits {
                ponder: true,
                wtime: Some(10),
                ..Limits::default()
            },
            Limits::depth(5),
        ] {
            let tm = TimeManager::new(&l, Color::White, 0);
            assert!(!tm.exceeds_hard_after(Duration::from_secs(60), 1.0));
        }
    }

    #[test]
    fn urgent_only_for_hard_limit_at_most_100ms() {
        let tm = |l: &Limits| TimeManager::new(l, Color::White, 0);
        assert!(
            tm(&Limits {
                movetime: Some(100),
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            tm(&Limits {
                movetime: Some(10),
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            !tm(&Limits {
                movetime: Some(101),
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            !tm(&Limits {
                wtime: Some(10_000),
                btime: Some(10_000),
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            !tm(&Limits {
                infinite: true,
                ..Limits::default()
            })
            .urgent()
        );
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

    #[test]
    fn urgent_respects_overhead_and_clock_limits() {
        let tm_oh = |l: &Limits| TimeManager::new(l, Color::White, 10);
        // movetime 110 - overhead 10 = 100 ms -> urgent == true; 111 -> 101 ms -> false.
        assert!(
            tm_oh(&Limits {
                movetime: Some(110),
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            !tm_oh(&Limits {
                movetime: Some(111),
                ..Limits::default()
            })
            .urgent()
        );
        // Zegar: 1000+10 przy overhead=10 daje hard=76 ms (urgent), 2000+10 daje hard=156 ms.
        assert!(
            tm_oh(&Limits {
                wtime: Some(1_000),
                winc: 10,
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            !tm_oh(&Limits {
                wtime: Some(2_000),
                winc: 10,
                ..Limits::default()
            })
            .urgent()
        );
        // movestogo=1: 120 ms (usable=110, hard=97 <= 100) vs 126 ms (usable=116, hard=103 > 100).
        assert!(
            tm_oh(&Limits {
                wtime: Some(120),
                movestogo: Some(1),
                ..Limits::default()
            })
            .urgent()
        );
        assert!(
            !tm_oh(&Limits {
                wtime: Some(126),
                movestogo: Some(1),
                ..Limits::default()
            })
            .urgent()
        );
    }

    #[test]
    fn exceeds_hard_after_margin_092_strict_boundary() {
        // start w przyszłości gwarantuje elapsed() == Duration::ZERO deterministycznie.
        let future = Instant::now() + Duration::from_secs(10);
        let tm = TimeManager::new(
            &Limits {
                movetime: Some(1_000),
                start: Some(future),
                ..Limits::default()
            },
            Color::White,
            0,
        );
        let boundary = Duration::from_millis(920);
        assert!(!tm.exceeds_hard_after(boundary, 0.92));
        assert!(tm.exceeds_hard_after(boundary + Duration::from_nanos(1), 0.92));
        assert!(tm.exceeds_hard_after(Duration::from_millis(921), 0.92));
        assert!(tm.exceeds_hard_after(Duration::MAX, 0.92));
        assert!(!tm.exceeds_hard_after(Duration::ZERO, -0.5));
        assert!(tm.exceeds_hard_after(Duration::from_nanos(1), -0.5));

        // Zegar z movestogo=1: wtime=1000, overhead=10 => hard=872 ms, 0.92*hard = 802.24 ms.
        let tm_clock = TimeManager::new(
            &Limits {
                wtime: Some(1_000),
                movestogo: Some(1),
                start: Some(future),
                ..Limits::default()
            },
            Color::White,
            10,
        );
        assert!(!tm_clock.exceeds_hard_after(Duration::from_millis(800), 0.92));
        assert!(tm_clock.exceeds_hard_after(Duration::from_millis(805), 0.92));

        // Dodatni elapsed + est przy dużym zapasie na czas testu (0.92 * 10_000 = 9_200 ms).
        let tm_elapsed = TimeManager::new(
            &Limits {
                movetime: Some(10_000),
                start: Some(Instant::now() - Duration::from_millis(500)),
                ..Limits::default()
            },
            Color::White,
            0,
        );
        assert!(!tm_elapsed.exceeds_hard_after(Duration::from_millis(8_600), 0.92));
        assert!(tm_elapsed.exceeds_hard_after(Duration::from_millis(8_800), 0.92));
    }

    #[test]
    fn soft_expired_scaled_on_clock_clamps_to_hard_and_ignores_infinite() {
        // 600 s + 0,6 s (overhead 10, domyślne mtg=50): soft = 12_577 ms, hard = 50_308 ms.
        // Duże progi i starty w przeszłości dają kilkusekundowe zapasy po obu stronach
        // każdej granicy (odporne na jitter CI).
        let clock = |ago_ms: u64| Limits {
            wtime: Some(600_000),
            winc: 600,
            start: Some(Instant::now() - Duration::from_millis(ago_ms)),
            ..Limits::default()
        };

        // elapsed ~9,5 s: 0.5*soft (~6,3 s) już minął, soft (12,6 s) jeszcze nie.
        let tm_mid = TimeManager::new(&clock(9_500), Color::White, 10);
        assert!(!tm_mid.soft_expired_scaled(1.0));
        assert!(tm_mid.soft_expired_scaled(0.5));
        assert!(tm_mid.soft_expired_scaled(-1.0));
        assert!(!tm_mid.hard_expired());

        // elapsed ~19 s: soft minął, ale 2*soft (~25,2 s) jeszcze nie; hard daleko.
        let tm_between = TimeManager::new(&clock(19_000), Color::White, 10);
        assert!(tm_between.soft_expired_scaled(1.0));
        assert!(!tm_between.soft_expired_scaled(2.0));
        assert!(!tm_between.hard_expired());

        // elapsed ~65 s: powyżej hard (~50,3 s), ale poniżej 10*soft (~125,8 s),
        // więc wynik true dowodzi przycięcia skali do twardego limitu.
        let tm_over_hard = TimeManager::new(&clock(65_000), Color::White, 10);
        assert!(tm_over_hard.soft_expired_scaled(10.0));
        assert!(tm_over_hard.hard_expired());

        for inf in [
            Limits {
                infinite: true,
                wtime: Some(1),
                start: Some(Instant::now() - Duration::from_secs(60)),
                ..Limits::default()
            },
            Limits {
                ponder: true,
                wtime: Some(1),
                start: Some(Instant::now() - Duration::from_secs(60)),
                ..Limits::default()
            },
            Limits::depth(5),
        ] {
            let tm = TimeManager::new(&inf, Color::White, 0);
            assert!(!tm.soft_expired_scaled(0.0));
            assert!(!tm.soft_expired_scaled(1.0));
            assert!(!tm.hard_expired());
        }
    }
}
