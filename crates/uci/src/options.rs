//! Opcje UCI z walidacją (PLAN.md 2.1, test 8 z części 4).
//!
//! Zasady:
//! - nazwy porównywane bez rozróżniania wielkości liter (wymóg protokołu UCI),
//! - wartość spoza zakresu jest odrzucana z komunikatem, a nie przycinana po cichu,
//! - opcja z `clears_tt == true` wymusza wyczyszczenie tablicy transpozycji.

use std::fmt;

/// Typ i ograniczenia opcji.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Spin { default: i64, min: i64, max: i64 },
    Check { default: bool },
    Button,
    Str { default: &'static str },
}

/// Opis opcji.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub name: &'static str,
    pub kind: Kind,
    /// Zmiana wpływa na ocenę lub wyniki z tablic, więc stare wpisy TT są nieważne.
    pub clears_tt: bool,
}

/// Bieżąca wartość opcji.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Spin(i64),
    Check(bool),
    Button,
    Str(String),
}

/// Maksymalny rozmiar tablicy transpozycji w MB (jak w Stockfishu na 64 bitach).
pub const MAX_HASH_MB: i64 = 33_554_432;
/// Maksymalna liczba wątków. Na razie 1 (wyszukiwanie jednowątkowe);
/// Lazy SMP rozszerzy ten limit.
pub const MAX_THREADS: i64 = 1;

/// Wszystkie zaimplementowane opcje standardowe. Kolejność = kolejność w odpowiedzi na `uci`.
pub const SPECS: &[Spec] = &[
    Spec {
        name: "Threads",
        kind: Kind::Spin {
            default: 1,
            min: 1,
            max: MAX_THREADS,
        },
        clears_tt: false,
    },
    Spec {
        name: "Hash",
        kind: Kind::Spin {
            default: 16,
            min: 1,
            max: MAX_HASH_MB,
        },
        clears_tt: true,
    },
    Spec {
        name: "Clear Hash",
        kind: Kind::Button,
        clears_tt: true,
    },
    Spec {
        name: "Move Overhead",
        kind: Kind::Spin {
            default: 10,
            min: 0,
            max: 5000,
        },
        clears_tt: false,
    },
    Spec {
        name: "UCI_Chess960",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "EvalFile",
        kind: Kind::Str {
            default: "<embedded>",
        },
        clears_tt: true,
    },
    // Tymczasowe przełączniki eksperymentalnych poprawek z audytu (A/B, domyślnie wyłączone
    // na tej gałęzi eksperymentalnej; nazwy bez spacji dla fastchess).
    Spec {
        name: "FixPvHistory",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "FixExcludedPruning",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "FixImproving",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "FixSingular",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "FixCorrHist",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "FixFirstIteration",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    Spec {
        name: "FixEvalCache",
        kind: Kind::Check { default: false },
        clears_tt: false,
    },
    // Ablation: comma-separated heuristics to switch off (nmp, rfp, futility, razoring,
    // probcut, singular, lmp, lmr, histprune, see, qsee, iir, corrhist). Empty = all on.
    Spec {
        name: "Ablate",
        kind: Kind::Str { default: "" },
        clears_tt: false,
    },
    Spec {
        name: "PruneScale",
        kind: Kind::Spin {
            default: 100,
            min: 25,
            max: 400,
        },
        clears_tt: false,
    },
];

/// Błąd ustawiania opcji.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OptionError {
    Unknown(String),
    MissingValue(&'static str),
    NotANumber {
        name: &'static str,
        value: String,
    },
    OutOfRange {
        name: &'static str,
        value: i64,
        min: i64,
        max: i64,
    },
    NotABool {
        name: &'static str,
        value: String,
    },
}

impl fmt::Display for OptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(n) => write!(f, "nieznana opcja: {n}"),
            Self::MissingValue(n) => write!(f, "opcja {n} wymaga wartości"),
            Self::NotANumber { name, value } => write!(f, "{name}: `{value}` nie jest liczbą"),
            Self::OutOfRange {
                name,
                value,
                min,
                max,
            } => {
                write!(f, "{name}: {value} poza zakresem {min}..={max}")
            }
            Self::NotABool { name, value } => write!(f, "{name}: `{value}` nie jest true/false"),
        }
    }
}

impl std::error::Error for OptionError {}

/// Skutek poprawnego `setoption`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    pub name: &'static str,
    pub value: Value,
    pub clears_tt: bool,
}

/// Zbiór bieżących wartości opcji.
#[derive(Debug, Clone)]
pub struct Options {
    values: Vec<Value>,
}

impl Default for Options {
    fn default() -> Self {
        let values = SPECS
            .iter()
            .map(|s| match s.kind {
                Kind::Spin { default, .. } => Value::Spin(default),
                Kind::Check { default } => Value::Check(default),
                Kind::Button => Value::Button,
                Kind::Str { default } => Value::Str(default.to_string()),
            })
            .collect();
        Self { values }
    }
}

fn find(name: &str) -> Option<usize> {
    SPECS.iter().position(|s| s.name.eq_ignore_ascii_case(name))
}

impl Options {
    /// Wartość opcji liczbowej. Panikuje przy złej nazwie (błąd programisty, nie wejścia).
    pub fn spin(&self, name: &str) -> i64 {
        match find(name).map(|i| &self.values[i]) {
            Some(Value::Spin(v)) => *v,
            _ => panic!("brak opcji spin {name}"),
        }
    }

    /// Wartość opcji logicznej.
    pub fn check(&self, name: &str) -> bool {
        match find(name).map(|i| &self.values[i]) {
            Some(Value::Check(v)) => *v,
            _ => panic!("brak opcji check {name}"),
        }
    }

    /// Wartość opcji tekstowej.
    pub fn string(&self, name: &str) -> &str {
        match find(name).map(|i| &self.values[i]) {
            Some(Value::Str(v)) => v,
            _ => panic!("brak opcji string {name}"),
        }
    }

    /// Ustawia opcję. `value` to wszystko po słowie `value` (może zawierać spacje).
    pub fn set(&mut self, name: &str, value: Option<&str>) -> Result<Applied, OptionError> {
        let idx = find(name).ok_or_else(|| OptionError::Unknown(name.to_string()))?;
        let spec = &SPECS[idx];
        let value = value.map(str::trim);
        let parsed = match spec.kind {
            Kind::Button => Value::Button,
            Kind::Spin { min, max, .. } => {
                let raw = value.ok_or(OptionError::MissingValue(spec.name))?;
                let v: i64 = raw.parse().map_err(|_| OptionError::NotANumber {
                    name: spec.name,
                    value: raw.to_string(),
                })?;
                if !(min..=max).contains(&v) {
                    return Err(OptionError::OutOfRange {
                        name: spec.name,
                        value: v,
                        min,
                        max,
                    });
                }
                Value::Spin(v)
            }
            Kind::Check { .. } => {
                let raw = value.ok_or(OptionError::MissingValue(spec.name))?;
                let v = match raw.to_ascii_lowercase().as_str() {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(OptionError::NotABool {
                            name: spec.name,
                            value: raw.to_string(),
                        });
                    }
                };
                Value::Check(v)
            }
            Kind::Str { default } => Value::Str(value.unwrap_or(default).to_string()),
        };
        self.values[idx] = parsed.clone();
        Ok(Applied {
            name: spec.name,
            value: parsed,
            clears_tt: spec.clears_tt,
        })
    }
}

/// Linie `option name ...` wysyłane w odpowiedzi na `uci`.
pub fn uci_lines() -> Vec<String> {
    SPECS
        .iter()
        .map(|s| match s.kind {
            Kind::Spin { default, min, max } => {
                format!(
                    "option name {} type spin default {default} min {min} max {max}",
                    s.name
                )
            }
            Kind::Check { default } => {
                format!("option name {} type check default {default}", s.name)
            }
            Kind::Button => format!("option name {} type button", s.name),
            Kind::Str { default } => {
                format!("option name {} type string default {default}", s.name)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_case_insensitively() {
        for (i, a) in SPECS.iter().enumerate() {
            for b in &SPECS[i + 1..] {
                assert!(!a.name.eq_ignore_ascii_case(b.name), "duplikat {}", a.name);
            }
        }
    }

    #[test]
    fn defaults_are_inside_ranges() {
        for s in SPECS {
            if let Kind::Spin { default, min, max } = s.kind {
                assert!(min <= default && default <= max, "{}", s.name);
            }
        }
    }

    #[test]
    fn zero_threads_and_zero_hash_are_rejected() {
        let mut o = Options::default();
        assert!(matches!(
            o.set("Threads", Some("0")),
            Err(OptionError::OutOfRange { .. })
        ));
        assert!(matches!(
            o.set("Hash", Some("0")),
            Err(OptionError::OutOfRange { .. })
        ));
        assert_eq!(o.spin("Threads"), 1, "wartość nie zmieniona po błędzie");
        assert_eq!(o.spin("Hash"), 16);
    }

    #[test]
    fn boundaries_are_accepted() {
        let mut o = Options::default();
        assert!(o.set("Threads", Some(&MAX_THREADS.to_string())).is_ok());
        assert!(
            o.set("Threads", Some(&(MAX_THREADS + 1).to_string()))
                .is_err()
        );
        assert!(o.set("Hash", Some(&MAX_HASH_MB.to_string())).is_ok());
        assert!(o.set("Move Overhead", Some("0")).is_ok());
        assert!(o.set("Move Overhead", Some("-1")).is_err());
        for removed in [
            "MultiPV",
            "Ponder",
            "UCI_ShowWDL",
            "SyzygyPath",
            "SyzygyProbeDepth",
            "SyzygyProbeLimit",
            "Syzygy50MoveRule",
        ] {
            assert!(
                matches!(o.set(removed, Some("1")), Err(OptionError::Unknown(_))),
                "{removed}"
            );
        }
    }

    #[test]
    fn garbage_values_are_rejected() {
        let mut o = Options::default();
        assert!(matches!(
            o.set("Hash", Some("dużo")),
            Err(OptionError::NotANumber { .. })
        ));
        assert!(matches!(
            o.set("Hash", Some("99999999999999999999")),
            Err(OptionError::NotANumber { .. })
        ));
        assert!(matches!(
            o.set("Hash", None),
            Err(OptionError::MissingValue(_))
        ));
        assert!(matches!(
            o.set("UCI_Chess960", Some("tak")),
            Err(OptionError::NotABool { .. })
        ));
        assert!(matches!(
            o.set("Nieistnieje", Some("1")),
            Err(OptionError::Unknown(_))
        ));
    }

    #[test]
    fn names_are_case_insensitive_and_strings_keep_spaces() {
        let mut o = Options::default();
        o.set("uci_chess960", Some("TRUE")).unwrap();
        assert!(o.check("UCI_Chess960"));
        o.set("evalfile", Some("/tb/wdl dir:/tb/dtz")).unwrap();
        assert_eq!(o.string("EvalFile"), "/tb/wdl dir:/tb/dtz");
    }

    #[test]
    fn options_affecting_eval_request_tt_clear() {
        let mut o = Options::default();
        assert!(o.set("EvalFile", Some("x.nnue")).unwrap().clears_tt);
        assert!(o.set("Clear Hash", None).unwrap().clears_tt);
        assert!(!o.set("Threads", Some("1")).unwrap().clears_tt);
    }
}
