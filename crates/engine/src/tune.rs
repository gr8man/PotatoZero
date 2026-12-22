//! Tunable search constants (SPSA): every value is a UCI spin option with the same name.
//!
//! The defaults are the constants the search was tuned with; `scripts/spsa.py` reads the
//! table from the engine's `uci` output (name, default, min, max) and the step sizes from
//! [`PARAMS`] via `potatozero tune-params`. Values in tenths/hundredths are noted per param.

/// One tunable constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Param {
    pub name: &'static str,
    pub default: i32,
    pub min: i32,
    pub max: i32,
    /// SPSA perturbation at the end of tuning (`c_end`).
    pub step: i32,
}

macro_rules! params {
    ($($field:ident $name:literal $def:literal $min:literal $max:literal $step:literal;)*) => {
        /// Current values of the tunable constants.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct Tune {
            $(pub $field: i32,)*
        }

        impl Default for Tune {
            fn default() -> Self {
                Self { $($field: $def,)* }
            }
        }

        /// All tunable constants, in UCI order.
        pub const PARAMS: &[Param] = &[
            $(Param { name: $name, default: $def, min: $min, max: $max, step: $step },)*
        ];

        impl Tune {
            /// Sets the constant called `name` (case-insensitive); `false` when unknown.
            pub fn set(&mut self, name: &str, v: i32) -> bool {
                $(if name.eq_ignore_ascii_case($name) {
                    self.$field = v;
                    return true;
                })*
                false
            }

            /// Value of the constant called `name`.
            pub fn get(&self, name: &str) -> Option<i32> {
                $(if name.eq_ignore_ascii_case($name) {
                    return Some(self.$field);
                })*
                None
            }
        }
    };
}

params! {
    razor_mul "T_RazorMul" 250 100 500 15;
    rfp_mul "T_RfpMul" 80 30 160 6;
    rfp_ttpv "T_RfpTtPv" 40 0 100 6;
    fut_base "T_FutBase" 100 0 250 10;
    fut_mul "T_FutMul" 100 40 200 8;
    fut_ttpv "T_FutTtPv" 50 0 120 8;
    hist_prune "T_HistPrune" 2048 512 6000 200;
    see_quiet "T_SeeQuiet" 50 10 120 5;
    see_noisy "T_SeeNoisy" 90 30 200 8;
    lmp_base "T_LmpBase" 3 1 8 1;
    // LMR table: base / 100 + ln(d) ln(m) / (div / 100).
    lmr_base "T_LmrBase" 75 0 150 8;
    lmr_div "T_LmrDiv" 225 120 400 12;
    lmr_hist_quiet "T_LmrHistQuiet" 16384 4000 40000 1500;
    lmr_hist_noisy "T_LmrHistNoisy" 8192 2000 24000 800;
    lmr_deeper "T_LmrDeeper" 60 10 150 6;
    nmp_base "T_NmpBase" 3 1 6 1;
    nmp_eval_div "T_NmpEvalDiv" 200 80 400 15;
    // Singular beta: tt_score - mul * depth / 10.
    sing_mul "T_SingMul" 20 5 50 3;
    dext_margin "T_DextMargin" 25 5 60 4;
    hist_bonus_mul "T_HistBonusMul" 300 100 600 20;
    hist_bonus_sub "T_HistBonusSub" 250 0 500 20;
    asp_delta "T_AspDelta" 25 8 60 3;
    probcut_margin "T_ProbcutMargin" 200 50 400 15;
    // Per-cutoff scales in percent (100 = as tuned), on top of the constants above: one knob
    // per pruning/reduction rule, to widen or narrow it as a whole (e.g. from `kalibruj`).
    // Eval margins (razoring, RFP, futility, probcut) are also scaled by `PruneScale`.
    scale_razor "T_ScaleRazor" 100 25 400 6;
    scale_rfp "T_ScaleRfp" 100 25 400 6;
    scale_fut "T_ScaleFut" 100 25 400 6;
    scale_probcut "T_ScaleProbcut" 100 25 400 6;
    scale_see "T_ScaleSee" 100 25 400 6;
    scale_hist_prune "T_ScaleHistPrune" 100 25 400 6;
    scale_lmp "T_ScaleLmp" 100 25 400 6;
    scale_nmp "T_ScaleNmp" 100 25 400 6;
    scale_lmr "T_ScaleLmr" 100 25 400 6;
    scale_singular "T_ScaleSingular" 100 25 400 6;
}

/// `x * pct / 100` (exact for the default 100).
#[inline]
pub fn pct(x: i32, pct: i32) -> i32 {
    if pct == 100 { x } else { x * pct / 100 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_matches_defaults_and_names_are_unique() {
        let t = Tune::default();
        for (i, p) in PARAMS.iter().enumerate() {
            assert_eq!(t.get(p.name), Some(p.default), "{}", p.name);
            assert!(p.min <= p.default && p.default <= p.max, "{}", p.name);
            assert!(p.step > 0, "{}", p.name);
            assert!(
                PARAMS[..i]
                    .iter()
                    .all(|q| !q.name.eq_ignore_ascii_case(p.name))
            );
        }
        let mut t = Tune::default();
        assert!(t.set("t_razormul", 300));
        assert_eq!(t.razor_mul, 300);
        assert!(!t.set("Nope", 1));
        assert_eq!(t.get("Nope"), None);
    }
}

/// Range of the `PruneScale` option ([`crate::search::Features::margin_pct`]).
pub const PRUNE_SCALE_RANGE: std::ops::RangeInclusive<i32> = 25..=400;

/// Applies search parameters stored with a net (`nnue::params`) to `f`: `T_*` constants and
/// `PruneScale`. Names for which `skip` is true (set explicitly by the user) are left as
/// they are. Returns the entries that were ignored (unknown name or out of range).
pub fn apply_net_params(
    f: &mut crate::search::Features,
    params: &[(String, i32)],
    skip: impl Fn(&str) -> bool,
) -> Vec<String> {
    let mut ignored = Vec::new();
    for (name, v) in params {
        if skip(name) {
            continue;
        }
        if name.eq_ignore_ascii_case("PruneScale") {
            if PRUNE_SCALE_RANGE.contains(v) {
                f.margin_pct = *v;
                continue;
            }
        } else if let Some(p) = PARAMS.iter().find(|p| p.name.eq_ignore_ascii_case(name))
            && (p.min..=p.max).contains(v)
        {
            f.tune.set(p.name, *v);
            continue;
        }
        ignored.push(format!("{name}={v}"));
    }
    ignored
}

#[cfg(test)]
mod net_params_tests {
    use super::*;
    use crate::search::Features;

    #[test]
    fn applies_known_skips_explicit_and_reports_bad() {
        let mut f = Features::default();
        let p = vec![
            ("T_RazorMul".to_string(), 300),
            ("PruneScale".to_string(), 116),
            ("T_RfpMul".to_string(), 90),
            ("T_FutMul".to_string(), 9999),
            ("Nope".to_string(), 1),
        ];
        let bad = apply_net_params(&mut f, &p, |n| n.eq_ignore_ascii_case("t_rfpmul"));
        assert_eq!(f.tune.razor_mul, 300);
        assert_eq!(f.margin_pct, 116);
        assert_eq!(f.tune.rfp_mul, 80, "explicit option wins");
        assert_eq!(f.tune.fut_mul, 100);
        assert_eq!(bad, vec!["T_FutMul=9999".to_string(), "Nope=1".to_string()]);
    }
}
