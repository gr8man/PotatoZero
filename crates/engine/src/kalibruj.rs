//! Calibration of pruning margins for a net: how far the search result drifts from the static
//! eval, measured with the net's own search (no teacher bias from the data labels).
//!
//! `potatozero kalibruj --net SIEC.nnue [--ref WZOR.nnue] [--limit 5000] [--nodes 5000]
//!  [--threads T] [--hash MB] DANE.txt...`
//!
//! The pruning rules (razoring, futility, RFP, SEE) assume the search result stays within a
//! fixed number of centipawns of the static eval. That spread depends on the net. For a sample
//! of positions (datagen format, one in every `k` lines so the sample covers the whole file;
//! in check, game over, best move not quiet and mate/TB scores are skipped like in datagen)
//! this computes `|search(depth d) - static eval|` for d = 2, 4, 6 and for `--nodes`, and
//! prints the quantiles. With `--ref` the same is done for the reference net and the ratio of
//! the 90% and 95% quantiles at depths 2-6 gives the margin factor: how much wider (> 1) or
//! narrower (< 1) the margins tuned for the reference net should be for this net.
//! The last line is `WSPOLCZYNNIK_MARGINESOW <f>` for scripts.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use chess::Position;
use nnue::{AccStack, Network};

use crate::movepick::is_quiet;
use crate::score::TB_WIN_IN_MAX_PLY;
use crate::search::searcher_with_hash;
use crate::time::Limits;

/// Fixed search depths of the calibration (the depths where the margins act).
pub const GLEBOKOSCI: [i32; 3] = [2, 4, 6];
/// Quantiles reported (in %).
pub const KWANTYLE: [f64; 5] = [50.0, 75.0, 90.0, 95.0, 99.0];

/// `kalibruj` settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub inputs: Vec<PathBuf>,
    pub net: PathBuf,
    pub reference: Option<PathBuf>,
    pub limit: usize,
    pub nodes: u64,
    pub threads: usize,
    pub hash_mb: usize,
}

impl Config {
    pub fn parse(args: &[String]) -> Result<Config, String> {
        let mut c = Config {
            inputs: Vec::new(),
            net: PathBuf::new(),
            reference: None,
            limit: 5000,
            nodes: 5000,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            hash_mb: 16,
        };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut val = || it.next().cloned().ok_or(format!("{a} wymaga wartości"));
            match a.as_str() {
                "--net" => c.net = PathBuf::from(val()?),
                "--ref" => c.reference = Some(PathBuf::from(val()?)),
                "--limit" => c.limit = val()?.parse().map_err(|_| "--limit: liczba")?,
                "--nodes" => c.nodes = val()?.parse().map_err(|_| "--nodes: liczba")?,
                "--threads" => c.threads = val()?.parse().map_err(|_| "--threads: liczba")?,
                "--hash" => c.hash_mb = val()?.parse().map_err(|_| "--hash: liczba")?,
                s if s.starts_with("--") => return Err(format!("nieznana opcja {s}")),
                _ => c.inputs.push(PathBuf::from(a)),
            }
        }
        if c.inputs.is_empty() || c.net.as_os_str().is_empty() {
            return Err("podaj --net i pliki z danymi".into());
        }
        if c.limit < 100 || c.nodes == 0 || c.threads == 0 || c.hash_mb == 0 {
            return Err("--limit >= 100, --nodes, --threads i --hash > 0".into());
        }
        Ok(c)
    }
}

/// Gaps `|search - static|` (cp) of one net: one vector per depth in [`GLEBOKOSCI`], then
/// one for the node limit.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rozrzut {
    pub per_limit: Vec<Vec<i32>>,
}

/// `q`-th percentile (0..=100) of sorted `v` (nearest rank).
pub fn kwantyl(v: &[i32], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let i = ((v.len() - 1) as f64 * q / 100.0).round() as usize;
    f64::from(v[i.min(v.len() - 1)])
}

/// Margin factor of `net` vs `reference`: geometric mean of the ratios of the 90% and 95%
/// quantiles at the fixed depths. `None` when a reference quantile is 0.
pub fn wspolczynnik(net: &Rozrzut, reference: &Rozrzut) -> Option<f64> {
    let mut log_sum = 0.0;
    let mut n = 0.0;
    for d in 0..GLEBOKOSCI.len() {
        for q in [90.0, 95.0] {
            let a = kwantyl(&net.per_limit[d], q);
            let b = kwantyl(&reference.per_limit[d], q);
            if a <= 0.0 || b <= 0.0 {
                return None;
            }
            log_sum += (a / b).ln();
            n += 1.0;
        }
    }
    Some((log_sum / n).exp())
}

/// Reads up to `limit` FENs spread evenly over the inputs (every `k`-th valid line).
fn read_sample(inputs: &[PathBuf], limit: usize) -> io::Result<Vec<String>> {
    let mut all = Vec::new();
    for path in inputs {
        for line in BufReader::new(File::open(path)?).lines() {
            let line = line?;
            let fen = line.split('|').next().unwrap_or("").trim();
            if !fen.is_empty() && Position::from_fen(fen).is_ok() {
                all.push(fen.to_string());
            }
        }
    }
    let k = all.len().div_ceil(limit).max(1);
    Ok(all.into_iter().step_by(k).take(limit).collect())
}

/// Static eval and the gaps for one position, or `None` when it is skipped.
fn zmierz(
    s: &mut crate::search::Searcher,
    net: &Network,
    fen: &str,
    nodes: u64,
) -> Option<Vec<i32>> {
    let mut pos = Position::from_fen(fen).ok()?;
    if pos.in_check() || crate::datagen::game_over(&pos).is_some() {
        return None;
    }
    let mut acc = AccStack::new(net.hidden, 1);
    acc.refresh(0, &pos, net);
    let stat = acc.evaluate(0, pos.side_to_move(), net);
    let mut gaps = Vec::with_capacity(GLEBOKOSCI.len() + 1);
    let limits = GLEBOKOSCI
        .iter()
        .map(|&d| Limits::depth(d))
        .chain(std::iter::once(Limits {
            nodes: Some(nodes),
            ..Limits::default()
        }));
    for l in limits {
        s.new_game();
        let r = s.search(&mut pos, &l, &mut |_| {});
        if !is_quiet(&pos, r.best) || r.score.abs() >= TB_WIN_IN_MAX_PLY {
            return None;
        }
        gaps.push((r.score - stat).abs());
    }
    Some(gaps)
}

/// Measures the gaps of `net` on `fens` with `threads` threads.
pub fn rozrzut(
    net: &Arc<Network>,
    params: &[(String, i32)],
    fens: &[String],
    cfg: &Config,
) -> Rozrzut {
    let mut features = crate::search::Features::default();
    let ignored = crate::tune::apply_net_params(&mut features, params, |_| false);
    if !ignored.is_empty() {
        eprintln!("pominięte parametry sieci: {}", ignored.join(" "));
    }
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Vec<i32>>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..cfg.threads {
            scope.spawn(|| {
                let mut s = searcher_with_hash(cfg.hash_mb);
                s.set_network(Some(Arc::clone(net)));
                s.set_features(features);
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= fens.len() {
                        break;
                    }
                    if let Some(g) = zmierz(&mut s, net, &fens[i], cfg.nodes) {
                        local.push(g);
                    }
                }
                out.lock().expect("wyniki").extend(local);
            });
        }
    });
    let rows = out.into_inner().expect("wyniki");
    let mut per_limit = vec![Vec::with_capacity(rows.len()); GLEBOKOSCI.len() + 1];
    for r in rows {
        for (j, g) in r.into_iter().enumerate() {
            per_limit[j].push(g);
        }
    }
    for v in &mut per_limit {
        v.sort_unstable();
    }
    Rozrzut { per_limit }
}

fn wypisz(nazwa: &str, r: &Rozrzut, nodes: u64) {
    println!("{nazwa}: pozycji {}", r.per_limit[0].len());
    let etykiety = GLEBOKOSCI
        .iter()
        .map(|d| format!("głębokość {d}"))
        .chain(std::iter::once(format!("{nodes} węzłów")));
    for (et, v) in etykiety.zip(&r.per_limit) {
        let q: Vec<String> = KWANTYLE
            .iter()
            .map(|&q| format!("{q:.0}% {:.0}", kwantyl(v, q)))
            .collect();
        println!("  {et:>15}: |szukanie - statyczna| cp: {}", q.join("  "));
    }
}

pub fn run(cfg: &Config) -> Result<Option<f64>, String> {
    let fens = read_sample(&cfg.inputs, cfg.limit).map_err(|e| e.to_string())?;
    if fens.len() < 100 {
        return Err(format!("za mało pozycji ({})", fens.len()));
    }
    let net = Arc::new(Network::load(&cfg.net)?);
    let r = rozrzut(&net, &nnue::params::load(&cfg.net)?, &fens, cfg);
    wypisz(&cfg.net.display().to_string(), &r, cfg.nodes);
    let Some(ref_path) = &cfg.reference else {
        return Ok(None);
    };
    let wz = Arc::new(Network::load(ref_path)?);
    let rw = rozrzut(&wz, &nnue::params::load(ref_path)?, &fens, cfg);
    wypisz(&ref_path.display().to_string(), &rw, cfg.nodes);
    let f = wspolczynnik(&r, &rw).ok_or("zerowy kwantyl wzorca")?;
    println!("WSPOLCZYNNIK_MARGINESOW {f:.4}");
    Ok(Some(f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kwantyl_and_wspolczynnik() {
        let v: Vec<i32> = (0..=100).collect();
        assert_eq!(kwantyl(&v, 50.0), 50.0);
        assert_eq!(kwantyl(&v, 95.0), 95.0);
        assert_eq!(kwantyl(&[], 50.0), 0.0);
        let base = Rozrzut {
            per_limit: vec![v.clone(); GLEBOKOSCI.len() + 1],
        };
        let wide = Rozrzut {
            per_limit: vec![v.iter().map(|x| x * 2).collect(); GLEBOKOSCI.len() + 1],
        };
        assert!((wspolczynnik(&base, &base).unwrap() - 1.0).abs() < 1e-12);
        assert!((wspolczynnik(&wide, &base).unwrap() - 2.0).abs() < 1e-12);
        let zero = Rozrzut {
            per_limit: vec![vec![0; 10]; GLEBOKOSCI.len() + 1],
        };
        assert!(wspolczynnik(&base, &zero).is_none());
    }

    #[test]
    fn config_requires_net_and_data() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(Config::parse(&a(&["d.txt"])).is_err());
        assert!(Config::parse(&a(&["--net", "n.nnue"])).is_err());
        let c = Config::parse(&a(&[
            "--net", "n.nnue", "--ref", "r.nnue", "--limit", "200", "d.txt",
        ]))
        .unwrap();
        assert_eq!(c.limit, 200);
        assert_eq!(c.reference, Some(PathBuf::from("r.nnue")));
        assert!(Config::parse(&a(&["--net", "n", "--limit", "5", "d"])).is_err());
    }
}
