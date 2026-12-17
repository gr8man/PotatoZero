//! Test zadań taktycznych (jak walidator puzzli w chess_v2): ile zadań z Lichessa silnik
//! rozwiązuje przy stałej liczbie węzłów na ruch.
//!
//! `potatozero zadania [--plik books/zadania.csv] [--czas 300 | --nodes N] [--threads T]
//! [--limit N] [--hash MB] [--silnik ŚCIEŻKA] [--wynik WYNIK.csv] [--porownaj STARY.csv]`
//!
//! Zadanie: pierwszy ruch z rozwiązania gra przeciwnik, potem silnik musi trafić każdy swój
//! ruch (ruchy przeciwnika są z rozwiązania). Dowolny ruch dający mata też rozwiązuje zadanie.
//! Każdy ruch to osobne wyszukiwanie na jednym wątku z limitem czasu `--czas` ms (domyślnie
//! 300) albo stałą liczbą węzłów `--nodes` (wtedy wynik jest w pełni powtarzalny); przed
//! każdym zadaniem stan silnika jest czyszczony (`ucinewgame`). Przy limicie czasu wynik
//! zależy od obciążenia maszyny: porównywać przebiegi przy podobnym obciążeniu i liczbie
//! wątków nie większej niż liczba wolnych rdzeni.
//!
//! Bez `--silnik` liczy ten silnik (w procesie, z wbudowaną siecią); z `--silnik` steruje
//! dowolną binarką UCI (np. `chess_v2`, starsza wersja v3) — jeden proces na wątek.
//!
//! Wynik: postęp na bieżąco (dobrze / źle), na końcu odsetek rozwiązanych ogółem
//! i w przedziałach rankingu, błędy wg ruchu silnika, na którym zagrał inaczej, oraz
//! `--pokaz N` (domyślnie 15) najłatwiejszych nierozwiązanych zadań z ruchem zagranym
//! i oczekiwanym (z linkiem do Lichessa). Podaje też ranking silnika na skali zadań Lichessa
//! (patrz [`ranking_silnika`]), także na bieżąco w postępie. `--wynik` zapisuje CSV
//! (`id,ranking,ok,polruch,ruch,oczekiwany,inny_mat`), a `--porownaj` porównuje z takim
//! plikiem z innego przebiegu (ile zadań zyskano / stracono).

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use chess::{Position, generate_legal};

use crate::search::{Searcher, searcher_with_hash};
use crate::time::Limits;

/// Przedziały rankingu do raportu (dolna granica włącznie).
const BANDS: [(u32, u32); 7] = [
    (0, 1500),
    (1500, 2000),
    (2000, 2400),
    (2400, 2600),
    (2600, 2800),
    (2800, 3000),
    (3000, 9999),
];

/// Limit na jeden ruch silnika.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    /// Milisekundy (`go movetime`).
    Czas(u64),
    /// Węzły (`go nodes`).
    Wezly(u64),
}

impl std::fmt::Display for Limit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Limit::Czas(ms) => write!(f, "{ms} ms na ruch"),
            Limit::Wezly(n) => write!(f, "{n} węzłów na ruch"),
        }
    }
}

/// Ustawienia testu.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub plik: PathBuf,
    pub limit_ruchu: Limit,
    pub threads: usize,
    pub limit: Option<usize>,
    pub hash_mb: usize,
    pub silnik: Option<PathBuf>,
    pub wynik: Option<PathBuf>,
    pub porownaj: Option<PathBuf>,
    /// Ile najłatwiejszych nierozwiązanych zadań wypisać.
    pub pokaz: usize,
    /// Plik JSON z podsumowaniem (dla statystyk w CI).
    pub json: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            plik: PathBuf::from("books/zadania.csv"),
            limit_ruchu: Limit::Czas(300),
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            limit: None,
            hash_mb: 16,
            silnik: None,
            wynik: None,
            porownaj: None,
            pokaz: 15,
            json: None,
        }
    }
}

impl Config {
    /// Wczytuje argumenty po słowie `zadania`.
    pub fn parse(args: &[String]) -> Result<Config, String> {
        let mut c = Config::default();
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            let mut val = || {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("{flag}: brak wartości"))
            };
            let num = |v: String| -> Result<u64, String> {
                v.parse().map_err(|_| format!("{flag}: zła liczba `{v}`"))
            };
            match flag.as_str() {
                "--plik" => c.plik = PathBuf::from(val()?),
                "--nodes" => c.limit_ruchu = Limit::Wezly(num(val()?)?.max(1)),
                "--czas" => c.limit_ruchu = Limit::Czas(num(val()?)?.max(1)),
                "--threads" => c.threads = num(val()?)?.max(1) as usize,
                "--limit" => c.limit = Some(num(val()?)? as usize),
                "--hash" => c.hash_mb = num(val()?)?.max(1) as usize,
                "--silnik" => c.silnik = Some(PathBuf::from(val()?)),
                "--wynik" => c.wynik = Some(PathBuf::from(val()?)),
                "--porownaj" => c.porownaj = Some(PathBuf::from(val()?)),
                "--pokaz" => c.pokaz = num(val()?)? as usize,
                "--json" => c.json = Some(PathBuf::from(val()?)),
                _ => return Err(format!("nieznana opcja {flag}")),
            }
        }
        Ok(c)
    }
}

/// Zadanie z pliku: pozycja przed ruchem przeciwnika i ruchy rozwiązania (UCI).
#[derive(Debug, Clone)]
pub struct Zadanie {
    pub id: String,
    pub fen: String,
    pub moves: Vec<String>,
    pub rating: u32,
}

/// Wczytuje CSV `id,fen,moves,rating[,...]` (pierwszy wiersz to nagłówek).
pub fn wczytaj(plik: &std::path::Path) -> io::Result<Vec<Zadanie>> {
    let text = std::fs::read_to_string(plik)?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        let bad = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("wiersz {}: {line}", n + 1),
            )
        };
        if f.len() < 4 {
            return Err(bad());
        }
        out.push(Zadanie {
            id: f[0].to_string(),
            fen: f[1].to_string(),
            moves: f[2].split(' ').map(String::from).collect(),
            rating: f[3].parse().map_err(|_| bad())?,
        });
    }
    Ok(out)
}

/// Wynik jednego zadania.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wynik {
    /// Rozwiązane (wszystkie ruchy trafione albo mat innym ruchem).
    pub ok: bool,
    /// Rozwiązane matem innym niż w rozwiązaniu.
    pub inny_mat: bool,
    /// Półruch rozwiązania, na którym silnik zagrał inaczej (przy `ok` = ostatni sprawdzony).
    pub polruch: usize,
    /// Ruch zagrany przez silnik w tym miejscu (pusty, gdy wszystko trafione).
    pub ruch: String,
    /// Ruch z rozwiązania w tym miejscu.
    pub oczekiwany: String,
}

impl Wynik {
    fn trafione(polruch: usize) -> Wynik {
        Wynik {
            ok: true,
            inny_mat: false,
            polruch,
            ruch: String::new(),
            oczekiwany: String::new(),
        }
    }

    /// Numer ruchu silnika (1 = pierwszy ruch, który silnik ma znaleźć).
    pub fn ruch_silnika(&self) -> usize {
        self.polruch.div_ceil(2)
    }
}

/// Źródło ruchów: ten silnik w procesie albo zewnętrzna binarka UCI.
trait Gracz {
    fn nowa_partia(&mut self) -> io::Result<()>;
    /// Najlepszy ruch (UCI) w pozycji `fen` po ruchach `moves`.
    fn ruch(
        &mut self,
        pos: &mut Position,
        fen: &str,
        moves: &[String],
        lim: Limit,
    ) -> io::Result<String>;
}

struct Wewnetrzny(Searcher);

impl Gracz for Wewnetrzny {
    fn nowa_partia(&mut self) -> io::Result<()> {
        self.0.new_game();
        Ok(())
    }

    fn ruch(
        &mut self,
        pos: &mut Position,
        _fen: &str,
        _moves: &[String],
        lim: Limit,
    ) -> io::Result<String> {
        let limits = match lim {
            Limit::Wezly(n) => Limits {
                nodes: Some(n),
                ..Limits::default()
            },
            Limit::Czas(ms) => Limits {
                movetime: Some(ms),
                ..Limits::default()
            },
        };
        let r = self.0.search(pos, &limits, &mut |_| {});
        Ok(pos.move_to_uci(r.best))
    }
}

struct Zewnetrzny {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Zewnetrzny {
    fn start(path: &std::path::Path, hash_mb: usize) -> io::Result<Zewnetrzny> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child.stdin.take().expect("stdin");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let mut e = Zewnetrzny {
            child,
            stdin,
            stdout,
        };
        e.send("uci")?;
        e.wait_for("uciok")?;
        e.send(&format!("setoption name Hash value {hash_mb}"))?;
        e.send("setoption name Threads value 1")?;
        e.send("isready")?;
        e.wait_for("readyok")?;
        Ok(e)
    }

    fn send(&mut self, line: &str) -> io::Result<()> {
        writeln!(self.stdin, "{line}")?;
        self.stdin.flush()
    }

    /// Czyta wiersze do pierwszego zaczynającego się od `prefix`; zwraca ten wiersz.
    fn wait_for(&mut self, prefix: &str) -> io::Result<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.stdout.read_line(&mut line)? == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("silnik zakończył się przed `{prefix}`"),
                ));
            }
            if line.starts_with(prefix) {
                return Ok(line.trim().to_string());
            }
        }
    }
}

impl Drop for Zewnetrzny {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

impl Gracz for Zewnetrzny {
    fn nowa_partia(&mut self) -> io::Result<()> {
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.wait_for("readyok").map(|_| ())
    }

    fn ruch(
        &mut self,
        _pos: &mut Position,
        fen: &str,
        moves: &[String],
        lim: Limit,
    ) -> io::Result<String> {
        let mut cmd = format!("position fen {fen}");
        if !moves.is_empty() {
            cmd.push_str(" moves ");
            cmd.push_str(&moves.join(" "));
        }
        self.send(&cmd)?;
        self.send(&match lim {
            Limit::Wezly(n) => format!("go nodes {n}"),
            Limit::Czas(ms) => format!("go movetime {ms}"),
        })?;
        let line = self.wait_for("bestmove")?;
        Ok(line.split_whitespace().nth(1).unwrap_or("0000").to_string())
    }
}

/// Czy ruch `uci` w pozycji `pos` daje mata.
fn daje_mata(pos: &Position, uci: &str) -> bool {
    let Some(m) = pos.parse_uci_move(uci) else {
        return false;
    };
    let mut p = pos.clone();
    p.do_move(m);
    p.in_check() && generate_legal(&p).is_empty()
}

fn rozwiaz(g: &mut dyn Gracz, z: &Zadanie, lim: Limit) -> io::Result<Wynik> {
    g.nowa_partia()?;
    let mut pos = Position::from_fen(&z.fen)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e:?}", z.id)))?;
    for (i, text) in z.moves.iter().enumerate() {
        let expected = pos.parse_uci_move(text).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: nielegalny ruch {text}", z.id),
            )
        })?;
        if i % 2 == 1 {
            let found = g.ruch(&mut pos, &z.fen, &z.moves[..i], lim)?;
            if found != *text {
                let mat = daje_mata(&pos, &found);
                return Ok(Wynik {
                    ok: mat,
                    inny_mat: mat,
                    polruch: i,
                    ruch: found,
                    oczekiwany: text.clone(),
                });
            }
        }
        pos.do_move(expected);
    }
    Ok(Wynik::trafione(z.moves.len().saturating_sub(1)))
}

/// Ranking silnika na skali zadań Lichessa: takie R, że oczekiwana liczba rozwiązanych
/// (wzór Elo `1 / (1 + 10^((ranking zadania − R) / 400))`) równa się faktycznej. Przy wszystkich
/// (albo żadnym) rozwiązanych zadaniu ranking jest nieograniczony: wtedy granica przedziału
/// szukania z `+`/`-`.
pub fn ranking_silnika(wyniki: impl Iterator<Item = (u32, bool)> + Clone) -> (f64, bool) {
    let (n, ok) = wyniki
        .clone()
        .fold((0usize, 0usize), |(n, k), (_, w)| (n + 1, k + w as usize));
    let oczekiwane = |r: f64| -> f64 {
        wyniki
            .clone()
            .map(|(rp, _)| 1.0 / (1.0 + 10f64.powf((f64::from(rp) - r) / 400.0)))
            .sum()
    };
    let (mut lo, mut hi) = (0.0f64, 5000.0f64);
    if n == 0 || ok == 0 {
        return (lo, false);
    }
    if ok == n {
        return (hi, false);
    }
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if oczekiwane(mid) < ok as f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    ((lo + hi) / 2.0, true)
}

/// Ranking do wypisania (`>5000` / `<0`, gdy nieograniczony).
fn ranking_tekst(r: (f64, bool)) -> String {
    match r {
        (v, true) => format!("{v:.0}"),
        (v, false) if v > 0.0 => format!(">{v:.0}"),
        (v, false) => format!("<{v:.0}"),
    }
}

/// Podsumowanie przebiegu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Podsumowanie {
    pub zadan: usize,
    pub rozwiazanych: usize,
}

/// Uruchamia test i wypisuje raport na stdout.
pub fn run(cfg: &Config) -> io::Result<Podsumowanie> {
    let mut zadania = wczytaj(&cfg.plik)?;
    // Podzbiór rozłożony równo po pliku (plik jest posortowany po rankingu), żeby zachować
    // rozkład trudności.
    if let Some(n) = cfg.limit.filter(|&n| n < zadania.len()) {
        let len = zadania.len();
        let wybrane: Vec<Zadanie> = (0..n).map(|i| zadania[i * len / n].clone()).collect();
        zadania = wybrane;
    }
    let kto = cfg
        .silnik
        .as_ref()
        .map_or_else(|| "ten silnik".to_string(), |p| p.display().to_string());
    eprintln!(
        "zadania: {} z {}, {}, {} wątków, silnik: {kto}",
        zadania.len(),
        cfg.plik.display(),
        cfg.limit_ruchu,
        cfg.threads
    );

    let next = AtomicUsize::new(0);
    let wyniki: Mutex<Vec<Option<Wynik>>> = Mutex::new(vec![None; zadania.len()]);
    let done = AtomicUsize::new(0);
    let zle = AtomicUsize::new(0);
    // Postęp co ok. 2% zadań (najmniej co 50).
    let co_ile = (zadania.len() / 50).max(50);
    let start = Instant::now();
    let blad: Mutex<Option<io::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..cfg.threads.min(zadania.len().max(1)) {
            scope.spawn(|| {
                let mut gracz: Box<dyn Gracz> = match &cfg.silnik {
                    Some(p) => match Zewnetrzny::start(p, cfg.hash_mb) {
                        Ok(e) => Box::new(e),
                        Err(e) => {
                            *blad.lock().unwrap() = Some(e);
                            return;
                        }
                    },
                    None => Box::new(Wewnetrzny(searcher_with_hash(cfg.hash_mb))),
                };
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(z) = zadania.get(i) else { return };
                    match rozwiaz(gracz.as_mut(), z, cfg.limit_ruchu) {
                        Ok(w) => {
                            if !w.ok {
                                zle.fetch_add(1, Ordering::Relaxed);
                            }
                            wyniki.lock().unwrap()[i] = Some(w);
                        }
                        Err(e) => {
                            *blad.lock().unwrap() = Some(e);
                            next.store(usize::MAX / 2, Ordering::Relaxed);
                            return;
                        }
                    }
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if d.is_multiple_of(co_ile) || d == zadania.len() {
                        let z = zle.load(Ordering::Relaxed);
                        let t = start.elapsed().as_secs_f64();
                        let reszta = t / d as f64 * (zadania.len() - d) as f64;
                        // Ranking z dotąd policzonych zadań.
                        let r = {
                            let w = wyniki.lock().unwrap();
                            let pary: Vec<(u32, bool)> = zadania
                                .iter()
                                .zip(w.iter())
                                .filter_map(|(zd, w)| w.as_ref().map(|w| (zd.rating, w.ok)))
                                .collect();
                            ranking_silnika(pary.iter().copied())
                        };
                        eprintln!(
                            "  [{d:>6}/{}]  dobrze {:>6} ({:5.1}%)  źle {z:>5}  ranking {:>5}  \
                             | {:.0} s, zostało ok. {:.0} min",
                            zadania.len(),
                            d - z,
                            100.0 * (d - z) as f64 / d as f64,
                            ranking_tekst(r),
                            t,
                            reszta / 60.0
                        );
                    }
                }
            });
        }
    });
    if let Some(e) = blad.into_inner().unwrap() {
        return Err(e);
    }
    let wyniki: Vec<Wynik> = wyniki
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|w| w.expect("każde zadanie policzone"))
        .collect();

    let n = zadania.len().max(1);
    let ok = wyniki.iter().filter(|w| w.ok).count();
    let inny_mat = wyniki.iter().filter(|w| w.inny_mat).count();
    let zle = zadania.len() - ok;
    let proc = |k: usize, n: usize| 100.0 * k as f64 / n.max(1) as f64;
    println!();
    println!(
        "Rozwiązane: {ok} / {} ({:.2}%), w tym {inny_mat} innym matem; źle: {zle} ({:.2}%); {:.0} s",
        zadania.len(),
        proc(ok, n),
        proc(zle, n),
        start.elapsed().as_secs_f64()
    );
    let r = ranking_silnika(zadania.iter().zip(&wyniki).map(|(z, w)| (z.rating, w.ok)));
    println!(
        "Ranking silnika na skali zadań Lichessa: {} (przy {})",
        ranking_tekst(r),
        cfg.limit_ruchu
    );

    println!();
    println!(
        "{:>11} {:>7} {:>8} {:>6} {:>8}",
        "ranking", "zadań", "dobrze", "źle", "dobrze%"
    );
    let przedzialy: Vec<(u32, u32, usize, usize)> = BANDS
        .iter()
        .map(|&(lo, hi)| {
            let (k, d) = zadania
                .iter()
                .zip(&wyniki)
                .filter(|(z, _)| (lo..hi).contains(&z.rating))
                .fold((0, 0), |(k, d), (_, w)| (k + 1, d + w.ok as usize));
            (lo, hi.min(3500), k, d)
        })
        .collect();
    for &(lo, hi, k, d) in &przedzialy {
        if k > 0 {
            println!(
                "{:>11} {k:>7} {d:>8} {:>6} {:>7.1}%",
                format!("{lo}-{hi}"),
                k - d,
                proc(d, k)
            );
        }
    }

    if let Some(path) = &cfg.json {
        let pasma: Vec<String> = przedzialy
            .iter()
            .filter(|p| p.2 > 0)
            .map(|&(lo, hi, k, d)| {
                format!("{{\"od\": {lo}, \"do\": {hi}, \"zadan\": {k}, \"rozwiazane\": {d}}}")
            })
            .collect();
        let json = format!(
            "{{\"zadan\": {}, \"rozwiazane\": {ok}, \"procent\": {:.3}, \"ranking\": {:.1}, \
             \"ranking_ograniczony\": {}, \"limit\": \"{}\", \"przedzialy\": [{}]}}\n",
            zadania.len(),
            proc(ok, n),
            r.0,
            r.1,
            cfg.limit_ruchu,
            pasma.join(", ")
        );
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, json)?;
    }

    // Gdzie silnik się myli: na którym swoim ruchu i w zadaniach jakiej długości.
    if zle > 0 {
        println!();
        println!("Błędy wg ruchu silnika, na którym zagrał inaczej:");
        let mut wg_ruchu: std::collections::BTreeMap<usize, usize> = Default::default();
        for w in wyniki.iter().filter(|w| !w.ok) {
            *wg_ruchu.entry(w.ruch_silnika().min(4)).or_default() += 1;
        }
        for (r, k) in wg_ruchu {
            let opis = if r >= 4 {
                "4. i dalszy".to_string()
            } else {
                format!("{r}.")
            };
            println!("  {opis:>12} ruch: {k:>6} ({:.1}% błędów)", proc(k, zle));
        }
        let brak = wyniki
            .iter()
            .filter(|w| !w.ok && (w.ruch.is_empty() || w.ruch == "0000"))
            .count();
        if brak > 0 {
            println!("  bez ruchu (0000 / brak odpowiedzi): {brak}");
        }

        // Przykłady: najłatwiejsze nierozwiązane zadania (najbardziej podejrzane).
        let mut zle_list: Vec<(&Zadanie, &Wynik)> =
            zadania.iter().zip(&wyniki).filter(|(_, w)| !w.ok).collect();
        zle_list.sort_by_key(|(z, _)| z.rating);
        let ile = cfg.pokaz.min(zle_list.len());
        if ile > 0 {
            println!();
            println!("Najłatwiejsze nierozwiązane ({ile} z {}):", zle_list.len());
            for (z, w) in &zle_list[..ile] {
                println!(
                    "  {:<6} {:>4}  ruch {}: zagrał {:<6} powinien {:<6} https://lichess.org/training/{}",
                    z.id,
                    z.rating,
                    w.ruch_silnika(),
                    w.ruch,
                    w.oczekiwany,
                    z.id
                );
            }
        }
    }

    if let Some(path) = &cfg.wynik {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(f, "id,ranking,ok,polruch,ruch,oczekiwany,inny_mat")?;
        for (z, w) in zadania.iter().zip(&wyniki) {
            writeln!(
                f,
                "{},{},{},{},{},{},{}",
                z.id, z.rating, w.ok as u8, w.polruch, w.ruch, w.oczekiwany, w.inny_mat as u8
            )?;
        }
        f.flush()?;
        println!();
        println!("Wynik każdego zadania: {}", path.display());
    }

    if let Some(path) = &cfg.porownaj {
        let stary: HashMap<String, bool> = std::fs::read_to_string(path)?
            .lines()
            .skip(1)
            .filter_map(|l| {
                let f: Vec<&str> = l.split(',').collect();
                (f.len() >= 3).then(|| (f[0].to_string(), f[2] == "1"))
            })
            .collect();
        let (mut zysk, mut strata, mut wspolne) = (0, 0, 0);
        for (z, w) in zadania.iter().zip(&wyniki) {
            if let Some(&s) = stary.get(&z.id) {
                wspolne += 1;
                match (s, w.ok) {
                    (false, true) => zysk += 1,
                    (true, false) => strata += 1,
                    _ => {}
                }
            }
        }
        println!(
            "Względem {}: {wspolne} wspólnych zadań, +{zysk} nowo rozwiązanych, -{strata} \
             utraconych (bilans {:+})",
            path.display(),
            zysk as i64 - strata as i64
        );
    }

    Ok(Podsumowanie {
        zadan: zadania.len(),
        rozwiazanych: ok,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mate_in_one_puzzle_is_solved_and_wrong_move_is_reported() {
        // Przeciwnik gra a7a6, potem mat Wd1-d8.
        let z = Zadanie {
            id: "t1".into(),
            fen: "6k1/p4ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1".into(),
            moves: vec!["a7a6".into(), "d1d8".into()],
            rating: 1000,
        };
        let mut g = Wewnetrzny(searcher_with_hash(1));
        let w = rozwiaz(&mut g, &z, Limit::Wezly(2000)).unwrap();
        assert!(w.ok && !w.inny_mat, "{w:?}");
        // Rozwiązanie z innym (złym) ruchem: silnik matuje, więc też zaliczone.
        let z2 = Zadanie {
            moves: vec!["a7a6".into(), "d1d2".into()],
            ..z
        };
        let w = rozwiaz(&mut g, &z2, Limit::Wezly(2000)).unwrap();
        assert!(w.ok && w.inny_mat, "{w:?}");
        assert_eq!((w.ruch_silnika(), w.oczekiwany.as_str()), (1, "d1d2"));
        assert!(daje_mata(
            &Position::from_fen("6k1/5ppp/p7/8/8/8/5PPP/3R2K1 w - - 0 2").unwrap(),
            "d1d8"
        ));
    }

    #[test]
    fn engine_rating_matches_expected_score() {
        // Połowa zadań 1500 rozwiązana: ranking 1500.
        let w = [(1500, true), (1500, false), (1500, true), (1500, false)];
        let (r, ok) = ranking_silnika(w.iter().copied());
        assert!(ok && (r - 1500.0).abs() < 1.0, "{r}");
        // Wszystko rozwiązane: ranking nieograniczony.
        let (r, ok) = ranking_silnika([(1500, true)].iter().copied());
        assert!(!ok && r >= 5000.0);
        assert_eq!(ranking_tekst((5000.0, false)), ">5000");
    }

    #[test]
    fn config_parses_options() {
        let args: Vec<String> = "--nodes 5000 --limit 100 --threads 3 --silnik /x/y"
            .split_whitespace()
            .map(String::from)
            .collect();
        let c = Config::parse(&args).unwrap();
        assert_eq!(
            (c.limit_ruchu, c.limit, c.threads),
            (Limit::Wezly(5000), Some(100), 3)
        );
        assert_eq!(Config::default().limit_ruchu, Limit::Czas(300));
        assert_eq!(c.silnik, Some(PathBuf::from("/x/y")));
        assert!(Config::parse(&["--xyz".to_string()]).is_err());
    }
}
