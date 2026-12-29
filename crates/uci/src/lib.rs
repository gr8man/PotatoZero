//! Protokół UCI.
//!
//! `go` uruchamia przeszukiwanie w osobnym wątku; w tym czasie wątek główny dalej czyta
//! komendy (`isready` odpowiada od razu, `stop`/`quit` przerywają i czekają na `bestmove`).
//! Komendy zmieniające stan silnika (`ucinewgame`, kolejne `go`, `perft`, `bench`)
//! najpierw zatrzymują bieżące wyszukiwanie, a `setoption` jest odrzucane, dopóki trwa.

pub mod options;

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use chess::{Move, Position, perft_divide};
use engine::score::uci_score;
use engine::search::{Info, Searcher};
use engine::time::Limits;
use engine::tt::Tt;

pub const ENGINE_NAME: &str = "PotatoZero";
pub const ENGINE_AUTHOR: &str = "gr8man";

/// Wynik obsługi jednej linii.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Quit,
}

/// Wyodrębnia nazwę i wartość z `setoption name <nazwa ze spacjami> [value <wartość>]`.
pub fn parse_setoption(args: &str) -> Option<(&str, Option<&str>)> {
    let rest = args.trim_start().strip_prefix("name")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim();
    let (name, value) = match find_word(rest, "value") {
        Some(at) => (rest[..at].trim(), Some(rest[at + "value".len()..].trim())),
        None => (rest, None),
    };
    (!name.is_empty()).then_some((name, value))
}

/// Pozycja słowa `word` jako osobnego tokenu w `s`.
fn find_word(s: &str, word: &str) -> Option<usize> {
    let mut start = 0;
    while let Some(off) = s[start..].find(word) {
        let at = start + off;
        let before = at == 0 || s[..at].ends_with(char::is_whitespace);
        let after_idx = at + word.len();
        let after = after_idx == s.len() || s[after_idx..].starts_with(char::is_whitespace);
        if before && after {
            return Some(at);
        }
        start = at + word.len();
    }
    None
}

/// Wczytuje argumenty komendy `position`: `startpos|fen <FEN> [moves <ruchy>...]`.
/// Przy błędzie zwraca opis, a pozycja sesji pozostaje bez zmian.
pub fn parse_position(args: &str, chess960: bool) -> Result<Position, String> {
    let args = args.trim();
    let (setup, moves) = match find_word(args, "moves") {
        Some(at) => (args[..at].trim(), Some(&args[at + "moves".len()..])),
        None => (args, None),
    };
    let mut pos = if setup == "startpos" {
        Position::startpos()
    } else if let Some(fen) = setup
        .strip_prefix("fen")
        .filter(|r| r.starts_with(char::is_whitespace))
    {
        Position::from_fen(fen.trim()).map_err(|e| format!("FEN: {e}"))?
    } else {
        return Err("oczekiwano `startpos` albo `fen <FEN>`".into());
    };
    pos.chess960 |= chess960;
    for token in moves.unwrap_or("").split_whitespace() {
        let m = pos
            .parse_uci_move(token)
            .ok_or_else(|| format!("nielegalny ruch `{token}` w {}", pos.to_fen()))?;
        pos.do_move(m);
    }
    Ok(pos)
}

/// Wspólne wyjście (stdout albo bufor w testach), używane przez oba wątki.
pub type Output = Arc<Mutex<dyn Write + Send>>;

/// Wypisuje linię i opróżnia bufor. Błąd zapisu (zamknięty potok) jest ignorowany:
/// GUI, które zniknęło, nie powinno wywracać silnika.
fn emit(out: &Output, line: std::fmt::Arguments<'_>) {
    let mut w = out.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(w, "{line}");
    let _ = w.flush();
}

/// Linia `info` po ukończonej iteracji.
pub fn info_line(info: &Info, pos: &Position) -> String {
    let ms = info.elapsed.as_millis();
    let nps = (u128::from(info.nodes) * 1000).checked_div(ms).unwrap_or(0);
    let mut s = format!(
        "info depth {} seldepth {} multipv 1 score {} nodes {} nps {} hashfull {} tbhits 0 time {}",
        info.depth,
        info.seldepth,
        uci_score(info.score),
        info.nodes,
        nps,
        info.hashfull,
        ms
    );
    if !info.pv.is_empty() {
        let mut p = pos.clone();
        p.ensure_check_info();
        let mut pv = String::new();
        for &m in &info.pv {
            if !(chess::is_pseudo_legal(&p, m) && p.is_legal(m)) {
                break;
            }
            pv.push(' ');
            pv.push_str(&p.move_to_uci(m));
            p.do_move(m);
        }
        if !pv.is_empty() {
            s.push_str(" pv");
            s.push_str(&pv);
        }
    }
    s
}

/// Zadanie wyszukiwania wykonywane przez stały wątek.
struct SearchJob {
    searcher: Searcher,
    pos: Position,
    limits: Limits,
    out: Output,
    stop: Arc<AtomicBool>,
    stop_signal: Arc<(Mutex<()>, Condvar)>,
    busy: Arc<AtomicBool>,
    done: Sender<Result<Searcher, ()>>,
}

enum Job {
    Search(Box<SearchJob>),
    Quit,
}

struct Worker {
    tx: Sender<Job>,
    handle: JoinHandle<()>,
}

/// Stały wątek wyszukiwania (stos 64 MB), tworzony przy pierwszym `go`.
fn spawn_worker() -> std::io::Result<Worker> {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::Builder::new()
        .name("search".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || worker_loop(rx))?;
    Ok(Worker { tx, handle })
}

fn worker_loop(rx: Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        match job {
            Job::Search(job) => run_search(*job),
            Job::Quit => break,
        }
    }
}

fn run_search(job: SearchJob) {
    let SearchJob {
        mut searcher,
        mut pos,
        limits,
        out,
        stop,
        stop_signal,
        busy,
        done,
    } = job;
    // Panika w wyszukiwaniu nie może zabić stałego wątku: sesja dostaje `Err(())`
    // i odtwarza `Searcher` jak przy dotychczasowym niepowodzeniu `join`.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let root = pos.clone();
        let r = searcher.search(&mut pos, &limits, &mut |info| {
            emit(&out, format_args!("{}", info_line(info, &root)));
        });
        // `go infinite` / `go ponder`: bestmove dopiero po stop (wymóg UCI).
        if limits.infinite || limits.ponder {
            let (lock, cv) = &*stop_signal;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let _guard = cv
                .wait_while(guard, |_| !stop.load(Ordering::Relaxed))
                .unwrap_or_else(|e| e.into_inner());
        }
        let best = root.move_to_uci(r.best);
        let mut ponder = None;
        if r.ponder != Move::NONE {
            let mut p = root.clone();
            p.ensure_check_info();
            if chess::is_pseudo_legal(&p, r.best) && p.is_legal(r.best) {
                p.do_move(r.best);
                if chess::is_pseudo_legal(&p, r.ponder) && p.is_legal(r.ponder) {
                    ponder = Some(p.move_to_uci(r.ponder));
                }
            }
        }
        match ponder {
            Some(pv) => emit(&out, format_args!("bestmove {best} ponder {pv}")),
            None => emit(&out, format_args!("bestmove {best}")),
        }
        searcher
    }));
    // `busy` gaśnie przed wysłaniem wyniku, żeby `wait()` widział już spokój wątku.
    busy.store(false, Ordering::Release);
    match result {
        Ok(searcher) => {
            let _ = done.send(Ok(searcher));
        }
        Err(_) => {
            let _ = done.send(Err(()));
        }
    }
}

/// Stan sesji UCI.
pub struct Session {
    pub options: options::Options,
    pub pos: Position,
    out: Output,
    tt: Arc<Tt>,
    stop: Arc<AtomicBool>,
    stop_signal: Arc<(Mutex<()>, Condvar)>,
    searcher: Option<Searcher>,
    worker: Option<Worker>,
    pending: Option<Receiver<Result<Searcher, ()>>>,
    busy: Arc<AtomicBool>,
    /// Tunable search constants (`T_*` options, SPSA).
    tune: engine::tune::Tune,
    /// Search parameters stored with the current net (`nnue::params`).
    net_params: Vec<(String, i32)>,
    /// Options set with `setoption` (lowercase): net parameters do not override them.
    explicit: std::collections::HashSet<String>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("searching", &self.pending.is_some())
            .finish()
    }
}

impl Session {
    pub fn new(out: Output) -> Session {
        let options = options::Options::default();
        let tt = Arc::new(Tt::new(options.spin("Hash") as usize));
        let stop = Arc::new(AtomicBool::new(false));
        let searcher = Searcher::new(Arc::clone(&tt), Arc::clone(&stop));
        Session {
            options,
            pos: Position::startpos(),
            out,
            tt,
            stop,
            stop_signal: Arc::new((Mutex::new(()), Condvar::new())),
            searcher: Some(searcher),
            worker: None,
            pending: None,
            busy: Arc::new(AtomicBool::new(false)),
            tune: engine::tune::Tune::default(),
            net_params: nnue::params::embedded(),
            explicit: std::collections::HashSet::new(),
        }
    }

    fn say(&self, line: std::fmt::Arguments<'_>) {
        emit(&self.out, line);
    }

    /// Czeka na koniec wyszukiwania (bez przerywania go).
    pub fn wait(&mut self) {
        if let Some(rx) = self.pending.take() {
            match rx.recv() {
                Ok(Ok(s)) => self.searcher = Some(s),
                Ok(Err(())) => {
                    // Panika w wątku wyszukiwania: nowy stan, żeby sesja działała dalej.
                    self.busy.store(false, Ordering::Release);
                    self.say(format_args!("info string błąd: wątek wyszukiwania upadł"));
                    self.searcher =
                        Some(Searcher::new(Arc::clone(&self.tt), Arc::clone(&self.stop)));
                }
                Err(_) => {
                    // Kanał wyniku zamknięty: stały wątek zginął, następne `go` go odtworzy.
                    if let Some(w) = self.worker.take() {
                        let _ = w.handle.join();
                    }
                    self.busy.store(false, Ordering::Release);
                    self.say(format_args!("info string błąd: wątek wyszukiwania upadł"));
                    self.searcher =
                        Some(Searcher::new(Arc::clone(&self.tt), Arc::clone(&self.stop)));
                }
            }
        }
    }

    /// Przerywa wyszukiwanie i czeka na `bestmove`.
    pub fn stop_and_wait(&mut self) {
        let (lock, cv) = &*self.stop_signal;
        {
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            self.stop.store(true, Ordering::Relaxed);
            cv.notify_all();
        }
        self.wait();
    }

    fn searcher(&mut self) -> &mut Searcher {
        self.wait();
        self.searcher.as_mut().expect("searcher obecny po wait()")
    }

    fn features(&self) -> engine::search::Features {
        let mut f = engine::search::Features {
            fix_pv_history_pruning: self.options.check("FixPvHistory"),
            fix_excluded_pruning: self.options.check("FixExcludedPruning"),
            fix_improving_after_check: self.options.check("FixImproving"),
            fix_singular_single_legal: self.options.check("FixSingular"),
            fix_corrhist_tb_guard: self.options.check("FixCorrHist"),
            fix_first_iteration_abort: self.options.check("FixFirstIteration"),
            margin_pct: self.options.spin("PruneScale") as i32,
            tune: self.tune,
            ..engine::search::Features::default()
        };
        for name in self.options.string("Ablate").split(',').map(str::trim) {
            match name.to_ascii_lowercase().as_str() {
                "nmp" => f.nmp = false,
                "rfp" => f.rfp = false,
                "futility" => f.futility = false,
                "razoring" => f.razoring = false,
                "probcut" => f.probcut = false,
                "singular" => f.singular = false,
                "lmp" => f.lmp = false,
                "lmr" => f.lmr = false,
                "histprune" => f.history_pruning = false,
                "see" => f.see_pruning = false,
                "qsee" => f.qsearch_see = false,
                "iir" => f.iir = false,
                "corrhist" => f.corrhist = false,
                _ => {}
            }
        }
        engine::tune::apply_net_params(&mut f, &self.net_params, |n| {
            self.explicit.contains(&n.to_ascii_lowercase())
        });
        f
    }

    /// Obsługuje jedną linię wejścia. Błędy wejścia są zgłaszane jako `info string`,
    /// nigdy przez panikę.
    pub fn handle(&mut self, line: &str) -> Flow {
        let line = line.trim();
        let (cmd, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        match cmd {
            "" => {}
            "uci" => {
                let mut text = format!(
                    "id name {ENGINE_NAME} {}\nid author {ENGINE_AUTHOR}\n",
                    env!("CARGO_PKG_VERSION")
                );
                for l in options::uci_lines() {
                    text.push_str(&l);
                    text.push('\n');
                }
                for p in engine::tune::PARAMS {
                    text.push_str(&format!(
                        "option name {} type spin default {} min {} max {}\n",
                        p.name, p.default, p.min, p.max
                    ));
                }
                text.push_str("uciok");
                self.say(format_args!("{text}"));
            }
            "isready" => self.say(format_args!("readyok")),
            "setoption" => self.setoption(args),
            "ucinewgame" => {
                self.stop_and_wait();
                self.searcher().new_game();
                self.pos = Position::startpos();
                self.pos.chess960 = self.options.check("UCI_Chess960");
            }
            "position" => match parse_position(args, self.options.check("UCI_Chess960")) {
                Ok(pos) => self.pos = pos,
                Err(e) => self.say(format_args!("info string błąd: {e}")),
            },
            "go" => {
                let mut it = args.split_whitespace();
                if it.next() == Some("perft") {
                    self.stop_and_wait();
                    self.perft(it.next());
                } else {
                    self.go(args);
                }
            }
            "perft" => {
                self.stop_and_wait();
                self.perft(args.split_whitespace().next());
            }
            "d" => self.say(format_args!("{}", self.pos.to_string().trim_end())),
            // Brak prawdziwego ponderowania: ponderhit kończy wyszukiwanie jak stop.
            "stop" | "ponderhit" => self.stop_and_wait(),
            "bench" => {
                self.stop_and_wait();
                let depth = args
                    .split_whitespace()
                    .next()
                    .and_then(|d| d.parse().ok())
                    .unwrap_or(engine::BENCH_DEPTH);
                let r = engine::bench(depth);
                self.say(format_args!("{} nodes {} nps", r.nodes, r.nps()));
            }
            "quit" => {
                self.stop_and_wait();
                return Flow::Quit;
            }
            other => self.say(format_args!("info string nieznana komenda: {other}")),
        }
        Flow::Continue
    }

    fn setoption(&mut self, args: &str) {
        if self.pending.is_some() && self.busy.load(Ordering::Relaxed) {
            return self.say(format_args!(
                "info string błąd: nie można zmieniać opcji podczas wyszukiwania"
            ));
        }
        self.wait();
        let Some((name, value)) = parse_setoption(args) else {
            return self.say(format_args!(
                "info string błąd: składnia setoption name <nazwa> [value <wartość>]"
            ));
        };
        if let Some(p) = engine::tune::PARAMS
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
        {
            return match value.and_then(|v| v.trim().parse::<i32>().ok()) {
                Some(v) if (p.min..=p.max).contains(&v) => {
                    self.tune.set(p.name, v);
                    self.explicit.insert(p.name.to_ascii_lowercase());
                }
                _ => self.say(format_args!(
                    "info string błąd: {} wymaga liczby z zakresu {}..={}",
                    p.name, p.min, p.max
                )),
            };
        }
        let prev_hash = if name.eq_ignore_ascii_case("Hash") {
            Some(self.options.spin("Hash"))
        } else {
            None
        };
        let prev_eval = if name.eq_ignore_ascii_case("EvalFile") {
            Some(self.options.string("EvalFile").to_string())
        } else {
            None
        };
        let applied = match self.options.set(name, value) {
            Ok(a) => a,
            Err(e) => return self.say(format_args!("info string błąd: {e}")),
        };
        self.explicit.insert(applied.name.to_ascii_lowercase());
        match applied.name {
            "UCI_Chess960" => self.pos.chess960 = self.options.check("UCI_Chess960"),
            "Hash" => {
                let mb = self.options.spin("Hash") as usize;
                match Tt::try_new(mb) {
                    Some(tt) => {
                        self.tt = Arc::new(tt);
                        let tt = Arc::clone(&self.tt);
                        self.searcher().tt = tt;
                    }
                    None => {
                        if let Some(prev) = prev_hash {
                            let _ = self.options.set("Hash", Some(&prev.to_string()));
                        }
                        self.say(format_args!(
                            "info string błąd: brak pamięci na Hash {mb} MB, zostaje poprzedni rozmiar"
                        ));
                    }
                }
            }
            "Clear Hash" => self.tt.clear(),
            "EvalFile" => {
                let path = self.options.string("EvalFile").to_string();
                let net = if path.is_empty() || path == "<embedded>" {
                    Ok((engine::search::default_network(), nnue::params::embedded()))
                } else {
                    let p = std::path::Path::new(&path);
                    nnue::Network::load(p)
                        .and_then(|n| Ok((Some(Arc::new(n)), nnue::params::load(p)?)))
                };
                match net {
                    Ok((net, params)) => {
                        let mut msg = net
                            .as_ref()
                            .map_or("brak sieci, ocena zastępcza".to_string(), |n| {
                                format!("{n:?}")
                            });
                        if !params.is_empty() {
                            let mut probe = engine::search::Features::default();
                            let bad =
                                engine::tune::apply_net_params(&mut probe, &params, |_| false);
                            msg.push_str(&format!(", parametry z sieci: {}", params.len()));
                            if !bad.is_empty() {
                                msg.push_str(&format!(" (pominięte: {})", bad.join(" ")));
                            }
                        }
                        self.net_params = params;
                        self.searcher().set_network(net);
                        self.tt.clear();
                        self.say(format_args!("info string EvalFile: {msg}"));
                    }
                    Err(e) => {
                        if let Some(prev) = prev_eval {
                            let _ = self.options.set("EvalFile", Some(&prev));
                        }
                        self.say(format_args!(
                            "info string błąd: {e}; zostaje poprzednia sieć"
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    /// Wysyła zadanie do stałego wątku, w razie potrzeby tworząc go (lub odtwarzając
    /// po śmierci kanału).
    fn send_job(&mut self, mut job: Box<SearchJob>) -> Result<(), std::io::Error> {
        for attempt in 0..2 {
            if self.worker.is_none() {
                self.worker = Some(spawn_worker()?);
            }
            let tx = &self.worker.as_ref().expect("worker obecny").tx;
            match tx.send(Job::Search(job)) {
                Ok(()) => return Ok(()),
                Err(mpsc::SendError(Job::Search(returned))) => {
                    job = returned;
                    self.worker = None;
                    if attempt == 1 {
                        return Err(std::io::Error::other("kanał wątku zamknięty"));
                    }
                }
                Err(_) => unreachable!("send_job wysyła zawsze Job::Search"),
            }
        }
        unreachable!()
    }

    fn go(&mut self, args: &str) {
        // Czas liczy się od odebrania `go` (także zatrzymanie poprzedniego wyszukiwania).
        let start = std::time::Instant::now();
        self.stop_and_wait();
        let limits = Limits {
            start: Some(start),
            ..Limits::parse(args)
        };
        let mut searcher = self
            .searcher
            .take()
            .expect("searcher obecny po stop_and_wait()");
        searcher.move_overhead = self.options.spin("Move Overhead").max(0) as u64;
        searcher.set_features(self.features());
        self.stop.store(false, Ordering::Relaxed);
        let (done_tx, done_rx) = mpsc::channel();
        let job = Box::new(SearchJob {
            searcher,
            pos: self.pos.clone(),
            limits,
            out: Arc::clone(&self.out),
            stop: Arc::clone(&self.stop),
            stop_signal: Arc::clone(&self.stop_signal),
            busy: Arc::clone(&self.busy),
            done: done_tx,
        });
        self.busy.store(true, Ordering::Release);
        match self.send_job(job) {
            Ok(()) => self.pending = Some(done_rx),
            Err(e) => {
                // Wątek się nie uruchomił; searcher przepadł razem z zadaniem.
                self.busy.store(false, Ordering::Release);
                self.say(format_args!(
                    "info string błąd: nie można uruchomić wątku: {e}"
                ));
                self.searcher = Some(Searcher::new(Arc::clone(&self.tt), Arc::clone(&self.stop)));
                let best = chess::generate_legal(&self.pos)
                    .as_slice()
                    .first()
                    .copied()
                    .unwrap_or(Move::NONE);
                self.say(format_args!("bestmove {}", self.pos.move_to_uci(best)));
            }
        }
    }

    /// `perft N`: liczba węzłów z rozbiciem na ruchy korzenia (format jak w Stockfishu).
    fn perft(&mut self, depth: Option<&str>) {
        let Some(depth) = depth
            .and_then(|d| d.parse::<u32>().ok())
            .filter(|&d| d >= 1)
        else {
            return self.say(format_args!(
                "info string błąd: perft wymaga głębokości >= 1"
            ));
        };
        let start = std::time::Instant::now();
        let mut total = 0;
        let mut text = String::new();
        for (m, n) in perft_divide(&mut self.pos, depth) {
            text.push_str(&format!("{}: {n}\n", self.pos.move_to_uci(m)));
            total += n;
        }
        let ms = start.elapsed().as_millis().max(1);
        text.push_str(&format!("\nNodes searched: {total}\n"));
        text.push_str(&format!(
            "info string {} ms, {} nps",
            ms,
            total as u128 * 1000 / ms
        ));
        self.say(format_args!("{text}"));
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop_and_wait();
        if let Some(worker) = self.worker.take() {
            let _ = worker.tx.send(Job::Quit);
            let _ = worker.handle.join();
        }
    }
}

/// Wypisuje wynik `bench` w formacie czytanym przez OpenBench (`<N> nodes <M> nps`).
pub fn write_bench(depth: u32, out: &mut impl Write) -> std::io::Result<()> {
    let r = engine::bench(depth);
    writeln!(out, "{} nodes {} nps", r.nodes, r.nps())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(lines: &[&str]) -> (String, Flow) {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        let mut flow = Flow::Continue;
        for l in lines {
            flow = s.handle(l);
        }
        s.wait();
        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        (out, flow)
    }

    #[test]
    fn setoption_parsing() {
        assert_eq!(
            parse_setoption("name Hash value 64"),
            Some(("Hash", Some("64")))
        );
        assert_eq!(
            parse_setoption("name Clear Hash"),
            Some(("Clear Hash", None))
        );
        assert_eq!(
            parse_setoption("name Move Overhead value 30"),
            Some(("Move Overhead", Some("30")))
        );
        assert_eq!(
            parse_setoption("name EvalFile value /a b/valueX:/c"),
            Some(("EvalFile", Some("/a b/valueX:/c")))
        );
        assert_eq!(parse_setoption("name"), None);
        assert_eq!(parse_setoption("nameHash value 1"), None);
        assert_eq!(parse_setoption("Hash value 1"), None);
    }

    #[test]
    fn uci_handshake_lists_options() {
        let (out, _) = run(&["uci"]);
        assert!(out.starts_with("id name PotatoZero"));
        assert!(out.contains("option name Hash type spin default 16 min 1 max 33554432"));
        assert!(out.contains("option name Threads type spin default 1 min 1 max 1"));
        for removed in [
            "MultiPV",
            "Ponder",
            "UCI_ShowWDL",
            "SyzygyPath",
            "SyzygyProbeDepth",
            "SyzygyProbeLimit",
            "Syzygy50MoveRule",
            "FixEvalCache",
        ] {
            assert!(!out.contains(removed), "usunięta opcja {removed} w uci");
        }
        for name in [
            "FixPvHistory",
            "FixExcludedPruning",
            "FixImproving",
            "FixSingular",
            "FixCorrHist",
        ] {
            assert!(
                out.contains(&format!("option name {name} type check default false")),
                "brak opcji {name} w uci: {out}"
            );
        }
        assert!(
            out.contains("option name FixFirstIteration type check default true"),
            "brak opcji FixFirstIteration w uci: {out}"
        );
        assert!(out.trim_end().ends_with("uciok"));
    }

    #[test]
    fn fix_feature_options_map_to_session_features() {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        let f = s.features();
        assert!(!f.fix_pv_history_pruning);
        assert!(!f.fix_excluded_pruning);
        assert!(!f.fix_improving_after_check);
        assert!(!f.fix_singular_single_legal);
        assert!(!f.fix_corrhist_tb_guard);
        assert!(f.fix_first_iteration_abort);

        assert_eq!(
            s.handle("setoption name FixPvHistory value true"),
            Flow::Continue
        );
        assert!(s.features().fix_pv_history_pruning);
        assert_eq!(
            s.handle("setoption name FixExcludedPruning value true"),
            Flow::Continue
        );
        assert!(s.features().fix_excluded_pruning);
        assert_eq!(
            s.handle("setoption name FixImproving value true"),
            Flow::Continue
        );
        assert!(s.features().fix_improving_after_check);
        assert_eq!(
            s.handle("setoption name FixSingular value true"),
            Flow::Continue
        );
        assert!(s.features().fix_singular_single_legal);
        assert_eq!(
            s.handle("setoption name FixCorrHist value true"),
            Flow::Continue
        );
        assert!(s.features().fix_corrhist_tb_guard);
        assert_eq!(
            s.handle("setoption name FixFirstIteration value true"),
            Flow::Continue
        );
        assert!(s.features().fix_first_iteration_abort);
        assert!(s.features().nmp && s.features().corrhist);
        assert_eq!(
            s.handle("setoption name Ablate value nmp, CorrHist"),
            Flow::Continue
        );
        assert!(!s.features().nmp && !s.features().corrhist && s.features().rfp);
        assert_eq!(s.handle("setoption name Ablate value"), Flow::Continue);
        assert!(s.features().nmp && s.features().corrhist);
        assert_eq!(s.features().margin_pct, 100);
        assert_eq!(
            s.handle("setoption name PruneScale value 116"),
            Flow::Continue
        );
        assert_eq!(s.features().margin_pct, 116);
        assert_eq!(
            s.handle("setoption name T_RazorMul value 300"),
            Flow::Continue
        );
        assert_eq!(s.features().tune.razor_mul, 300);

        // `go` przenosi mapowanie opcji do Searchera.
        assert_eq!(s.handle("position startpos"), Flow::Continue);
        assert_eq!(s.handle("go depth 1"), Flow::Continue);
        s.wait();
        let searcher = s.searcher.as_ref().expect("searcher po wait()");
        assert_eq!(searcher.features(), s.features());
        assert!(searcher.features().fix_first_iteration_abort);

        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(!out.contains("nieznana opcja"), "{out}");
        assert!(!out.contains("błąd"), "{out}");
        assert!(out.lines().last().unwrap_or("").starts_with("bestmove "));
    }

    #[test]
    fn tune_option_out_of_range_is_rejected() {
        let (out, _) = run(&["setoption name T_RazorMul value 99999"]);
        assert!(out.contains("T_RazorMul wymaga liczby"), "{out}");
        let (out, _) = run(&["uci"]);
        assert!(out.contains("option name T_RazorMul type spin default 250 min 100 max 500"));
    }

    #[test]
    fn bad_input_is_reported_not_panicking() {
        let (out, flow) = run(&[
            "setoption name Threads value 0",
            "setoption",
            "xyz",
            "isready",
        ]);
        assert!(out.contains("poza zakresem"));
        assert!(out.contains("składnia setoption"));
        assert!(out.contains("nieznana komenda: xyz"));
        assert!(out.trim_end().ends_with("readyok"));
        assert_eq!(flow, Flow::Continue);
    }

    #[test]
    fn removed_options_are_rejected_with_info_string() {
        for removed in [
            "MultiPV",
            "Ponder",
            "UCI_ShowWDL",
            "SyzygyPath",
            "SyzygyProbeDepth",
            "SyzygyProbeLimit",
            "Syzygy50MoveRule",
            "FixEvalCache",
        ] {
            let line = format!("setoption name {removed} value 2");
            let (out, flow) = run(&[line.as_str()]);
            assert_eq!(flow, Flow::Continue, "{removed}");
            assert!(out.contains("nieznana opcja"), "{removed}: {out}");
            assert!(out.contains(removed), "{removed}: {out}");
        }
    }

    #[test]
    fn setoption_during_search_does_not_block() {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        assert_eq!(s.handle("position startpos"), Flow::Continue);
        assert_eq!(s.handle("go infinite"), Flow::Continue);
        let start = std::time::Instant::now();
        let flow = s.handle("setoption name Move Overhead value 50");
        let elapsed = start.elapsed();
        assert_eq!(flow, Flow::Continue);
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "setoption zablokowało się na {elapsed:?}"
        );
        let mid = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(mid.contains("podczas wyszukiwania"), "{mid}");
        assert_eq!(s.handle("stop"), Flow::Continue);
        s.wait();
        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(
            out.lines().last().unwrap_or("").starts_with("bestmove "),
            "{out}"
        );
    }

    #[test]
    fn setoption_after_finished_search_is_accepted() {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        assert_eq!(s.handle("position startpos"), Flow::Continue);
        assert_eq!(s.handle("go depth 1"), Flow::Continue);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while s.busy.load(Ordering::Relaxed) {
            assert!(
                std::time::Instant::now() < deadline,
                "wyszukiwanie nie zakończyło się w czasie"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            s.handle("setoption name Move Overhead value 50"),
            Flow::Continue
        );
        assert_eq!(s.options.spin("Move Overhead"), 50);
        assert_eq!(s.handle("isready"), Flow::Continue);
        s.wait();
        assert!(s.pending.is_none(), "wait musi dołączyć wątek wyszukiwania");
        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(!out.contains("podczas wyszukiwania"), "{out}");
        assert!(out.contains("bestmove "), "{out}");
        assert!(out.contains("readyok"), "{out}");
    }

    #[test]
    fn info_line_with_only_illegal_pv_move_has_no_pv_tag() {
        let pos = Position::startpos();
        let info = Info {
            depth: 1,
            seldepth: 1,
            score: 0,
            nodes: 1,
            elapsed: std::time::Duration::from_millis(1),
            hashfull: 0,
            pv: vec![Move(0x0FFF)],
        };
        let line = info_line(&info, &pos);
        assert!(line.contains("multipv 1"), "{line}");
        assert!(!line.contains(" pv"), "{line}");
        assert!(!line.trim_end().ends_with("pv"), "{line}");
    }

    #[test]
    fn position_and_perft() {
        let (out, _) = run(&["position startpos", "go perft 3"]);
        assert!(out.contains("Nodes searched: 8902"), "{out}");
        let (out, _) = run(&["position startpos moves e2e4", "perft 1"]);
        assert!(out.contains("Nodes searched: 20"), "{out}");
        let (out, _) = run(&["position fen 4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", "perft 1"]);
        assert!(out.contains("Nodes searched: 26"), "{out}");
        assert!(out.contains("e1g1: 1"), "notacja standardowa roszady");
    }

    #[test]
    fn chess960_option_switches_castling_notation() {
        let (out, _) = run(&[
            "setoption name UCI_Chess960 value true",
            "position fen 4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
            "perft 1",
        ]);
        assert!(out.contains("e1h1: 1") && out.contains("e1a1: 1"), "{out}");
    }

    #[test]
    fn bad_position_keeps_previous_one() {
        let (out, _) = run(&[
            "position startpos moves e2e4",
            "position startpos moves e2e5",
            "position fen 8/8/8 w - - 0 1",
            "position xyz",
            "d",
        ]);
        assert!(out.contains("nielegalny ruch `e2e5`"));
        assert!(out.contains("FEN:"));
        assert!(out.contains("oczekiwano"));
        assert!(out.contains("Fen: rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"));
        assert!(parse_position("fen8/8/8/8/8/8/8/4K2k w - - 0 1", false).is_err());
    }

    #[test]
    fn go_returns_a_legal_move_or_none() {
        let (out, _) = run(&["position startpos", "go depth 1"]);
        assert!(out.contains("multipv 1"), "{out}");
        assert!(out.contains("tbhits 0"), "{out}");
        let mv = out
            .lines()
            .last()
            .unwrap()
            .strip_prefix("bestmove ")
            .unwrap();
        assert!(Position::startpos().parse_uci_move(mv).is_some());
        let (out, _) = run(&["position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "go"]);
        assert_eq!(out.lines().last(), Some("bestmove 0000"), "{out}");
        assert!(out.contains("score mate 0"), "{out}");
    }

    #[test]
    fn info_line_stops_pv_at_stale_move() {
        let pos = Position::startpos();
        let first = pos.parse_uci_move("a2a4").unwrap();
        let stale = pos.parse_uci_move("a2a3").unwrap();
        let info = Info {
            depth: 1,
            seldepth: 1,
            score: 0,
            nodes: 1,
            elapsed: std::time::Duration::from_millis(1),
            hashfull: 0,
            pv: vec![first, stale],
        };
        let line = info_line(&info, &pos);
        assert!(line.contains("multipv 1"), "{line}");
        assert!(line.contains("tbhits 0"), "{line}");
        assert!(line.contains("pv a2a4"), "{line}");
        assert!(!line.contains("a2a3"), "{line}");
    }

    #[test]
    fn evalfile_loads_network_and_rejects_bad_file() {
        let dir = std::env::temp_dir().join(format!("potatozero_evalfile_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("losowa.nnue");
        std::fs::write(&good, nnue::random_network(16, 5).to_bytes()).unwrap();
        let bad = dir.join("zla.nnue");
        std::fs::write(&bad, b"PZNN-zle").unwrap();
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        s.handle(&format!("setoption name EvalFile value {}", good.display()));
        let loaded = s.options.string("EvalFile").to_string();
        let good_net = Arc::clone(
            s.searcher
                .as_ref()
                .unwrap()
                .network()
                .expect("sieć po załadowaniu dobrego pliku"),
        );
        assert_eq!(good_net.hidden, 16);
        s.handle(&format!("setoption name EvalFile value {}", bad.display()));
        assert_eq!(s.options.string("EvalFile"), loaded);
        let active = s
            .searcher
            .as_ref()
            .unwrap()
            .network()
            .expect("sieć po nieudanym EvalFile");
        assert!(
            Arc::ptr_eq(&good_net, active),
            "nieudany EvalFile nie może podmienić aktywnej sieci"
        );
        s.handle("position startpos");
        s.handle("go depth 4");
        s.wait();
        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(out.contains("Network(768→16x2→1"), "{out}");
        assert!(out.contains("zostaje poprzednia sieć"), "{out}");
        assert!(
            out.lines().last().unwrap().starts_with("bestmove "),
            "{out}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn evalfile_loads_v3_network_and_searches() {
        let dir =
            std::env::temp_dir().join(format!("potatozero_evalfile_v3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pznn_v3.nnue");
        let net = nnue::random_network_v3(16, 42);
        std::fs::write(&path, net.to_bytes()).unwrap();

        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        assert_eq!(
            s.handle(&format!("setoption name EvalFile value {}", path.display())),
            Flow::Continue
        );
        assert_eq!(s.options.string("EvalFile"), path.to_str().unwrap());
        let active = Arc::clone(
            s.searcher
                .as_ref()
                .unwrap()
                .network()
                .expect("sieć v3 po EvalFile"),
        );
        assert_eq!(active.hidden, 16);
        assert!(active.v3.is_some());
        assert!(format!("{active:?}").contains("v3"));

        assert_eq!(s.handle("isready"), Flow::Continue);
        assert_eq!(s.handle("position startpos"), Flow::Continue);
        assert_eq!(s.handle("go depth 1"), Flow::Continue);
        s.wait();
        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        assert!(out.contains("Network(v3 8x768"), "{out}");
        assert!(out.contains("readyok"), "{out}");
        assert!(!out.contains("błąd"), "{out}");
        let best = out
            .lines()
            .find_map(|l| l.strip_prefix("bestmove "))
            .expect("brak bestmove po go depth 1");
        assert!(
            Position::startpos().parse_uci_move(best).is_some(),
            "nielegalny bestmove {best}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn quit_stops_the_loop() {
        assert_eq!(run(&["quit"]).1, Flow::Quit);
    }

    #[test]
    fn bench_output_matches_openbench_format() {
        let (out, _) = run(&["bench 1"]);
        let line = out.lines().last().unwrap();
        let parts: Vec<_> = line.split_whitespace().collect();
        assert_eq!(parts.len(), 4, "{line}");
        assert!(parts[0].parse::<u64>().is_ok() && parts[2].parse::<u64>().is_ok());
        assert_eq!((parts[1], parts[3]), ("nodes", "nps"));
    }

    #[test]
    fn fix_first_iteration_can_be_disabled_and_tiny_go_returns_legal_move() {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut s = Session::new(buf.clone());
        assert!(s.features().fix_first_iteration_abort);
        assert_eq!(
            s.handle("setoption name FixFirstIteration value false"),
            Flow::Continue
        );
        assert!(!s.features().fix_first_iteration_abort);

        assert_eq!(s.handle("position startpos"), Flow::Continue);
        assert_eq!(s.handle("go nodes 1"), Flow::Continue);
        s.wait();
        let searcher = s.searcher.as_ref().expect("searcher po wait()");
        assert!(!searcher.features().fix_first_iteration_abort);

        assert_eq!(s.handle("go movetime 1"), Flow::Continue);
        s.wait();
        assert_eq!(s.handle("go wtime 1 btime 1 movestogo 1"), Flow::Continue);
        s.wait();

        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        let bestmoves: Vec<_> = out
            .lines()
            .filter_map(|l| l.strip_prefix("bestmove "))
            .collect();
        assert_eq!(bestmoves.len(), 3, "{out}");
        for mv in bestmoves {
            let tok = mv.split_whitespace().next().unwrap();
            assert!(
                Position::startpos().parse_uci_move(tok).is_some(),
                "nielegalny ruch {mv}"
            );
        }
    }
}
