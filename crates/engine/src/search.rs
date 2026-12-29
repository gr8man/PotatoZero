//! Przeszukiwanie: iteracyjne pogłębianie, PVS, quiescence, TT, remisy, przycinanie
//! odległości do mata, killery i historie (butterfly, continuation, bicia) do kolejności ruchów.
//!
//! Heurystyki obecne: okna aspiracyjne, NMP, RFP, LMR, LMP, futility, SEE pruning
//! oraz rozszerzenie przy szachu. Brak: IIR, korekcji oceny i innych rozszerzeń.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use chess::{Move, Position, generate_legal};

use crate::eval::evaluate;
use crate::movepick::{ContCtx, Histories, MAX_HISTORY, MoveBuf, MovePicker, cont_key, is_quiet};
use crate::score::{DRAW, INF, MAX_PLY, TB_WIN_IN_MAX_PLY, is_mate, mate_in, mated_in};
use crate::time::{Limits, TimeManager};
use crate::tt::{Bound, Tt, score_from_tt, score_to_tt};
use crate::tune::pct;
use nnue::{AccStack, Network};

const MAX_PLY_U: usize = MAX_PLY as usize;
/// Najwięcej podwójnych rozszerzeń singularnych na jednym wariancie.
const DOUBLE_EXT_MAX: u8 = 6;

/// Przełączniki heurystyk przeszukiwania. Domyślnie wszystkie heurystyki włączone
/// (zachowanie standardowego silnika), a eksperymentalne poprawki z audytu wyłączone;
/// służą do eksperymentów i testów A/B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Features {
    /// Okna aspiracyjne wokół wyniku poprzedniej iteracji.
    pub aspiration: bool,
    /// Null move pruning (ruch zerowy z weryfikacją).
    pub nmp: bool,
    /// Reverse futility pruning (odwrotne przycinanie futility).
    pub rfp: bool,
    /// Late move reductions (późne redukcje cichych ruchów).
    pub lmr: bool,
    /// Late move pruning (pomijanie późnych cichych ruchów).
    pub lmp: bool,
    /// Futility pruning (przycinanie cichych ruchów po ocenie statycznej).
    pub futility: bool,
    /// SEE pruning w negamax (pomijanie ruchów tracących materiał).
    pub see_pruning: bool,
    /// Rozszerzenie głębokości o półruch przy szachu.
    pub check_extension: bool,
    /// Rozszerzenia singularne (z multi-cut i ujemnym rozszerzeniem).
    pub singular: bool,
    /// IIR: płycej w węzłach bez ruchu z TT.
    pub iir: bool,
    /// Razoring na małej głębokości.
    pub razoring: bool,
    /// Probcut dobrymi biciami.
    pub probcut: bool,
    /// Przycinanie cichych ruchów o złej historii.
    pub history_pruning: bool,
    /// SEE pruning w quiescence (pomijanie bić tracących materiał).
    pub qsearch_see: bool,
    /// Correction history: static eval corrected by learned pawn-structure errors.
    pub corrhist: bool,
    /// Eksperymentalna poprawka z audytu: nie przycinaj po historii w węzłach PV.
    pub fix_pv_history_pruning: bool,
    /// Eksperymentalna poprawka z audytu: strażnik `excluded` w LMP/historii/futility/SEE.
    pub fix_excluded_pruning: bool,
    /// Eksperymentalna poprawka z audytu: `improving` po szachu nie używa `-INF`.
    pub fix_improving_after_check: bool,
    /// Eksperymentalna poprawka z audytu: singular nie rozszerza przy jedynym legalnym ruchu.
    pub fix_singular_single_legal: bool,
    /// Eksperymentalna poprawka z audytu: nie aktualizuj CorrHist przy wynikach TB.
    pub fix_corrhist_tb_guard: bool,
    /// Eksperymentalna poprawka z audytu: pozwól na przerwanie pierwszej iteracji.
    pub fix_first_iteration_abort: bool,
    /// Eval-based pruning margins (razoring, RFP, futility, probcut) in percent of the tuned values;
    /// 100 = as tuned. A net whose search drifts further from its static eval needs wider
    /// margins: `potatozero kalibruj` measures the factor (SEE thresholds are material, not
    /// eval, and stay as they are).
    pub margin_pct: i32,
    /// Tunable search constants (SPSA); defaults = the tuned values.
    pub tune: crate::tune::Tune,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            aspiration: true,
            nmp: true,
            rfp: true,
            lmr: true,
            lmp: true,
            futility: true,
            see_pruning: true,
            check_extension: true,
            singular: true,
            iir: true,
            razoring: true,
            probcut: true,
            history_pruning: true,
            qsearch_see: true,
            corrhist: true,
            fix_pv_history_pruning: false,
            fix_excluded_pruning: false,
            fix_improving_after_check: false,
            fix_singular_single_legal: false,
            fix_corrhist_tb_guard: false,
            fix_first_iteration_abort: true,
            margin_pct: 100,
            tune: crate::tune::Tune::default(),
        }
    }
}

impl Features {
    /// `x` scaled by [`Features::margin_pct`] (rounded toward zero).
    #[inline]
    fn margin(&self, x: i32) -> i32 {
        if self.margin_pct == 100 {
            x
        } else {
            x * self.margin_pct / 100
        }
    }
}

/// Informacja po ukończonej iteracji (do linii `info`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    pub depth: i32,
    pub seldepth: i32,
    pub score: i32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub hashfull: u32,
    pub pv: Vec<Move>,
}

/// Wynik wyszukiwania. `best == Move::NONE` tylko gdy w korzeniu nie ma legalnych ruchów.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub best: Move,
    pub ponder: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

struct PvTable {
    moves: Box<[[Move; MAX_PLY_U + 1]; MAX_PLY_U + 1]>,
    len: [usize; MAX_PLY_U + 1],
}

impl PvTable {
    fn new() -> PvTable {
        PvTable {
            moves: Box::new([[Move::NONE; MAX_PLY_U + 1]; MAX_PLY_U + 1]),
            len: [0; MAX_PLY_U + 1],
        }
    }

    #[inline]
    fn clear(&mut self, ply: usize) {
        self.len[ply] = 0;
    }

    fn clear_all(&mut self) {
        self.len.fill(0);
    }

    #[inline]
    fn update(&mut self, ply: usize, m: Move) {
        let child = (self.len[ply + 1]).min(MAX_PLY_U - ply - 1);
        self.moves[ply][0] = m;
        for i in 0..child {
            self.moves[ply][i + 1] = self.moves[ply + 1][i];
        }
        self.len[ply] = child + 1;
    }

    fn line(&self) -> Vec<Move> {
        self.moves[0][..self.len[0]].to_vec()
    }
}

/// Stan jednego wątku przeszukiwania. Historie przeżywają między wyszukiwaniami w partii
/// (czyszczone przez `ucinewgame`).
pub struct Searcher {
    pub tt: Arc<Tt>,
    pub hist: Histories,
    stop: Arc<AtomicBool>,
    pv: PvTable,
    nodes: u64,
    seldepth: i32,
    tm: Option<TimeManager>,
    node_limit: u64,
    /// Przerwanie dozwolone od początku (wynik ma już legalny ruch z korzenia).
    can_abort: bool,
    /// Maska sprawdzania flagi stopu/twardego limitu (`nodes & check_mask == 0`).
    check_mask: u64,
    /// Liczba zmian najlepszego ruchu w korzeniu w bieżącej iteracji.
    root_changes: u32,
    aborted: bool,
    pub move_overhead: u64,
    /// Ruch wykonany na danym ply (`Move::NULL` dla ruchu zerowego).
    moves: [Move; MAX_PLY_U + 4],
    /// Klucz continuation history ruchu wykonanego na danym ply (`figura·64 + na`).
    cont_keys: [u16; MAX_PLY_U + 4],
    /// Weryfikacja NMP: poniżej tego ply ruch zerowy jest wyłączony.
    nmp_min_ply: usize,
    /// Ruch wykluczony na danym ply (przeszukanie singularne), `Move::NONE` gdy brak.
    excluded: [Move; MAX_PLY_U + 4],
    /// Weryfikacja singularna: po wykluczeniu ruchu z TT nie został żaden inny legalny ruch.
    excluded_no_alt: [bool; MAX_PLY_U + 4],
    /// Liczba podwójnych rozszerzeń singularnych na wariancie prowadzącym do ply.
    dext: [u8; MAX_PLY_U + 4],
    /// Węzły zużyte na każdy ruch w korzeniu `[z][na]` (do zarządzania czasem).
    root_effort: Box<[[u64; 64]; 64]>,
    /// Ocena statyczna na danym ply (`-INF` przy szachu).
    evals: [i32; MAX_PLY_U + 4],
    /// Pamięć podręczna surowej oceny statycznej na danym ply `(klucz, ocena)`.
    eval_cache: [Option<(u64, i32)>; MAX_PLY_U + 4],
    /// Bazowe redukcje LMR `[głębokość][numer ruchu]`.
    lmr: Box<[[i32; 64]; 64]>,
    /// Sieć NNUE; bez niej ocena zastępcza z `eval.rs`.
    net: Option<Arc<Network>>,
    acc: AccStack,
    /// Bufory `MovePicker` po jednym na ply (bez zerowania w każdym węźle).
    move_bufs: Vec<MoveBuf>,
    /// Ruchy sprawdzone w węźle na danym ply (do kar historii po odcięciu; bez zerowania stosu).
    tried_quiets: Vec<[Move; 64]>,
    tried_captures: Vec<[Move; 32]>,
    /// Aktywne heurystyki przeszukiwania.
    features: Features,
}

impl std::fmt::Debug for Searcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Searcher")
            .field("nodes", &self.nodes)
            .finish()
    }
}

impl Searcher {
    pub fn new(tt: Arc<Tt>, stop: Arc<AtomicBool>) -> Searcher {
        let mut s = Searcher {
            tt,
            hist: Histories::default(),
            stop,
            pv: PvTable::new(),
            nodes: 0,
            seldepth: 0,
            tm: None,
            node_limit: u64::MAX,
            can_abort: false,
            check_mask: 1023,
            root_changes: 0,
            aborted: false,
            move_overhead: 10,
            moves: [Move::NONE; MAX_PLY_U + 4],
            cont_keys: [ContCtx::NONE_KEY; MAX_PLY_U + 4],
            nmp_min_ply: 0,
            excluded: [Move::NONE; MAX_PLY_U + 4],
            excluded_no_alt: [false; MAX_PLY_U + 4],
            dext: [0; MAX_PLY_U + 4],
            root_effort: Box::new([[0; 64]; 64]),
            evals: [-INF; MAX_PLY_U + 4],
            eval_cache: [None; MAX_PLY_U + 4],
            lmr: lmr_table(75, 225),
            acc: AccStack::new(1, MAX_PLY_U + 2),
            net: None,
            move_bufs: vec![MoveBuf::new(); MAX_PLY_U + 2],
            tried_quiets: vec![[Move::NONE; 64]; 2 * (MAX_PLY_U + 4)],
            tried_captures: vec![[Move::NONE; 32]; 2 * (MAX_PLY_U + 4)],
            features: Features::default(),
        };
        s.set_network(default_network());
        s
    }

    /// Bieżące przełączniki heurystyk.
    pub fn features(&self) -> Features {
        self.features
    }

    /// Ustawia przełączniki heurystyk.
    pub fn set_features(&mut self, features: Features) {
        let t = &features.tune;
        if (t.lmr_base, t.lmr_div) != (self.features.tune.lmr_base, self.features.tune.lmr_div) {
            self.lmr = lmr_table(t.lmr_base, t.lmr_div);
        }
        self.features = features;
    }

    /// Ustawia sieć (`None` = ocena zastępcza).
    pub fn set_network(&mut self, net: Option<Arc<Network>>) {
        let changed = match (&self.net, &net) {
            (Some(old), Some(new)) => !Arc::ptr_eq(old, new),
            (None, None) => false,
            _ => true,
        };
        let hidden = net.as_ref().map_or(1, |n| n.hidden);
        if self.acc.hidden() != hidden {
            self.acc = AccStack::new(hidden, MAX_PLY_U + 2);
        } else {
            self.acc.invalidate_cache();
        }
        if changed {
            self.hist.clear();
        }
        self.eval_cache.fill(None);
        self.net = net;
    }

    pub fn network(&self) -> Option<&Arc<Network>> {
        self.net.as_ref()
    }

    /// Ocena statyczna z perspektywy strony na ruchu (dolicza leniwy akumulator na `ply`).
    /// Dla pozycji z samotnym królem słabszej strony używamy oceny „mopup” (spychanie króla,
    /// zbliżanie własnego) zamiast sieci; w pozostałych pozycjach NNUE jest skalowane tylko
    /// łagodnym czynnikiem 50-ruchowym (czynnik materiałowy z `scale_eval` wyłączony —
    /// pz009-40 vs pz006, 2026-12-19).
    #[inline]
    fn eval(&mut self, pos: &Position, ply: usize) -> i32 {
        if let Some(score) = crate::eval::lone_king(pos) {
            return score;
        }
        let raw = match &self.net {
            Some(net) => self.acc.evaluate(ply, pos.side_to_move(), net),
            None => evaluate(pos),
        };
        crate::eval::scale_eval_50(pos, raw).clamp(-TB_WIN_IN_MAX_PLY + 1, TB_WIN_IN_MAX_PLY - 1)
    }

    #[inline]
    fn raw_eval_cached(&mut self, pos: &Position, ply: usize) -> i32 {
        if let Some((k, v)) = self.eval_cache[ply]
            && k == pos.key()
        {
            return v;
        }
        let v = self.eval(pos, ply);
        self.eval_cache[ply] = Some((pos.key(), v));
        v
    }

    /// Wykonuje ruch, zapamiętuje delta akumulatora i prefetchuje klaster TT dziecka.
    #[inline]
    fn make(&mut self, pos: &mut Position, m: Move, ply: usize, gives_check: Option<bool>) {
        if let Some(net) = &self.net {
            let d = nnue::move_delta(pos, m);
            self.acc.apply(ply, &d, net);
        }
        pos.do_move_lazy(m, gives_check);
        self.tt.prefetch(pos.key());
    }

    /// Kontekst continuation history dla węzła na `ply` (1, 2 i 4 ply wstecz).
    #[inline]
    fn cont_ctx(&self, ply: usize) -> ContCtx {
        let k = |d: usize| {
            if ply >= d {
                self.cont_keys[ply - d]
            } else {
                ContCtx::NONE_KEY
            }
        };
        ContCtx {
            keys: [k(1), k(2), k(4)],
        }
    }

    /// Ocena statyczna po korekcie z historii korekty (bez wyników matowych).
    #[inline]
    fn corrected(&self, pos: &Position, raw: i32) -> i32 {
        if !self.features.corrhist {
            return raw;
        }
        (raw + self.hist.corr.correction(pos)).clamp(-TB_WIN_IN_MAX_PLY + 1, TB_WIN_IN_MAX_PLY - 1)
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    pub fn new_game(&mut self) {
        self.hist.clear();
        self.tt.clear();
        self.pv.clear_all();
        self.eval_cache.fill(None);
    }

    /// Główna pętla iteracyjnego pogłębiania.
    pub fn search(
        &mut self,
        pos: &mut Position,
        limits: &Limits,
        report: &mut dyn FnMut(&Info),
    ) -> SearchResult {
        let tm = TimeManager::new(limits, pos.side_to_move(), self.move_overhead);
        let urgent = tm.urgent();
        self.check_mask = if urgent { 255 } else { 1023 };
        self.pv.clear_all();
        self.nodes = 0;
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        self.can_abort = self.features.fix_first_iteration_abort;
        self.aborted = false;
        self.nmp_min_ply = 0;
        self.eval_cache.fill(None);
        for row in self.root_effort.iter_mut() {
            row.fill(0);
        }
        self.tt.new_search();
        pos.reserve_plies(MAX_PLY_U + 4);
        if let Some(net) = &self.net {
            self.acc.refresh(0, pos, net);
        }
        for k in self.hist.killers.iter_mut() {
            *k = [Move::NONE; 2];
        }

        let legal = generate_legal(pos);
        let mut result = SearchResult {
            best: legal.as_slice().first().copied().unwrap_or(Move::NONE),
            ponder: Move::NONE,
            score: 0,
            depth: 0,
            nodes: 0,
        };
        if legal.is_empty() {
            result.score = if pos.in_check() { mated_in(0) } else { DRAW };
            self.tm = Some(tm);
            report(&Info {
                depth: 0,
                seldepth: 0,
                score: result.score,
                nodes: 0,
                elapsed: self.elapsed(),
                hashfull: self.tt.hashfull(),
                pv: Vec::new(),
            });
            return result;
        }
        self.tm = Some(tm);

        let max_depth = limits.depth.unwrap_or(MAX_PLY - 1).clamp(1, MAX_PLY - 1);
        // Zarządzanie czasem: ile iteracji z rzędu najlepszy ruch się nie zmienił.
        let mut stable = 0usize;
        let mut prev_best = Move::NONE;
        let mut bm_changes = 0.0f64;
        for depth in 1..=max_depth {
            self.seldepth = 0;
            self.root_changes = 0;
            let score = if self.features.aspiration {
                self.aspiration(pos, depth, result.score)
            } else {
                self.negamax(pos, depth, -INF, INF, 0, false)
            };
            if self.aborted {
                break;
            }
            self.can_abort = true;
            let pv = self.pv.line();
            if let Some(&m) = pv.first() {
                result.best = m;
                result.ponder = pv.get(1).copied().unwrap_or(Move::NONE);
            }
            let prev_score = result.score;
            result.score = score;
            result.depth = depth;
            report(&Info {
                depth,
                seldepth: self.seldepth,
                score,
                nodes: self.nodes,
                elapsed: self.elapsed(),
                hashfull: self.tt.hashfull(),
                pv,
            });

            if let Some(n) = limits.mate
                && is_mate(score)
                && score > 0
                && (crate::score::MATE - score + 1) / 2 <= n
            {
                break;
            }
            if result.best == prev_best {
                stable += 1;
            } else {
                stable = 0;
                prev_best = result.best;
            }
            if depth >= 4 {
                bm_changes = update_bm_changes(bm_changes, self.root_changes, stable);
            }
            let scale = if depth >= 4 {
                time_scale(
                    stable,
                    self.root_effort[result.best.from().idx()][result.best.to().idx()],
                    self.nodes,
                    prev_score,
                    score,
                    bm_changes,
                )
            } else {
                1.0
            };
            if self.stop.load(Ordering::Relaxed)
                || self.nodes >= self.node_limit
                || self
                    .tm
                    .as_ref()
                    .is_some_and(|tm| tm.soft_expired_scaled(scale))
            {
                break;
            }
        }
        result.nodes = self.nodes;
        result
    }

    /// Okno aspiracji wokół wyniku poprzedniej iteracji; poszerzane po wyjściu poza okno.
    fn aspiration(&mut self, pos: &mut Position, depth: i32, prev: i32) -> i32 {
        if depth < 4 || prev.abs() >= TB_WIN_IN_MAX_PLY {
            return self.negamax(pos, depth, -INF, INF, 0, false);
        }
        let mut delta = self.features.tune.asp_delta;
        let mut alpha = (prev - delta).max(-INF);
        let mut beta = (prev + delta).min(INF);
        loop {
            let score = self.negamax(pos, depth, alpha, beta, 0, false);
            if self.aborted {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INF);
            } else if score >= beta {
                beta = (score + delta).min(INF);
            } else {
                return score;
            }
            delta += delta / 2;
        }
    }

    fn elapsed(&self) -> Duration {
        self.tm
            .as_ref()
            .map_or(Duration::ZERO, TimeManager::elapsed)
    }

    /// Czy przerwać (flaga stop, limit węzłów, twardy limit czasu).
    #[inline]
    fn should_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if !self.can_abort {
            return false;
        }
        if self.nodes >= self.node_limit
            || (self.nodes & self.check_mask == 0
                && (self.stop.load(Ordering::Relaxed)
                    || self.tm.as_ref().is_some_and(TimeManager::hard_expired)))
        {
            self.aborted = true;
        }
        self.aborted
    }

    fn negamax(
        &mut self,
        pos: &mut Position,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        cut_node: bool,
    ) -> i32 {
        let pv_node = beta - alpha > 1;
        // Przeszukanie singularne: węzeł bez ruchu `excluded` (ten sam ply co rodzic).
        let excluded = self.excluded[ply];
        // Weryfikacja singularna działa na tym samym ply co rodzic, więc dostaje osobny slot.
        let tried_slot = ply * 2 + usize::from(excluded != Move::NONE);
        let root = ply == 0;
        self.pv.clear(ply);

        let in_check = pos.in_check();
        // Rozszerzenie przy szachu: węzeł w szachu dostaje jeden półruch więcej.
        let mut depth = depth + (in_check && self.features.check_extension) as i32;
        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply as i32 + 1);
        if self.should_stop() {
            return 0;
        }

        if !root {
            if pos.rule50() >= 100 && in_check {
                pos.ensure_check_info();
            }
            if pos.is_draw(ply) {
                return DRAW;
            }
            if pos.is_insufficient_material() {
                return DRAW;
            }
            if ply >= MAX_PLY_U - 1 {
                if !in_check {
                    let key = pos.key();
                    if let Some(e) = self.tt.probe(key) {
                        return e.eval;
                    }
                    return self.raw_eval_cached(pos, ply);
                }
                return DRAW;
            }
            // Przycinanie odległości do mata.
            alpha = alpha.max(mated_in(ply as i32));
            beta = beta.min(mate_in(ply as i32 + 1));
            if alpha >= beta {
                return alpha;
            }
        }

        let key = pos.key();
        let tt_entry = self.tt.probe(key);
        let tt_move = tt_entry.map_or(Move::NONE, |e| e.mv);
        let tt_pv = pv_node || tt_entry.is_some_and(|e| e.pv);
        let tt_capture = tt_move.is_some() && !crate::movepick::is_quiet(pos, tt_move);
        if let Some(e) = tt_entry
            && !pv_node
            && excluded == Move::NONE
            && e.depth >= depth
        {
            let s = score_from_tt(e.score, ply as i32, pos.rule50() as i32);
            let cut = match e.bound {
                Bound::Exact => true,
                Bound::Lower => s >= beta,
                Bound::Upper => s <= alpha,
                Bound::None => false,
            };
            if cut {
                return s;
            }
        }
        let raw_eval = if in_check {
            -INF
        } else {
            tt_entry.map_or_else(|| self.raw_eval_cached(pos, ply), |e| e.eval)
        };
        let static_eval = if in_check {
            -INF
        } else {
            self.corrected(pos, raw_eval)
        };

        self.evals[ply] = static_eval;
        // Ocena rośnie względem własnego poprzedniego ruchu (2 ply wcześniej).
        let improving = !in_check
            && ply >= 2
            && (!self.features.fix_improving_after_check || self.evals[ply - 2] != -INF)
            && static_eval > self.evals[ply - 2];

        // IIR: bez ruchu z TT węzeł na dużej głębokości liczymy płycej (kolejna iteracja
        // i tak go odwiedzi, już z ruchem z TT).
        if self.features.iir
            && (pv_node || cut_node)
            && depth >= 6
            && tt_move == Move::NONE
            && excluded == Move::NONE
        {
            depth -= 1;
        }

        // Razoring: ocena beznadziejnie pod alfą na małej głębokości, sprawdzamy quiescence.
        if !pv_node
            && !in_check
            && excluded == Move::NONE
            && self.features.razoring
            && depth <= 3
            && alpha.abs() < TB_WIN_IN_MAX_PLY
            && static_eval
                + self.features.margin(pct(
                    self.features.tune.razor_mul * depth,
                    self.features.tune.scale_razor,
                ))
                <= alpha
        {
            let v = self.qsearch(pos, alpha, alpha + 1, ply);
            if self.aborted {
                return 0;
            }
            if v <= alpha {
                return v;
            }
        }

        // Odwrotne przycinanie futility: ocena statyczna wyraźnie ponad beta.
        if !pv_node
            && !in_check
            && excluded == Move::NONE
            && self.features.rfp
            && depth <= 8
            && beta.abs() < TB_WIN_IN_MAX_PLY
            && static_eval
                - self.features.margin(pct(
                    self.features.tune.rfp_mul * (depth - improving as i32)
                        + self.features.tune.rfp_ttpv * tt_pv as i32,
                    self.features.tune.scale_rfp,
                ))
                >= beta
        {
            return static_eval;
        }

        // Ruch zerowy z weryfikacją na dużej głębokości (jak w Stockfishu).
        if !pv_node
            && !in_check
            && excluded == Move::NONE
            && self.features.nmp
            && depth >= 3
            && static_eval >= beta
            && ply >= self.nmp_min_ply
            && self.moves[ply.wrapping_sub(1).min(MAX_PLY_U)] != Move::NULL
            && pos.non_pawn_material_count(pos.side_to_move()) > 0
            && beta.abs() < TB_WIN_IN_MAX_PLY
        {
            // Scale < 100 = smaller null-move reduction (safer).
            let r = pct(
                nmp_reduction(&self.features.tune, depth, static_eval, beta),
                self.features.tune.scale_nmp,
            )
            .clamp(1, depth - 1);
            self.moves[ply] = Move::NULL;
            self.cont_keys[ply] = ContCtx::NONE_KEY;
            if self.net.is_some() {
                self.acc.copy_up(ply);
            }
            pos.do_null_move_lazy();
            let s = -self.negamax(pos, depth - r, -beta, -beta + 1, ply + 1, false);
            pos.undo_null_move();
            if self.aborted {
                return 0;
            }
            if s >= beta {
                let s = if s >= TB_WIN_IN_MAX_PLY { beta } else { s };
                if self.nmp_min_ply > 0 || depth < 14 {
                    return s;
                }
                self.nmp_min_ply = ply + (3 * (depth - r) / 4).max(0) as usize;
                let v = self.negamax(pos, depth - r, beta - 1, beta, ply, false);
                self.nmp_min_ply = 0;
                if self.aborted {
                    return 0;
                }
                if v >= beta {
                    return s;
                }
            }
        }

        // Probcut: dobre bicie, które przy płytszym przeszukaniu wyraźnie przekracza beta,
        // pozwala uznać odcięcie całego węzła.
        let pc_beta = beta
            + self.features.margin(pct(
                self.features.tune.probcut_margin,
                self.features.tune.scale_probcut,
            ));
        if !pv_node
            && !in_check
            && excluded == Move::NONE
            && self.features.probcut
            && depth >= 5
            && beta.abs() < TB_WIN_IN_MAX_PLY
            && !tt_entry.is_some_and(|e| {
                e.depth >= depth - 3
                    && score_from_tt(e.score, ply as i32, pos.rule50() as i32) < pc_beta
            })
        {
            pos.ensure_check_info();
            let mut picker = MovePicker::new_qsearch(pos, tt_move);
            while let Some(m) = picker.next(pos, &self.hist, &mut self.move_bufs[ply], false) {
                if !pos.is_legal(m) || !pos.see_ge(m, pc_beta - static_eval) {
                    continue;
                }
                self.moves[ply] = m;
                self.cont_keys[ply] = cont_key(pos, m);
                self.make(pos, m, ply, None);
                let mut v = -self.qsearch(pos, -pc_beta, -pc_beta + 1, ply + 1);
                if v >= pc_beta {
                    v = -self.negamax(pos, depth - 4, -pc_beta, -pc_beta + 1, ply + 1, !cut_node);
                }
                pos.undo_move(m);
                if self.aborted {
                    return 0;
                }
                if v >= pc_beta {
                    self.tt.store(
                        key,
                        m,
                        score_to_tt(v, ply as i32),
                        raw_eval,
                        depth - 4,
                        Bound::Lower,
                        tt_pv,
                    );
                    return v;
                }
            }
        }

        pos.ensure_check_info();
        let killers = self.hist.killers[ply];
        let cont = self.cont_ctx(ply);
        let mut picker = MovePicker::new(pos, tt_move, killers).with_cont(cont);
        let mut best_score = -INF;
        let mut best_move = Move::NONE;
        let orig_alpha = alpha;
        let mut legal = 0;
        let mut n_quiets = 0usize;
        let mut n_captures = 0usize;
        let mut skip_quiets = false;
        // LMP: po tylu zbadanych ruchach pozostałe ciche ruchy są pomijane.
        // Scale > 100 = more moves tried before pruning (milder LMP).
        let lmp_limit = pct(
            (self.features.tune.lmp_base + depth * depth) / (2 - improving as i32),
            self.features.tune.scale_lmp,
        );

        // Picker dostaje `false`, żeby nie ukrył cichych szachów/matów i nie zmienił
        // kolejności remisów w `pick_best`; ciche ruchy bez szachu pomijamy poniżej
        // przed kosztownym `is_legal`.
        while let Some(picked) =
            picker.next_picked(pos, &self.hist, &mut self.move_bufs[ply], false)
        {
            let m = picked.mv;
            if m == excluded {
                continue;
            }
            let quiet = picked.quiet;
            let gives_check = if skip_quiets && quiet {
                let gc = pos.gives_check(m);
                if !gc {
                    continue;
                }
                if !pos.is_legal(m) {
                    continue;
                }
                gc
            } else {
                if !pos.is_legal(m) {
                    continue;
                }
                pos.gives_check(m)
            };
            if !root
                && !pv_node
                && !in_check
                && (excluded == Move::NONE || !self.features.fix_excluded_pruning)
                && best_score > -TB_WIN_IN_MAX_PLY
                && quiet
                && !gives_check
                && (skip_quiets || (self.features.lmp && legal >= lmp_limit))
            {
                skip_quiets = true;
                continue;
            }
            // Przycinanie po historii: cichy ruch z bardzo złą historią na małej głębokości
            // (wyłącznie w posortowanym etapie `Stage::Quiet`, nie dla `TtMove`/`Killer` —
            // tamte nie są ułożone malejąco po historii i mogłyby przedwcześnie uciąć
            // wszystkie dalsze ciche ruchy z dobrą historią).
            if !root
                && (!pv_node || !self.features.fix_pv_history_pruning)
                && !in_check
                && (excluded == Move::NONE || !self.features.fix_excluded_pruning)
                && self.features.history_pruning
                && picker.in_sorted_quiet()
                && best_score > -TB_WIN_IN_MAX_PLY
                && quiet
                && !gives_check
                && depth <= 4
                && legal > 0
                && self.hist.quiet_full(pos, m, cont)
                    < pct(
                        -self.features.tune.hist_prune * depth,
                        self.features.tune.scale_hist_prune,
                    )
            {
                skip_quiets = true;
                continue;
            }
            // Futility: cichy ruch nie podniesie oceny statycznej ponad alfę.
            if !root
                && !pv_node
                && !in_check
                && (excluded == Move::NONE || !self.features.fix_excluded_pruning)
                && self.features.futility
                && best_score > -TB_WIN_IN_MAX_PLY
                && quiet
                && depth <= 8
                && static_eval
                    + self.features.margin(pct(
                        self.features.tune.fut_base
                            + self.features.tune.fut_mul * depth
                            + self.features.tune.fut_ttpv * tt_pv as i32,
                        self.features.tune.scale_fut,
                    ))
                    <= alpha
                && !gives_check
            {
                skip_quiets = true;
                continue;
            }
            // Przycinanie SEE: ruch tracący wyraźnie materiał na płytkiej głębokości.
            if !root
                && !pv_node
                && !in_check
                && (excluded == Move::NONE || !self.features.fix_excluded_pruning)
                && self.features.see_pruning
                && best_score > -TB_WIN_IN_MAX_PLY
                && !gives_check
                && depth <= 8
                && !picked.good_see
                && !pos.see_ge(
                    m,
                    pct(
                        -depth
                            * if quiet {
                                self.features.tune.see_quiet
                            } else {
                                self.features.tune.see_noisy
                            },
                        self.features.tune.scale_see,
                    ),
                )
            {
                continue;
            }
            legal += 1;
            let hist = if quiet {
                self.hist.quiet_full(pos, m, cont)
            } else {
                self.hist.capture(pos, m)
            };

            // Rozszerzenie singularne: ruch z TT wyraźnie lepszy od wszystkich pozostałych.
            // Weryfikacja idzie na tym samym ply; ruch z TT jest wybierany przed
            // wygenerowaniem listy, więc bufor `move_bufs[ply]` nie jest jeszcze w użyciu.
            let mut ext = 0;
            if !root
                && self.features.singular
                && m == tt_move
                && excluded == Move::NONE
                && depth >= 8
                && let Some(e) = tt_entry
                && e.depth >= depth - 3
                && matches!(e.bound, Bound::Lower | Bound::Exact)
            {
                let tt_score = score_from_tt(e.score, ply as i32, pos.rule50() as i32);
                if tt_score.abs() < TB_WIN_IN_MAX_PLY {
                    let sbeta = tt_score
                        - pct(
                            self.features.tune.sing_mul * depth / 10,
                            self.features.tune.scale_singular,
                        );
                    self.excluded[ply] = m;
                    self.excluded_no_alt[ply] = false;
                    let v = self.negamax(pos, (depth - 1) / 2, sbeta - 1, sbeta, ply, cut_node);
                    let no_alt =
                        self.excluded_no_alt[ply] && self.features.fix_singular_single_legal;
                    self.excluded_no_alt[ply] = false;
                    self.excluded[ply] = Move::NONE;
                    if self.aborted {
                        return 0;
                    }
                    if !no_alt {
                        if v < sbeta {
                            ext = if !pv_node
                                && v < sbeta - self.features.tune.dext_margin
                                && self.dext[ply] < DOUBLE_EXT_MAX
                            {
                                2
                            } else {
                                1
                            };
                        } else if sbeta >= beta {
                            // Multi-cut: także inne ruchy przekraczają beta.
                            return sbeta;
                        } else if tt_score >= beta {
                            // Ruch z TT nie jest jedyny, a i tak wygląda na odcięcie: liczony płycej.
                            ext = -1;
                        }
                    }
                }
            }
            self.dext[ply + 1] = self.dext[ply] + (ext >= 2) as u8;

            self.moves[ply] = m;
            self.cont_keys[ply] = cont_key(pos, m);
            let nodes_before = self.nodes;
            self.make(pos, m, ply, Some(gives_check));
            let new_depth = depth - 1 + ext;
            let score = if legal == 1 {
                // Pierwszy ruch: w węźle PV pełne okno, poza PV dziecko jest przeciwnego typu.
                -self.negamax(
                    pos,
                    new_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    !pv_node && !cut_node,
                )
            } else {
                let mut s;
                // Późne ruchy: najpierw płytsze przeszukanie zerowym oknem.
                if self.features.lmr && depth >= 2 && legal > 1 + pv_node as i32 {
                    // Redukcja w skali stałoprzecinkowej 1024 = 1 półruch.
                    let mut r = pct(
                        self.lmr[depth.min(63) as usize][(legal as usize).min(63)],
                        self.features.tune.scale_lmr,
                    );
                    r += 1024 * (!improving && !in_check) as i32;
                    r += 1024 * (cut_node as i32);
                    r += 1024 * (cut_node && !tt_pv) as i32;
                    r += 1024 * (tt_capture as i32);
                    r -= 1024 * (tt_pv as i32);
                    r -= 1024 * (in_check as i32);
                    r -= 1024 * (pos.in_check() as i32);
                    if quiet {
                        r -= hist * 1024 / self.features.tune.lmr_hist_quiet;
                    } else {
                        // Bicia redukowane słabiej, dobre (SEE ≥ 0) jeszcze słabiej.
                        r -= 1024 * (1 + picked.good_see as i32)
                            + hist * 1024 / self.features.tune.lmr_hist_noisy;
                    }
                    let r_ply = (r + 512) >> 10;
                    let reduced = (new_depth - r_ply).clamp(1, new_depth);
                    s = -self.negamax(pos, reduced, -alpha - 1, -alpha, ply + 1, true);
                    if s > alpha && reduced < new_depth {
                        // Wynik zredukowanego przeszukania koryguje głębokość ponownego:
                        // wyraźnie ponad najlepszym głębiej, ledwo ponad alfą płycej.
                        let deeper = s > best_score + self.features.tune.lmr_deeper + 2 * new_depth;
                        let shallower = s < best_score + 8;
                        let d = new_depth + deeper as i32 - shallower as i32;
                        if d > reduced {
                            s = -self.negamax(pos, d, -alpha - 1, -alpha, ply + 1, !cut_node);
                        }
                    }
                } else {
                    s = -self.negamax(pos, new_depth, -alpha - 1, -alpha, ply + 1, !cut_node);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(pos, new_depth, -beta, -alpha, ply + 1, false);
                }
                s
            };
            pos.undo_move(m);
            if root {
                self.root_effort[m.from().idx()][m.to().idx()] += self.nodes - nodes_before;
            }

            if self.aborted {
                return 0;
            }

            if score > best_score {
                if root && best_move != Move::NONE && m != best_move {
                    self.root_changes = self.root_changes.saturating_add(1);
                }
                best_score = score;
                if score > alpha {
                    best_move = m;
                    if pv_node {
                        self.pv.update(ply, m);
                    }
                    if score >= beta {
                        Self::update_stats(
                            &mut self.hist,
                            &self.features.tune,
                            pos,
                            ply,
                            depth,
                            m,
                            quiet,
                            cont,
                            &self.tried_quiets[tried_slot][..n_quiets],
                            &self.tried_captures[tried_slot][..n_captures],
                        );
                        break;
                    }
                    alpha = score;
                }
            }
            if quiet {
                if n_quiets < self.tried_quiets[tried_slot].len() {
                    self.tried_quiets[tried_slot][n_quiets] = m;
                    n_quiets += 1;
                }
            } else if n_captures < self.tried_captures[tried_slot].len() {
                self.tried_captures[tried_slot][n_captures] = m;
                n_captures += 1;
            }
        }

        if legal == 0 {
            // Bez ruchu wykluczonego: brak alternatyw to porażka weryfikacji, nie mat/pat.
            if excluded != Move::NONE {
                self.excluded_no_alt[ply] = true;
                return alpha;
            }
            return if in_check { mated_in(ply as i32) } else { DRAW };
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > orig_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        // Korekta oceny: tylko gdy wynik jest wiarygodny względem oceny statycznej
        // (najlepszy ruch cichy lub brak, granica nie wyklucza kierunku różnicy).
        if excluded != Move::NONE {
            return best_score;
        }
        if !in_check
            && (!best_move.is_some() || is_quiet(pos, best_move))
            && !(bound == Bound::Lower && best_score <= static_eval)
            && !(bound == Bound::Upper && best_score >= static_eval)
            && !is_mate(best_score)
            && self.features.corrhist
            && (!self.features.fix_corrhist_tb_guard || best_score.abs() < TB_WIN_IN_MAX_PLY)
        {
            self.hist.corr.update(pos, depth, best_score - static_eval);
        }
        let eval_store = if in_check { 0 } else { raw_eval };
        self.tt.store(
            key,
            best_move,
            score_to_tt(best_score, ply as i32),
            eval_store,
            depth,
            bound,
            tt_pv,
        );
        best_score
    }

    /// Historie po odcięciu: premia dla ruchu odcinającego, kara dla wcześniej
    /// zbadanych ruchów tej samej klasy; bicia karane także po odcięciu cichym ruchem.
    #[allow(clippy::too_many_arguments)]
    fn update_stats(
        hist: &mut Histories,
        t: &crate::tune::Tune,
        pos: &Position,
        ply: usize,
        depth: i32,
        best: Move,
        quiet: bool,
        cont: ContCtx,
        quiets: &[Move],
        captures: &[Move],
    ) {
        let bonus = (t.hist_bonus_mul * depth - t.hist_bonus_sub).clamp(0, MAX_HISTORY / 8);
        if quiet {
            hist.add_killer(ply, best);
            hist.update_quiet_full(pos, best, cont, bonus);
            for &m in quiets {
                hist.update_quiet_full(pos, m, cont, -bonus);
            }
        } else {
            hist.update_capture(pos, best, bonus);
        }
        for &m in captures {
            hist.update_capture(pos, m, -bonus);
        }
    }

    /// Quiescence: tylko ruchy „głośne” (przy szachu wszystkie ucieczki).
    pub fn qsearch(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if ply <= MAX_PLY_U {
            self.pv.clear(ply);
        }
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply as i32 + 1);
        if self.should_stop() {
            return 0;
        }
        let in_check = pos.in_check();
        if ply > 0 {
            if pos.rule50() >= 100 && in_check {
                pos.ensure_check_info();
            }
            if pos.is_draw(ply) || pos.is_insufficient_material() {
                return DRAW;
            }
        }
        if ply >= MAX_PLY_U - 1 {
            if !in_check {
                let key = pos.key();
                if let Some(e) = self.tt.probe(key) {
                    return e.eval;
                }
                return self.raw_eval_cached(pos, ply);
            }
            return DRAW;
        }

        let key = pos.key();
        let tt_entry = self.tt.probe(key);
        let tt_move = tt_entry.map_or(Move::NONE, |e| e.mv);
        let pv_node = beta - alpha > 1;
        if let Some(e) = tt_entry
            && !pv_node
        {
            let s = score_from_tt(e.score, ply as i32, pos.rule50() as i32);
            let cut = match e.bound {
                Bound::Exact => true,
                Bound::Lower => s >= beta,
                Bound::Upper => s <= alpha,
                Bound::None => false,
            };
            if cut {
                return s;
            }
        }

        let static_eval;
        let mut best_score;
        if in_check {
            static_eval = 0;
            best_score = -INF;
        } else {
            static_eval = tt_entry.map_or_else(|| self.raw_eval_cached(pos, ply), |e| e.eval);
            best_score = self.corrected(pos, static_eval);
            if best_score >= beta {
                self.tt.store(
                    key,
                    Move::NONE,
                    score_to_tt(best_score, ply as i32),
                    static_eval,
                    0,
                    Bound::Lower,
                    false,
                );
                return best_score;
            }
            alpha = alpha.max(best_score);
        }

        pos.ensure_check_info();
        let mut picker = MovePicker::new_qsearch(pos, tt_move);
        let mut best_move = Move::NONE;
        let mut legal = 0;
        while let Some(m) = picker.next(pos, &self.hist, &mut self.move_bufs[ply], false) {
            if !pos.is_legal(m) {
                continue;
            }
            // Bicia tracące materiał nie poprawią wyniku (poza ucieczkami od szachu).
            if self.features.qsearch_see
                && best_score > -TB_WIN_IN_MAX_PLY
                && !in_check
                && !pos.see_ge(m, 0)
            {
                continue;
            }
            legal += 1;
            self.make(pos, m, ply, None);
            let score = -self.qsearch(pos, -beta, -alpha, ply + 1);
            pos.undo_move(m);
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = m;
                    if score >= beta {
                        break;
                    }
                    alpha = score;
                }
            }
        }

        if in_check && legal == 0 {
            return mated_in(ply as i32);
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Upper
        };
        self.tt.store(
            key,
            best_move,
            score_to_tt(best_score, ply as i32),
            static_eval,
            0,
            bound,
            false,
        );
        debug_assert!(best_score > -INF && best_score.abs() < INF);
        best_score
    }
}

/// Mnożnik miękkiego limitu czasu: dłużej, gdy najlepszy ruch się zmienia, zajmuje mały
/// udział węzłów albo ocena spada; krócej, gdy wszystko jest stabilne.
fn time_scale(
    stable: usize,
    best_nodes: u64,
    nodes: u64,
    prev_score: i32,
    score: i32,
    bm_changes: f64,
) -> f64 {
    const STABILITY: [f64; 5] = [2.2, 1.4, 1.1, 0.9, 0.75];
    let stab = STABILITY[stable.min(STABILITY.len() - 1)];
    let frac = best_nodes as f64 / nodes.max(1) as f64;
    let node = (1.5 - frac) * 1.3;
    let drop = if is_mate(score) || is_mate(prev_score) {
        1.0
    } else {
        1.0 + f64::from((prev_score - score).clamp(-50, 100)) / 200.0
    };
    (stab * node * drop * bm_scale(bm_changes)).clamp(0.4, 3.0)
}

/// Mnożnik czasu za zmiany najlepszego ruchu w korzeniu (0..4 -> 1.0..1.48).
fn bm_scale(bm_changes: f64) -> f64 {
    1.0 + 0.12 * bm_changes
}

/// Wygładzone (`decay` 0.75) zmiany najlepszego ruchu w korzeniu, ograniczone do 4;
/// po dwóch stabilnych iteracjach bez zmian dodatkowo połowa.
fn update_bm_changes(prev: f64, root_changes: u32, stable: usize) -> f64 {
    let c = f64::from(root_changes.min(4));
    let mut bm = (prev * 0.75 + c).min(4.0);
    if c == 0.0 && stable >= 2 {
        bm *= 0.5;
    }
    bm
}

/// Redukcja NMP dla `depth >= 3`: zawsze w `[1, depth - 1]`, więc `depth - r >= 1`.
fn nmp_reduction(t: &crate::tune::Tune, depth: i32, static_eval: i32, beta: i32) -> i32 {
    (t.nmp_base + depth / 3 + ((static_eval - beta) / t.nmp_eval_div).min(3)).clamp(1, depth - 1)
}

/// Tabela LMR: `0,75 + ln(d)·ln(m) / 2,25` (log × log, jak w Stockfishu i Halogenie),
/// w skali stałoprzecinkowej 1024 = 1 półruch (zachowuje część ułamkową).
fn lmr_table(base: i32, div: i32) -> Box<[[i32; 64]; 64]> {
    let (base, div) = (f64::from(base) / 100.0, f64::from(div.max(1)) / 100.0);
    let mut t = Box::new([[0; 64]; 64]);
    for (d, row) in t.iter_mut().enumerate().skip(1) {
        for (m, r) in row.iter_mut().enumerate().skip(1) {
            *r = ((base + (d as f64).ln() * (m as f64).ln() / div) * 1024.0).round() as i32;
        }
    }
    t
}

/// Sieć wbudowana przy kompilacji (wczytana raz). Uszkodzona = komunikat i ocena zastępcza.
pub fn default_network() -> Option<Arc<Network>> {
    static NET: std::sync::OnceLock<Option<Arc<Network>>> = std::sync::OnceLock::new();
    NET.get_or_init(|| match Network::embedded() {
        Some(Ok(n)) => Some(Arc::new(n)),
        Some(Err(e)) => {
            eprintln!("info string błąd wbudowanej sieci: {e}");
            None
        }
        None => None,
    })
    .clone()
}

/// Wygodny skrót: nowy `Searcher` z prywatną TT (testy, bench).
pub fn searcher_with_hash(mb: usize) -> Searcher {
    Searcher::new(Arc::new(Tt::new(mb)), Arc::new(AtomicBool::new(false)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::{MATE, uci_score};

    fn run(fen: &str, depth: i32) -> SearchResult {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut s = searcher_with_hash(4);
        s.search(&mut pos, &Limits::depth(depth), &mut |_| {})
    }

    #[test]
    fn finds_mate_in_one() {
        // Mat na ostatniej linii.
        let r = run("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 3);
        assert_eq!(
            Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
                .unwrap()
                .move_to_uci(r.best),
            "d1d8"
        );
        assert_eq!(r.score, MATE - 1);
        assert_eq!(uci_score(r.score), "mate 1");
    }

    #[test]
    fn finds_mate_in_two() {
        // 1. Rh1! Kf8 2. Rh8#. Cichy ruch matujący bywa ucinany przez LMP na płytkiej
        // głębokości (wtedy silnik znajduje dłuższy mat), więc głębokość jest zapasowa.
        let fen = "6k1/8/5K2/8/8/8/8/R7 w - - 0 1";
        let r = run(fen, 14);
        assert_eq!(uci_score(r.score), "mate 2", "{r:?}");
    }

    #[test]
    fn search_with_network_is_deterministic_and_finds_mate() {
        let net = Some(Arc::new(nnue::random_network(32, 9)));
        for fen in crate::BENCH_FENS.iter().take(4) {
            let mut res = Vec::new();
            for _ in 0..2 {
                let mut pos = Position::from_fen(fen).unwrap();
                let mut s = searcher_with_hash(2);
                s.set_network(net.clone());
                res.push(s.search(&mut pos, &Limits::depth(6), &mut |_| {}));
            }
            assert_eq!(res[0], res[1], "{fen}");
        }
        // Mat znajduje samo przeszukiwanie, niezależnie od (losowej) oceny.
        let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
        let mut s = searcher_with_hash(2);
        s.set_network(net);
        let r = s.search(&mut pos, &Limits::depth(4), &mut |_| {});
        assert_eq!(uci_score(r.score), "mate 1");
    }

    #[test]
    fn mated_and_stalemate_at_root() {
        let r = run("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1", 3);
        assert_eq!((r.best, r.score), (Move::NONE, mated_in(0)));
        let r = run("k7/8/1Q6/8/8/8/8/7K b - - 0 1", 3);
        assert_eq!((r.best, r.score), (Move::NONE, DRAW));
    }

    #[test]
    fn wins_hanging_queen() {
        let fen = "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1";
        let r = run(fen, 3);
        assert_eq!(Position::from_fen(fen).unwrap().move_to_uci(r.best), "d1d5");
        assert!(r.score > 300);
    }

    #[test]
    fn search_is_deterministic() {
        for fen in crate::BENCH_FENS.iter().take(4) {
            let a = run(fen, 5);
            let b = run(fen, 5);
            assert_eq!(a, b, "{fen}");
        }
    }

    #[test]
    fn pv_table_is_cleared_by_search_new_game_and_qsearch() {
        let mut s = searcher_with_hash(1);
        s.pv.len[5] = 1;
        s.pv.moves[5][0] = Move(0x1234);
        let mut pos = Position::startpos();
        s.search(&mut pos, &Limits::depth(1), &mut |_| {});
        assert_eq!(s.pv.len[5], 0, "search musi wyczyścić całą PvTable");

        for i in [0, 1, 5, 100, MAX_PLY_U] {
            s.pv.len[i] = 1;
            s.pv.moves[i][0] = Move(0x1234);
        }
        s.new_game();
        assert!(
            s.pv.len.iter().all(|&len| len == 0),
            "new_game musi wyczyścić wszystkie wpisy PvTable"
        );

        s.pv.len[1] = 1;
        s.pv.moves[1][0] = Move(0x1234);
        let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        s.qsearch(&mut pos, -INF, INF, 1);
        assert_eq!(s.pv.len[1], 0, "qsearch musi wyczyścić PvTable na ply");
    }

    /// Uruchamia gałąź singularną na węźle ply 1 (depth 8) z jedynym legalnym ruchem
    /// i zwraca głębokość zapisaną w TT dziecka.
    fn singular_single_legal_child_depth(fix_singular_single_legal: bool) -> i32 {
        // Ka1 uwięziony przez Qb3; jedyny legalny ruch to h2h3, a dziecko nie jest w szachu.
        let mut pos = Position::from_fen("7k/8/8/8/7p/1q6/7P/K7 w - - 0 1").unwrap();
        assert!(!pos.in_check());
        let legal = generate_legal(&pos);
        assert_eq!(legal.len(), 1, "oczekiwany jeden legalny ruch: {legal:?}");
        let m = legal.as_slice()[0];
        let mut child = pos.clone();
        child.do_move(m);
        assert!(!child.in_check());

        let mut s = searcher_with_hash(4);
        s.set_network(None);
        // Bez IIR, żeby zapisana w TT głębokość dziecka wprost odpowiadała `new_depth`.
        let mut features = Features::default();
        assert!(features.singular);
        features.iir = false;
        features.fix_singular_single_legal = fix_singular_single_legal;
        s.set_features(features);

        // Węzeł nie-korzeniowy na ply 1 z ruchem z TT: gałąź singularna wymaga
        // depth >= 8 oraz wpisu e.depth >= depth - 3 i bound Lower/Exact.
        s.tt.store(pos.key(), m, 0, 0, 8, Bound::Lower, true);
        let score = s.negamax(&mut pos, 8, -INF, INF, 1, false);
        assert!(
            score > -INF && score < INF,
            "niesensowny wynik rodzica: {score}"
        );
        assert_eq!(s.excluded[1], Move::NONE);
        assert!(!s.excluded_no_alt[1]);

        let e = s.tt.probe(child.key()).expect("brak wpisu TT dziecka");
        e.depth
    }

    #[test]
    fn singular_with_single_legal_move_does_not_extend() {
        // Poprawka włączona: brak alternatywy po wykluczeniu ruchu z TT => ext = 0,
        // więc dziecko dostaje depth 7.
        assert_eq!(
            singular_single_legal_child_depth(true),
            7,
            "pojedynczy legalny ruch nie może rozszerzać weryfikacji singularnej"
        );
        // Poprawka domyślnie wyłączona: stara logika (ext = 1) daje dziecku depth 8.
        assert_eq!(
            singular_single_legal_child_depth(false),
            8,
            "domyślnie wyłączony przełącznik powinien zachować starą ścieżkę"
        );
    }

    #[test]
    fn eval_cache_is_filled_and_cleared() {
        let pos = Position::startpos();
        let mut s = searcher_with_hash(4);
        s.set_network(None);

        // Wypełnia cache, a drugie odwołanie zwraca zapisany wynik.
        let expected = s.eval(&pos, 1);
        let v = s.raw_eval_cached(&pos, 1);
        assert_eq!(v, expected);
        assert_eq!(s.eval_cache[1], Some((pos.key(), v)));
        // Inny klucz jest ignorowany i nadpisywany; dopasowany klucz jest zwracany z cache.
        s.eval_cache[1] = Some((!pos.key(), v + 1));
        assert_eq!(s.raw_eval_cached(&pos, 1), v);
        assert_eq!(s.eval_cache[1], Some((pos.key(), v)));
        s.eval_cache[1] = Some((pos.key(), v + 7));
        assert_eq!(s.raw_eval_cached(&pos, 1), v + 7);

        // new_game czyści cache.
        s.new_game();
        assert_eq!(s.eval_cache[1], None);

        // set_network czyści cache.
        let _ = s.raw_eval_cached(&pos, 1);
        assert!(s.eval_cache[1].is_some());
        s.set_network(None);
        assert_eq!(s.eval_cache[1], None);

        // search też czyści cache na starcie.
        s.eval_cache[MAX_PLY_U] = Some((pos.key(), 123));
        let mut search_pos = pos.clone();
        let _ = s.search(&mut search_pos, &Limits::depth(1), &mut |_| {});
        assert_eq!(s.eval_cache[MAX_PLY_U], None);
    }

    #[test]
    fn eval_cache_search_is_legal_and_deterministic() {
        for fen in [chess::STARTPOS_FEN, "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"] {
            let root = Position::from_fen(fen).unwrap();
            let mut results = Vec::new();
            for _ in 0..2 {
                let mut pos = root.clone();
                let mut s = searcher_with_hash(4);
                s.set_network(None);
                let r = s.search(&mut pos, &Limits::depth(4), &mut |_| {});
                assert!(r.depth >= 4, "{fen}: {r:?}");
                assert!(
                    generate_legal(&root).contains(r.best),
                    "{fen}: nielegalny best {:?}",
                    r.best
                );
                results.push(r);
            }
            assert_eq!(results[0], results[1], "{fen}");
        }
    }

    #[test]
    fn eval_cache_nnue_search_is_legal_and_deterministic() {
        let net = Some(Arc::new(nnue::random_network(32, 9)));
        for fen in [chess::STARTPOS_FEN, "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"] {
            let root = Position::from_fen(fen).unwrap();
            let mut results = Vec::new();
            for _ in 0..2 {
                let mut pos = root.clone();
                let mut s = searcher_with_hash(4);
                s.set_network(net.clone());
                let r = s.search(&mut pos, &Limits::depth(4), &mut |_| {});
                assert!(r.depth >= 1, "{fen}: {r:?}");
                assert!(
                    generate_legal(&root).contains(r.best),
                    "{fen}: nielegalny best {:?}",
                    r.best
                );
                results.push(r);
            }
            assert_eq!(results[0], results[1], "{fen}");
        }
    }

    #[test]
    fn qsearch_stand_pat_stores_lower_bound_tt() {
        let fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1";
        let root = Position::from_fen(fen).unwrap();
        assert!(!root.in_check());
        let raw_eval = crate::eval::evaluate(&root);

        // Stand-pat zapisuje wpis TT z depth 0, Bound::Lower i surową oceną.
        let mut s = searcher_with_hash(1);
        s.set_network(None);
        let mut pos = root.clone();
        let score = s.qsearch(&mut pos, -30_001, -30_000, 1);
        assert_eq!(score, raw_eval);
        let e =
            s.tt.probe(root.key())
                .expect("brak wpisu TT po stand-pacie");
        assert_eq!(e.depth, 0);
        assert_eq!(e.bound, Bound::Lower);
        assert_eq!(e.eval, raw_eval);
        assert_eq!(e.mv, Move::NONE);
    }

    #[test]
    fn nmp_reduction_stays_within_depth_bounds() {
        for depth in [3, 4, 10] {
            for diff in [0, 100, 1000, 5000] {
                let beta = 0;
                let r = nmp_reduction(&crate::tune::Tune::default(), depth, beta + diff, beta);
                assert!(
                    (1..=depth - 1).contains(&r),
                    "depth={depth} diff={diff} r={r}"
                );
            }
        }
        assert_eq!(
            nmp_reduction(&crate::tune::Tune::default(), 3, 5000, 0),
            2,
            "górne ograniczenie depth - 1"
        );
    }

    #[test]
    fn update_bm_changes_decays_caps_and_reduces_when_stable() {
        // Brak zmian i brak historii = 0.
        assert_eq!(update_bm_changes(0.0, 0, 0), 0.0);
        assert_eq!(update_bm_changes(0.0, 0, 5), 0.0);
        // Nowe zmiany dodają się do wygaszonej historii (0.75 * prev + c).
        assert!((update_bm_changes(2.0, 1, 0) - 2.5).abs() < 1e-12);
        // Gdy są zmiany w korzeniu, stabilność z poprzednich iteracji nie połowi wyniku.
        assert!((update_bm_changes(2.0, 1, 2) - 2.5).abs() < 1e-12);
        assert!((update_bm_changes(2.0, 1, 5) - 2.5).abs() < 1e-12);
        // Wygaszanie bez nowych zmian: 0.75 * prev.
        assert!((update_bm_changes(4.0, 0, 0) - 3.0).abs() < 1e-12);
        // Dwie lub więcej stabilnych iteracji bez zmian dodatkowo połowią wartość.
        assert!((update_bm_changes(2.0, 0, 1) - 1.5).abs() < 1e-12);
        assert!((update_bm_changes(2.0, 0, 2) - 0.75).abs() < 1e-12);
        assert!((update_bm_changes(2.0, 0, 3) - 0.75).abs() < 1e-12);
        // Sufit: wynik nigdy ponad 4, również przy wielu zmianach w korzeniu.
        assert_eq!(update_bm_changes(4.0, 4, 0), 4.0);
        assert_eq!(update_bm_changes(4.0, 1, 0), 4.0);
        assert_eq!(update_bm_changes(3.0, 2, 0), 4.0);
        assert_eq!(update_bm_changes(0.0, u32::MAX, 0), 4.0);
    }

    #[test]
    fn bm_scale_is_bounded() {
        assert!((bm_scale(0.0) - 1.0).abs() < 1e-12);
        assert!((bm_scale(4.0) - 1.48).abs() < 1e-12);
        let mut bm = 0.0;
        for changes in [0u32, 1, 2, 3, 4, 10] {
            bm = update_bm_changes(bm, changes, 0);
            let scale = bm_scale(bm);
            assert!((1.0..=1.48).contains(&scale), "bm={bm} scale={scale}");
        }
    }

    #[test]
    fn time_scale_matches_baseline_without_bm_changes_and_respects_bounds() {
        const STABILITY: [f64; 5] = [2.2, 1.4, 1.1, 0.9, 0.75];
        for stable in [0usize, 1, 2, 3, 4, 8] {
            for (best_nodes, nodes) in [(0u64, 0u64), (0, 100), (50, 100), (100, 100)] {
                for (prev_score, score) in
                    [(50, 50), (100, 0), (100, -100), (0, 100), (MATE - 3, 0)]
                {
                    let stab = STABILITY[stable.min(4)];
                    let frac = best_nodes as f64 / nodes.max(1) as f64;
                    let node = (1.5 - frac) * 1.3;
                    let drop = if is_mate(score) || is_mate(prev_score) {
                        1.0
                    } else {
                        1.0 + f64::from((prev_score - score).clamp(-50, 100)) / 200.0
                    };
                    let expected = (stab * node * drop).clamp(0.4, 3.0);
                    let got = time_scale(stable, best_nodes, nodes, prev_score, score, 0.0);
                    assert!(
                        (got - expected).abs() < 1e-12,
                        "stable={stable} {best_nodes}/{nodes} {prev_score}->{score}: {got} != {expected}"
                    );
                    assert!((0.4..=3.0).contains(&got));

                    let with_bm = time_scale(stable, best_nodes, nodes, prev_score, score, 4.0);
                    assert!((0.4..=3.0).contains(&with_bm));
                    assert!(with_bm >= got);
                }
            }
        }
        // Dolne i górne przycięcie zakresu [0.4, 3.0].
        assert!((time_scale(4, 100, 100, 0, 100, 0.0) - 0.4).abs() < 1e-12);
        assert!((time_scale(0, 0, 100, 100, 0, 0.0) - 3.0).abs() < 1e-12);
        assert!((time_scale(0, 0, 100, 0, 0, 4.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn first_iteration_abort_respects_feature_flag_deterministically() {
        let root = Position::startpos();
        let legal = generate_legal(&root);

        // Domyślnie (fix_first_iteration_abort = true) limit węzłów przerywa w 1. iteracji.
        let mut pos = root.clone();
        let mut s_default = searcher_with_hash(1);
        assert!(s_default.features().fix_first_iteration_abort);
        let r_abort = s_default.search(&mut pos, &Limits::parse("nodes 1"), &mut |_| {});
        assert_eq!(r_abort.nodes, 1);
        assert_eq!(r_abort.depth, 0);
        assert!(legal.contains(r_abort.best));

        // Przy wyłączonej fladze 1. iteracja musi się zakończyć przed przerwaniem.
        let mut pos = root;
        let mut s_no_abort = searcher_with_hash(1);
        s_no_abort.set_features(Features {
            fix_first_iteration_abort: false,
            ..Features::default()
        });
        let r_full = s_no_abort.search(&mut pos, &Limits::parse("nodes 1"), &mut |_| {});
        assert!(r_full.depth >= 1);
        assert!(r_full.nodes > 1);
        assert!(legal.contains(r_full.best));
    }

    #[test]
    fn root_effort_accumulates_across_iterations_and_resets_per_search() {
        let mut s = searcher_with_hash(4);
        let mut pos = Position::startpos();
        let mut nodes_after_d3 = 0u64;
        let r4 = s.search(&mut pos, &Limits::depth(4), &mut |info| {
            if info.depth == 3 {
                nodes_after_d3 = info.nodes;
            }
        });
        assert_eq!(r4.depth, 4);
        assert!(nodes_after_d3 > 10);

        let effort_sum: u64 = s.root_effort.iter().flatten().sum();
        let iter4_nodes = r4.nodes - nodes_after_d3;
        // Narastające zliczanie obejmuje też iteracje 1..=3, więc suma przekracza
        // same węzły 4. iteracji i nie przekracza łącznej liczby węzłów wyszukiwania.
        assert!(
            effort_sum > iter4_nodes && effort_sum <= r4.nodes,
            "effort_sum={effort_sum} iter4_nodes={iter4_nodes} total={}",
            r4.nodes
        );
        let best_effort = s.root_effort[r4.best.from().idx()][r4.best.to().idx()];
        assert!(best_effort > 0 && best_effort <= effort_sum);

        // Kolejne wyszukiwanie musi wyzerować tablicę na starcie.
        let mut pos = Position::startpos();
        let r1 = s.search(&mut pos, &Limits::depth(1), &mut |_| {});
        let effort_after_reset: u64 = s.root_effort.iter().flatten().sum();
        assert!(
            effort_after_reset <= r1.nodes,
            "effort_after_reset={effort_after_reset} r1.nodes={}",
            r1.nodes
        );
    }

    #[test]
    fn lmr_table_is_fixed_point_scale_1024() {
        let t = lmr_table(75, 225);
        // 0,75 półrucha = 768 w skali 1024.
        assert_eq!(t[1][1], 768);
        // Większe głębokości dają > 2 półruchów, z zachowaną częścią ułamkową.
        assert!(t[8][8] > 2048, "t[8][8]={}", t[8][8]);
        assert_ne!(t[8][8] % 1024, 0, "część ułamkowa musi być zachowana");
        // Wiersz/kolumna 0 pozostają zerowe.
        assert!(t[0].iter().all(|&v| v == 0));
        assert!(t.iter().all(|row| row[0] == 0));
    }
}

#[cfg(test)]
mod endgame_tests {
    use super::*;
    use crate::score::is_mate;

    fn mate_search(fen: &str, nodes: u64) -> SearchResult {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut s = searcher_with_hash(4);
        let limits = Limits {
            nodes: Some(nodes),
            ..Default::default()
        };
        s.search(&mut pos, &limits, &mut |_| {})
    }

    #[test]
    fn mates_with_queen_and_king_from_hard_position() {
        // Wcześniej silnik utykał tu na ocenie ~+1600 i kręcił hetmanem do remisu.
        let r = mate_search("8/8/8/4k3/8/8/8/KQ6 w - - 0 1", 1_500_000);
        assert!(is_mate(r.score) && r.score > 0, "brak mata K+Q vs K: {r:?}");
    }

    #[test]
    fn mates_with_queen_and_king_before_fifty_move_rule() {
        // Licznik 50 ruchów nie może odebrać wygranej, gdy mat mieści się w limicie.
        let r = mate_search("8/8/8/4k3/8/8/8/KQ6 w - - 60 1", 1_500_000);
        assert!(
            is_mate(r.score) && r.score > 0,
            "brak mata K+Q vs K przy rule50=60: {r:?}"
        );
    }
}
