//! Etapowy wybór ruchów (PLAN.md 3.2) i historie.
//!
//! Kolejność w zwykłym węźle: ruch z TT → dobre bicia i promocja na hetmana (MVV, SEE ≥ 0
//! sprawdzane przy wyborze) → killer 1, killer 2 → ruchy ciche wg historii → złe bicia
//! i słabe promocje. Ciche ruchy oceniane są sumą butterfly i continuation history (1 i 2 ply),
//! bicia wartością ofiary (MVV) z dodatkiem historii bić. Generator działa dopiero wtedy,
//! gdy etap jest potrzebny, więc odcięcie na ruchu z TT nie płaci za generowanie.

use chess::see::see_value;
use chess::{GenType, Move, MoveKind, MoveList, PieceType, Position, generate, is_pseudo_legal};

use crate::score::MAX_PLY;

/// Granica wartości historii (wzór z „grawitacją”: wartości zbiegają do ±MAX_HISTORY).
pub const MAX_HISTORY: i32 = 16_384;

/// Tablica continuation history dla jednego poprzedniego ruchu: `[figura][na]`.
pub type ContTable = [[i16; 64]; 12];

static ZERO_CONT: ContTable = [[0; 64]; 12];

/// Kontekst ruchów poprzednich (1 i 2 ply wstecz) do continuation history: indeks
/// `figura·64 + pole docelowe` albo [`ContCtx::NONE_KEY`] (brak ruchu, ruch zerowy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContCtx {
    pub keys: [u16; 3],
}

impl ContCtx {
    pub const NONE_KEY: u16 = u16::MAX;
    pub const NONE: ContCtx = ContCtx {
        keys: [Self::NONE_KEY; 3],
    };
}

/// Klucz ruchu do continuation history (`figura·64 + na`).
#[inline]
pub fn cont_key(pos: &Position, m: Move) -> u16 {
    pos.piece_on(m.from())
        .map_or(ContCtx::NONE_KEY, |p| (p.idx() * 64 + m.to().idx()) as u16)
}

/// Grawitacja: `h += b - h·|b| / MAX`.
#[inline]
fn gravity(h: &mut i16, bonus: i32) {
    let b = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let v = *h as i32 + b - (*h as i32) * b.abs() / MAX_HISTORY;
    *h = v as i16;
}

/// Liczba wpisów tablicy korekty na kolor (potęga dwójki).
pub const CORR_SIZE: usize = 16_384;
/// Wartości korekty są w 1/256 centypiona.
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 64;

/// Historia korekty oceny statycznej: `[kolor na ruchu][klucz % CORR_SIZE]`.
#[derive(Clone)]
pub struct CorrHist {
    pub pawn: Box<[[i32; CORR_SIZE]; 2]>,
    /// `[kolor figur][kolor na ruchu][klucz]`.
    pub non_pawn: Box<[[[i32; CORR_SIZE]; 2]; 2]>,
}

impl std::fmt::Debug for CorrHist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CorrHist")
    }
}

impl Default for CorrHist {
    fn default() -> Self {
        CorrHist {
            pawn: vec![[0; CORR_SIZE]; 2]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            non_pawn: vec![[[0; CORR_SIZE]; 2]; 2]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        }
    }
}

impl CorrHist {
    #[inline]
    fn slots(pos: &Position) -> (usize, usize, usize, usize) {
        let (_, pawn, np) = pos.keys();
        let m = CORR_SIZE - 1;
        (
            pos.side_to_move().idx(),
            pawn as usize & m,
            np[0] as usize & m,
            np[1] as usize & m,
        )
    }

    /// Korekta w centypionach dla pozycji.
    #[inline]
    pub fn correction(&self, pos: &Position) -> i32 {
        let (c, p, w, b) = Self::slots(pos);
        let sum = 2 * self.pawn[c][p] + self.non_pawn[0][c][w] + self.non_pawn[1][c][b];
        sum / (2 * CORR_GRAIN)
    }

    /// Przesuwa wpisy w stronę `diff` (wynik przeszukiwania − ocena statyczna), z wagą
    /// rosnącą z głębokością.
    #[inline]
    pub fn update(&mut self, pos: &Position, depth: i32, diff: i32) {
        let (c, p, w, b) = Self::slots(pos);
        let weight = (depth + 1).min(16);
        let target = diff * CORR_GRAIN;
        let upd = |e: &mut i32| {
            *e = ((*e * (CORR_GRAIN - weight) + target * weight) / CORR_GRAIN)
                .clamp(-CORR_MAX, CORR_MAX);
        };
        upd(&mut self.pawn[c][p]);
        upd(&mut self.non_pawn[0][c][w]);
        upd(&mut self.non_pawn[1][c][b]);
    }
}

#[derive(Clone)]
pub struct Histories {
    /// `[kolor][z][na]`.
    pub butterfly: Box<[[[i16; 64]; 64]; 2]>,
    pub killers: Box<[[Move; 2]; MAX_PLY as usize + 4]>,
    /// Historia bić: `[figura bijąca][na][typ ofiary]` (typ króla = promocja bez bicia).
    pub capture: Box<[[[i16; 6]; 64]; 12]>,
    /// Continuation history: `[figura·64 + na poprzedniego ruchu]` → [`ContTable`].
    pub cont: Vec<ContTable>,
    /// Korekta oceny statycznej.
    pub corr: CorrHist,
}

impl std::fmt::Debug for Histories {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Histories")
    }
}

impl Default for Histories {
    fn default() -> Self {
        Histories {
            butterfly: Box::new([[[0; 64]; 64]; 2]),
            killers: Box::new([[Move::NONE; 2]; MAX_PLY as usize + 4]),
            capture: Box::new([[[0; 6]; 64]; 12]),
            cont: vec![[[0; 64]; 12]; 12 * 64],
            corr: CorrHist::default(),
        }
    }
}

impl Histories {
    pub fn clear(&mut self) {
        *self = Histories::default();
    }

    #[inline]
    pub fn quiet(&self, pos: &Position, m: Move) -> i32 {
        self.butterfly[pos.side_to_move().idx()][m.from().idx()][m.to().idx()] as i32
    }

    /// Premia (lub kara) z grawitacją: `h += b - h·|b| / MAX`.
    #[inline]
    pub fn update_quiet(&mut self, pos: &Position, m: Move, bonus: i32) {
        gravity(
            &mut self.butterfly[pos.side_to_move().idx()][m.from().idx()][m.to().idx()],
            bonus,
        );
    }

    /// Historia cichego ruchu: butterfly + continuation history 1 i 2 ply wstecz.
    #[inline]
    pub fn quiet_full(&self, pos: &Position, m: Move, ctx: ContCtx) -> i32 {
        let ct = self.cont_tables(ctx);
        self.quiet_full_fast(pos.side_to_move().idx(), pos, m, ct)
    }

    /// Rozwiązuje 3 tablice continuation history raz przed pętlą oceny ruchów.
    #[inline]
    pub fn cont_tables(&self, ctx: ContCtx) -> [&ContTable; 3] {
        let resolve = |pk: u16| -> &ContTable {
            if pk != ContCtx::NONE_KEY {
                self.cont.get(pk as usize).unwrap_or(&ZERO_CONT)
            } else {
                &ZERO_CONT
            }
        };
        [
            resolve(ctx.keys[0]),
            resolve(ctx.keys[1]),
            resolve(ctx.keys[2]),
        ]
    }

    /// Szybka historia cichego ruchu z wcześniej rozwiązanymi tabelami `cont_tables`.
    #[inline]
    pub fn quiet_full_fast(
        &self,
        side: usize,
        pos: &Position,
        m: Move,
        ct: [&ContTable; 3],
    ) -> i32 {
        let from = m.from().idx();
        let to = m.to().idx();
        let mut h = self.butterfly[side][from][to] as i32;
        if let Some(p) = pos.piece_on(m.from()) {
            let pi = p.idx();
            h += ct[0][pi][to] as i32 + ct[1][pi][to] as i32 + ct[2][pi][to] as i32;
        }
        h
    }

    /// Aktualizacja butterfly i continuation history cichego ruchu.
    #[inline]
    pub fn update_quiet_full(&mut self, pos: &Position, m: Move, ctx: ContCtx, bonus: i32) {
        self.update_quiet(pos, m, bonus);
        let k = cont_key(pos, m);
        if k != ContCtx::NONE_KEY {
            let (piece, to) = ((k / 64) as usize, (k % 64) as usize);
            for &pk in &ctx.keys {
                if pk != ContCtx::NONE_KEY {
                    gravity(&mut self.cont[pk as usize][piece][to], bonus);
                }
            }
        }
    }

    /// Indeksy historii bić: (figura bijąca, na, typ ofiary).
    #[inline]
    fn capture_idx(pos: &Position, m: Move) -> (usize, usize, usize) {
        let piece = pos.piece_on(m.from()).map_or(0, |p| p.idx());
        let victim = match m.kind() {
            MoveKind::EnPassant => PieceType::Pawn.idx(),
            _ => pos
                .piece_on(m.to())
                .map_or(PieceType::King.idx(), |p| p.kind.idx()),
        };
        (piece, m.to().idx(), victim)
    }

    /// Historia bicia (lub promocji).
    #[inline]
    pub fn capture(&self, pos: &Position, m: Move) -> i32 {
        let (p, t, v) = Self::capture_idx(pos, m);
        self.capture[p][t][v] as i32
    }

    #[inline]
    pub fn update_capture(&mut self, pos: &Position, m: Move, bonus: i32) {
        let (p, t, v) = Self::capture_idx(pos, m);
        gravity(&mut self.capture[p][t][v], bonus);
    }

    #[inline]
    pub fn add_killer(&mut self, ply: usize, m: Move) {
        let k = &mut self.killers[ply];
        if k[0] != m {
            k[1] = k[0];
            k[0] = m;
        }
    }
}

/// Czy ruch jest „cichy” (nie bicie, nie promocja; roszada jest cicha).
#[inline]
pub fn is_quiet(pos: &Position, m: Move) -> bool {
    match m.kind() {
        MoveKind::Promotion | MoveKind::EnPassant => false,
        MoveKind::Castling => true,
        MoveKind::Normal => pos.piece_on(m.to()).is_none(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    TtMove,
    GenNoisy,
    GoodNoisy,
    Killer1,
    Killer2,
    GenQuiet,
    Quiet,
    BadNoisy,
    EvTtMove,
    EvGen,
    Evasions,
    QsTtMove,
    QsGen,
    QsNoisy,
    Done,
}

/// Bufor roboczy dla [`MovePicker`] trzymany w [`Searcher`](crate::search::Searcher) na każdy ply,
/// żeby nie zerować 1,5 KB pamięci w każdym węźle.
#[derive(Clone)]
pub struct MoveBuf {
    list: MoveList,
    keys: [i32; chess::types::MAX_MOVES],
}

impl std::fmt::Debug for MoveBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MoveBuf(len={})", self.list.len())
    }
}

impl Default for MoveBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveBuf {
    pub const fn new() -> MoveBuf {
        MoveBuf {
            list: MoveList::new(),
            keys: [0; chess::types::MAX_MOVES],
        }
    }
}

/// Ruch wybrany przez `MovePicker` wraz z już policzonymi cechami selekcji.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Picked {
    pub mv: Move,
    pub quiet: bool,
    /// `true`, jeśli etap `GoodNoisy` sprawdził już `pos.see_ge(mv, 0)`.
    pub good_see: bool,
}

pub struct MovePicker {
    stage: Stage,
    tt_move: Move,
    killers: [Move; 2],
    cont: ContCtx,
    idx: usize,
    bad_len: usize,
    bad_idx: usize,
}

/// Klucz wyboru: maksimum kluczy to ruch o najwyższej ocenie, a przy remisie ten
/// o najniższej pozycji na liście (tak samo jak przeszukanie z `>`).
#[inline]
fn key(score: i32, pos: usize) -> i32 {
    debug_assert!((-(1 << 22)..1 << 22).contains(&score) && pos < 256);
    score * 256 + (255 - pos as i32)
}

impl std::fmt::Debug for MovePicker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MovePicker({:?})", self.stage)
    }
}

/// Wartość ofiary do MVV (bicie w przelocie = pion).
#[inline]
fn noisy_score(pos: &Position, m: Move) -> i32 {
    let victim = match m.kind() {
        MoveKind::EnPassant => see_value(PieceType::Pawn),
        _ => pos.piece_on(m.to()).map_or(0, |p| see_value(p.kind)),
    };
    let promo = if m.kind() == MoveKind::Promotion {
        see_value(m.promo())
    } else {
        0
    };
    // MVV, a przy równej ofierze tańszy atakujący pierwszy.
    let attacker = pos.piece_on(m.from()).map_or(0, |p| p.kind.idx() as i32);
    (victim + promo) * 8 - attacker
}

/// Ocena ruchu głośnego: MVV plus historia bić.
#[inline]
fn noisy_key(pos: &Position, hist: &Histories, m: Move) -> i32 {
    noisy_score(pos, m) + hist.capture(pos, m) / 8
}

/// Szybkie maksimum z niepustego wycinka `i32` (AVX2 / NEON / skalar).
#[inline(always)]
#[allow(unsafe_code)]
fn max_i32_slice(slice: &[i32]) -> i32 {
    debug_assert!(!slice.is_empty());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let n = slice.len();
        let ptr = slice.as_ptr();
        let mut best = slice[0];
        let mut i = if n >= 8 {
            // SAFETY: i + 8 <= n; odczyt 32 B z poprawnego wycinka.
            unsafe {
                let mut vmax = _mm256_loadu_si256(ptr.cast());
                let mut j = 8usize;
                while j + 8 <= n {
                    let v = _mm256_loadu_si256(ptr.add(j).cast());
                    vmax = _mm256_max_epi32(vmax, v);
                    j += 8;
                }
                let hi = _mm256_extracti128_si256::<1>(vmax);
                let mut m128 = _mm_max_epi32(_mm256_castsi256_si128(vmax), hi);
                m128 = _mm_max_epi32(m128, _mm_shuffle_epi32::<0b01_00_11_10>(m128));
                m128 = _mm_max_epi32(m128, _mm_shuffle_epi32::<0b00_00_00_01>(m128));
                best = _mm_cvtsi128_si32(m128);
                j
            }
        } else {
            1
        };
        while i < n {
            let v = slice[i];
            if v > best {
                best = v;
            }
            i += 1;
        }
        best
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = slice.len();
        let ptr = slice.as_ptr();
        let mut best = slice[0];
        let mut i = if n >= 4 {
            // SAFETY: i + 4 <= n; NEON jest obowiązkowy na aarch64.
            unsafe {
                let mut vmax = vld1q_s32(ptr);
                let mut j = 4usize;
                while j + 4 <= n {
                    vmax = vmaxq_s32(vmax, vld1q_s32(ptr.add(j)));
                    j += 4;
                }
                best = vmaxvq_s32(vmax);
                j
            }
        } else {
            1
        };
        while i < n {
            let v = slice[i];
            if v > best {
                best = v;
            }
            i += 1;
        }
        best
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    {
        let mut best = slice[0];
        for &v in &slice[1..] {
            if v > best {
                best = v;
            }
        }
        best
    }
}

impl MovePicker {
    /// Węzeł przeszukiwania głównego.
    pub fn new(pos: &Position, tt_move: Move, killers: [Move; 2]) -> MovePicker {
        let in_check = pos.in_check();
        let tt_ok = tt_move.is_some() && is_pseudo_legal(pos, tt_move);
        let stage = match (in_check, tt_ok) {
            (true, true) => Stage::EvTtMove,
            (true, false) => Stage::EvGen,
            (false, true) => Stage::TtMove,
            (false, false) => Stage::GenNoisy,
        };
        MovePicker {
            stage,
            tt_move: if tt_ok { tt_move } else { Move::NONE },
            killers,
            cont: ContCtx::NONE,
            idx: 0,
            bad_len: 0,
            bad_idx: 0,
        }
    }

    /// Ustawia kontekst continuation history do oceny cichych ruchów.
    pub fn with_cont(mut self, cont: ContCtx) -> MovePicker {
        self.cont = cont;
        self
    }

    /// Quiescence: przy szachu wszystkie ucieczki, w przeciwnym razie tylko ruchy „głośne”.
    pub fn new_qsearch(pos: &Position, tt_move: Move) -> MovePicker {
        let in_check = pos.in_check();
        let tt_ok = tt_move.is_some()
            && is_pseudo_legal(pos, tt_move)
            && (in_check || !is_quiet(pos, tt_move));
        let stage = match (in_check, tt_ok) {
            (true, true) => Stage::EvTtMove,
            (true, false) => Stage::EvGen,
            (false, true) => Stage::QsTtMove,
            (false, false) => Stage::QsGen,
        };
        MovePicker {
            stage,
            tt_move: if tt_ok { tt_move } else { Move::NONE },
            killers: [Move::NONE; 2],
            cont: ContCtx::NONE,
            idx: 0,
            bad_len: 0,
            bad_idx: 0,
        }
    }

    /// Ruch o najwyższej ocenie spośród pozostałych (sortowanie przez wybór, leniwie).
    fn pick_best(&mut self, buf: &mut MoveBuf) -> Option<Move> {
        let n = buf.list.len().min(chess::types::MAX_MOVES);
        let idx = self.idx;
        if idx >= n {
            return None;
        }
        // Maksimum wektorowo; pozycję zwycięzcy niesie sam klucz.
        let max = max_i32_slice(&buf.keys[idx..n]);
        let best = 255 - (max & 255) as usize;
        if best != idx {
            buf.list.as_mut_slice().swap(idx, best);
            let (a, b) = (buf.keys[idx], buf.keys[best]);
            // Pozycja w kluczu zostaje przy miejscu na liście, ocena idzie z ruchem.
            buf.keys[idx] = (b & !255) | (255 - idx as i32);
            buf.keys[best] = (a & !255) | (255 - best as i32);
        }
        self.idx = idx + 1;
        Some(buf.list.as_slice()[idx])
    }

    /// Ocenia ruchy `buf.list[from..]` funkcją `score`.
    #[inline]
    fn score_from(&mut self, buf: &mut MoveBuf, from: usize, mut score: impl FnMut(Move) -> i32) {
        for i in from..buf.list.len() {
            buf.keys[i] = key(score(buf.list.as_slice()[i]), i);
        }
    }

    /// Następny ruch pseudolegalny albo `None`. `skip_quiets` pomija wszystkie ciche ruchy.
    #[inline]
    pub fn next(
        &mut self,
        pos: &Position,
        hist: &Histories,
        buf: &mut MoveBuf,
        skip_quiets: bool,
    ) -> Option<Move> {
        self.next_picked(pos, hist, buf, skip_quiets).map(|p| p.mv)
    }

    /// `true`, jeśli ostatni wydany ruch pochodził z posortowanego etapu `Stage::Quiet`
    /// (nie z `TtMove` ani `Killer1`/`Killer2`).
    #[inline]
    pub fn in_sorted_quiet(&self) -> bool {
        self.stage == Stage::Quiet
    }

    /// Następny ruch pseudolegalny wraz z metadanymi (`quiet`, `good_see`).
    pub fn next_picked(
        &mut self,
        pos: &Position,
        hist: &Histories,
        buf: &mut MoveBuf,
        skip_quiets: bool,
    ) -> Option<Picked> {
        loop {
            match self.stage {
                Stage::TtMove => {
                    self.stage = Stage::GenNoisy;
                    let m = self.tt_move;
                    return Some(Picked {
                        mv: m,
                        quiet: is_quiet(pos, m),
                        good_see: false,
                    });
                }
                Stage::GenNoisy => {
                    buf.list.clear();
                    generate(pos, GenType::Noisy, &mut buf.list);
                    self.score_from(buf, 0, |m| noisy_key(pos, hist, m));
                    self.idx = 0;
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => match self.pick_best(buf) {
                    Some(m) if m == self.tt_move => {}
                    Some(m) => {
                        let weak_promo =
                            m.kind() == MoveKind::Promotion && m.promo() != PieceType::Queen;
                        if weak_promo || !pos.see_ge(m, 0) {
                            // Miejsce `bad_len` < `idx` jest już wydane.
                            buf.list.as_mut_slice()[self.bad_len] = m;
                            self.bad_len += 1;
                        } else {
                            return Some(Picked {
                                mv: m,
                                quiet: false,
                                good_see: true,
                            });
                        }
                    }
                    None => self.stage = Stage::Killer1,
                },
                Stage::Killer1 | Stage::Killer2 => {
                    let k = if self.stage == Stage::Killer1 {
                        self.stage = Stage::Killer2;
                        self.killers[0]
                    } else {
                        self.stage = Stage::GenQuiet;
                        self.killers[1]
                    };
                    let dup = self.stage == Stage::GenQuiet && k == self.killers[0];
                    if !skip_quiets
                        && !dup
                        && k.is_some()
                        && k != self.tt_move
                        && is_pseudo_legal(pos, k)
                        && is_quiet(pos, k)
                    {
                        return Some(Picked {
                            mv: k,
                            quiet: true,
                            good_see: false,
                        });
                    }
                }
                Stage::GenQuiet => {
                    self.stage = Stage::Quiet;
                    // Złe bicia zostają na początku listy, ciche ruchy za nimi.
                    buf.list.truncate(self.bad_len);
                    self.idx = self.bad_len;
                    if !skip_quiets {
                        generate(pos, GenType::Quiet, &mut buf.list);
                        let side = pos.side_to_move().idx();
                        let ct = hist.cont_tables(self.cont);
                        self.score_from(buf, self.bad_len, |m| {
                            hist.quiet_full_fast(side, pos, m, ct)
                        });
                    }
                }
                Stage::Quiet => {
                    if skip_quiets {
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    match self.pick_best(buf) {
                        Some(m) if m == self.tt_move || self.killers.contains(&m) => {}
                        Some(m) => {
                            return Some(Picked {
                                mv: m,
                                quiet: true,
                                good_see: false,
                            });
                        }
                        None => self.stage = Stage::BadNoisy,
                    }
                }
                Stage::BadNoisy => {
                    if self.bad_idx < self.bad_len {
                        let m = buf.list.as_slice()[self.bad_idx];
                        self.bad_idx += 1;
                        return Some(Picked {
                            mv: m,
                            quiet: false,
                            good_see: false,
                        });
                    }
                    self.stage = Stage::Done;
                }
                Stage::EvTtMove => {
                    self.stage = Stage::EvGen;
                    let m = self.tt_move;
                    return Some(Picked {
                        mv: m,
                        quiet: is_quiet(pos, m),
                        good_see: false,
                    });
                }
                Stage::EvGen => {
                    buf.list.clear();
                    generate(pos, GenType::Evasions, &mut buf.list);
                    let side = pos.side_to_move().idx();
                    let ct = hist.cont_tables(self.cont);
                    self.score_from(buf, 0, |m| {
                        if is_quiet(pos, m) {
                            hist.quiet_full_fast(side, pos, m, ct)
                        } else {
                            1 << 20 | noisy_score(pos, m)
                        }
                    });
                    self.idx = 0;
                    self.stage = Stage::Evasions;
                }
                Stage::Evasions => match self.pick_best(buf) {
                    Some(m) if m == self.tt_move => {}
                    Some(m) => {
                        return Some(Picked {
                            mv: m,
                            quiet: is_quiet(pos, m),
                            good_see: false,
                        });
                    }
                    None => self.stage = Stage::Done,
                },
                Stage::QsTtMove => {
                    self.stage = Stage::QsGen;
                    let m = self.tt_move;
                    return Some(Picked {
                        mv: m,
                        quiet: is_quiet(pos, m),
                        good_see: false,
                    });
                }
                Stage::QsGen => {
                    buf.list.clear();
                    generate(pos, GenType::Noisy, &mut buf.list);
                    self.score_from(buf, 0, |m| noisy_key(pos, hist, m));
                    self.idx = 0;
                    self.stage = Stage::QsNoisy;
                }
                Stage::QsNoisy => match self.pick_best(buf) {
                    Some(m) if m == self.tt_move => {}
                    Some(m) => {
                        return Some(Picked {
                            mv: m,
                            quiet: false,
                            good_see: false,
                        });
                    }
                    None => self.stage = Stage::Done,
                },
                Stage::Done => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_from_picker(pos: &Position, tt: Move, killers: [Move; 2]) -> Vec<u16> {
        let hist = Histories::default();
        let mut buf = MoveBuf::new();
        let mut mp = MovePicker::new(pos, tt, killers);
        let mut v = Vec::new();
        while let Some(m) = mp.next(pos, &hist, &mut buf, false) {
            v.push(m.0);
        }
        v
    }

    #[test]
    fn picker_yields_each_pseudo_legal_move_exactly_once() {
        let fens = [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut all = MoveList::new();
            let gt = if pos.in_check() {
                GenType::Evasions
            } else {
                GenType::All
            };
            generate(&pos, gt, &mut all);
            let mut expected: Vec<u16> = all.iter().map(|m| m.0).collect();
            expected.sort_unstable();
            // Różne ruchy z TT i killery (także nielegalne i powtórzone).
            let tts = [
                Move::NONE,
                all.as_slice()[0],
                all.as_slice()[all.len() - 1],
                Move(0x0FFF),
            ];
            for &tt in &tts {
                for killers in [
                    [Move::NONE; 2],
                    [all.as_slice()[1], all.as_slice()[all.len() / 2]],
                    [tt, Move(0x0ABC)],
                ] {
                    let mut got = all_from_picker(&pos, tt, killers);
                    got.sort_unstable();
                    assert_eq!(got, expected, "{fen} tt={tt:?} killers={killers:?}");
                }
            }
        }
    }

    #[test]
    fn tt_move_comes_first_and_good_capture_before_quiet() {
        let pos = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K2R w K - 0 1").unwrap();
        let tt = pos.parse_uci_move("h1h7").unwrap();
        let v = all_from_picker(&pos, tt, [Move::NONE; 2]);
        assert_eq!(v[0], tt.0);
        assert_eq!(Move(v[1]), pos.parse_uci_move("e4d5").unwrap());
    }

    #[test]
    fn history_gravity_stays_bounded() {
        let pos = Position::startpos();
        let m = pos.parse_uci_move("e2e4").unwrap();
        let mut h = Histories::default();
        for _ in 0..10_000 {
            h.update_quiet(&pos, m, 5000);
        }
        assert!(h.quiet(&pos, m) <= MAX_HISTORY);
        for _ in 0..10_000 {
            h.update_quiet(&pos, m, -5000);
        }
        assert!(h.quiet(&pos, m) >= -MAX_HISTORY);
    }

    #[test]
    fn movebuf_reuse_across_searches_yields_identical_order() {
        let fens = [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",
        ];
        let mut hist = Histories::default();
        let mut shared_buf = MoveBuf::new();
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut all = MoveList::new();
            let gt = if pos.in_check() {
                GenType::Evasions
            } else {
                GenType::All
            };
            generate(&pos, gt, &mut all);
            for (i, &m) in all.iter().enumerate() {
                hist.update_quiet(&pos, m, ((i as i32 * 37) % 500) - 200);
            }
            let killers = [all.as_slice()[0], all.as_slice()[all.len() / 2]];
            let tt = all.as_slice()[all.len() - 1];

            let mut fresh_buf = MoveBuf::new();
            let mut mp_fresh = MovePicker::new(&pos, tt, killers);
            let mut expected = Vec::new();
            while let Some(m) = mp_fresh.next(&pos, &hist, &mut fresh_buf, false) {
                expected.push(m);
            }

            let mut mp_reused = MovePicker::new(&pos, tt, killers);
            let mut got = Vec::new();
            while let Some(m) = mp_reused.next(&pos, &hist, &mut shared_buf, false) {
                got.push(m);
            }
            assert_eq!(got, expected, "{fen}");

            if !pos.in_check() {
                let mut mp_skip = MovePicker::new(&pos, Move::NONE, killers);
                while let Some(m) = mp_skip.next(&pos, &hist, &mut shared_buf, true) {
                    assert!(!is_quiet(&pos, m), "skip_quiets wydał cichy ruch {m:?}");
                }
            }
        }
    }

    #[test]
    fn next_picked_metadata_matches_position_predicates() {
        let fens = [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",
        ];
        let hist = Histories::default();
        let mut buf = MoveBuf::new();
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut all = MoveList::new();
            let gt = if pos.in_check() {
                GenType::Evasions
            } else {
                GenType::All
            };
            generate(&pos, gt, &mut all);
            let killers = [all.as_slice()[0], all.as_slice()[all.len() / 2]];
            let tt = all.as_slice()[all.len() - 1];

            let mut mp = MovePicker::new(&pos, tt, killers);
            let mut count_good_see = 0usize;
            while let Some(p) = mp.next_picked(&pos, &hist, &mut buf, false) {
                assert_eq!(p.quiet, is_quiet(&pos, p.mv), "{fen} {:?}", p.mv);
                if p.good_see {
                    assert!(!p.quiet, "good_see na cichym ruchu {:?} w {fen}", p.mv);
                    assert!(pos.see_ge(p.mv, 0), "good_see bez see_ge(0) {:?}", p.mv);
                    count_good_see += 1;
                }
            }

            let mut mp_qs = MovePicker::new_qsearch(&pos, tt);
            while let Some(p) = mp_qs.next_picked(&pos, &hist, &mut buf, false) {
                assert_eq!(p.quiet, is_quiet(&pos, p.mv), "qs {fen} {:?}", p.mv);
                assert!(!p.good_see);
            }

            let _ = count_good_see;
        }
    }

    #[test]
    fn max_i32_slice_matches_scalar() {
        for n in 1..=65 {
            let base: Vec<i32> = (0..n)
                .map(|i| -10_000 + ((i * 7919) % 20_000) as i32)
                .collect();
            let want = *base.iter().max().unwrap();
            assert_eq!(max_i32_slice(&base), want, "n={n}");

            let neg = vec![i32::MIN; n];
            assert_eq!(max_i32_slice(&neg), i32::MIN, "all_min n={n}");

            for pos in [0, n / 2, n - 1] {
                let mut v = vec![i32::MIN; n];
                v[pos] = -42;
                assert_eq!(max_i32_slice(&v), -42, "single n={n} pos={pos}");
            }
        }
    }
}
