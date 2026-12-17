//! Sieć NNUE: format pliku, cechy, stos akumulatorów i inferencja (ścieżka skalarna).
//!
//! Architektura startowa (etap 2c): `(768 → H) ×2 → 1`, SCReLU, perspektywa strony na ruchu
//! i strony przeciwnej, jak przykład `simple` trenera bullet. Cechy są zgodne z
//! `bullet_lib::game::inputs::Chess768`: z perspektywy koloru `P` indeks to
//! `[0, 384][kolor bierki != P] + 64 · typ + pole` (pole odbite pionowo dla czarnych).
//! Docelowa architektura z PLAN.md 3.3 (kubełki króla, warstwy 16 → 32) przyjdzie, gdy
//! będzie dość danych; każda zmiana architektury = nowa `FORMAT_VERSION`.
//!
//! Format pliku (little-endian): `b"PZNN"`, `u32` wersja, `u32` H, `i32` skala, `i32` QA,
//! `i32` QB, `u32` CRC-32 danych, potem dane: `w0` (768 × H `i16`, wagi cechy obok siebie),
//! `b0` (H `i16`), `w1` (2H `i16`: najpierw strona na ruchu), `b1` (`i32`).

use chess::position::castling_targets;
use chess::{Color, Move, MoveKind, Piece, PieceType, Position, Square};

include!(concat!(env!("OUT_DIR"), "/wbudowana.rs"));

/// Wersja formatu pliku sieci: 1 = SCReLU (`w1`: 2H), 2 = Pairwise SCReLU (`w1`: H, H parzyste).
pub const FORMAT_VERSION: u32 = 1;
pub const FORMAT_VERSION_PAIRWISE: u32 = 2;
pub const MAGIC: &[u8; 4] = b"PZNN";
pub const INPUTS: usize = 768;
pub const MAX_HIDDEN: usize = 4096;
const HEADER: usize = 28;

/// Sieć wczytana do pamięci (wagi skwantowane jak w bullecie).
#[derive(Clone, PartialEq, Eq)]
pub struct Network {
    pub hidden: usize,
    pub pairwise: bool,
    pub scale: i32,
    pub qa: i32,
    pub qb: i32,
    pub w0: Vec<i16>,
    pub b0: Vec<i16>,
    pub w1: Vec<i16>,
    pub b1: i32,
}

impl std::fmt::Debug for Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Network(768→{}x2→1{}, skala {}, QA {}, QB {})",
            self.hidden,
            if self.pairwise { " pairwise" } else { "" },
            self.scale,
            self.qa,
            self.qb
        )
    }
}

/// CRC-32 (IEEE), wersja bitowa: liczona raz przy wczytaniu sieci.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn read_i16s(b: &[u8]) -> Vec<i16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect()
}

impl Network {
    /// Rozmiar danych (bez nagłówka) dla danego H i trybu pairwise.
    fn payload_len(hidden: usize, pairwise: bool) -> usize {
        let w1_len = if pairwise { hidden } else { 2 * hidden };
        2 * (INPUTS * hidden + hidden + w1_len) + 4
    }

    /// Wczytuje sieć z bajtów pliku; błąd zamiast paniki przy złym pliku.
    pub fn from_bytes(b: &[u8]) -> Result<Network, String> {
        if b.len() < HEADER || &b[..4] != MAGIC {
            return Err("to nie jest plik sieci PZNN".into());
        }
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let version = u32_at(4);
        if version != FORMAT_VERSION && version != FORMAT_VERSION_PAIRWISE {
            return Err(format!(
                "wersja formatu {version}, obsługiwane {FORMAT_VERSION} lub {FORMAT_VERSION_PAIRWISE}"
            ));
        }
        let pairwise = version == FORMAT_VERSION_PAIRWISE;
        let hidden = u32_at(8) as usize;
        if hidden == 0 || hidden > MAX_HIDDEN || (pairwise && !hidden.is_multiple_of(2)) {
            return Err(format!("zła szerokość warstwy ukrytej {hidden}"));
        }
        let (scale, qa, qb) = (u32_at(12) as i32, u32_at(16) as i32, u32_at(20) as i32);
        if scale <= 0 || qa <= 0 || qb <= 0 {
            return Err(format!(
                "złe stałe kwantyzacji: skala {scale}, QA {qa}, QB {qb}"
            ));
        }
        let data = &b[HEADER..];
        let expected_len = Network::payload_len(hidden, pairwise);
        if data.len() != expected_len {
            return Err(format!(
                "zły rozmiar danych: {} B, oczekiwano {} B",
                data.len(),
                expected_len
            ));
        }
        if crc32(data) != u32_at(24) {
            return Err("suma kontrolna się nie zgadza (uszkodzony plik)".into());
        }
        let w1_bytes = if pairwise { 2 * hidden } else { 4 * hidden };
        let (w0, rest) = data.split_at(2 * INPUTS * hidden);
        let (b0, rest) = rest.split_at(2 * hidden);
        let (w1, rest) = rest.split_at(w1_bytes);
        Ok(Network {
            hidden,
            pairwise,
            scale,
            qa,
            qb,
            w0: read_i16s(w0),
            b0: read_i16s(b0),
            w1: read_i16s(w1),
            b1: i32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]),
        })
    }

    pub fn load(path: &std::path::Path) -> Result<Network, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Network::from_bytes(&b).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Plik w formacie PZNN (konwerter z bulleta i testy).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(Network::payload_len(self.hidden, self.pairwise));
        for v in self.w0.iter().chain(&self.b0).chain(&self.w1) {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(&self.b1.to_le_bytes());
        let mut out = Vec::with_capacity(HEADER + data.len());
        out.extend_from_slice(MAGIC);
        let ver = if self.pairwise {
            FORMAT_VERSION_PAIRWISE
        } else {
            FORMAT_VERSION
        };
        for v in [
            ver,
            self.hidden as u32,
            self.scale as u32,
            self.qa as u32,
            self.qb as u32,
            crc32(&data),
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&data);
        out
    }

    /// Sieć wbudowana przy kompilacji (`POTATOZERO_EVALFILE`), jeśli jest.
    pub fn embedded() -> Option<Result<Network, String>> {
        WBUDOWANA.map(Network::from_bytes)
    }

    /// Czy działa szybka ścieżka wyjścia ([`simd::screlu_dot_small`]): QA ≤ 255
    /// i |w₁| ≤ 127 (tak jest w sieciach z bulleta: wagi obcięte do ±1,98·QB przy QB = 64).
    pub fn small_output_weights(&self) -> bool {
        (0..=255).contains(&self.qa) && self.w1.iter().all(|&w| (-127..=127).contains(&w))
    }

    /// Wyjście sieci w centypionach z perspektywy właściciela `us`.
    pub fn output(&self, us: &[i16], them: &[i16]) -> i32 {
        let sum = if self.pairwise {
            let h2 = self.hidden / 2;
            simd::pairwise_dot(&us[..h2], &us[h2..], &self.w1[..h2], self.qa)
                + simd::pairwise_dot(&them[..h2], &them[h2..], &self.w1[h2..], self.qa)
        } else {
            let h = self.hidden;
            simd::screlu_dot(us, &self.w1[..h], self.qa)
                + simd::screlu_dot(them, &self.w1[h..], self.qa)
        };
        self.finish(sum)
    }

    /// Jak [`Network::output`], ale szybciej; tylko gdy [`Network::small_output_weights`].
    pub fn output_small(&self, us: &[i16], them: &[i16]) -> i32 {
        let sum = if self.pairwise {
            let h2 = self.hidden / 2;
            simd::pairwise_dot_small_pair(
                &us[..h2],
                &us[h2..],
                &self.w1[..h2],
                &them[..h2],
                &them[h2..],
                &self.w1[h2..],
                self.qa,
            )
        } else {
            let h = self.hidden;
            simd::screlu_dot_small_pair(us, &self.w1[..h], them, &self.w1[h..], self.qa)
        };
        self.finish(sum)
    }

    /// Bias, podział przez QA i skalowanie do centypionów.
    fn finish(&self, sum: i64) -> i32 {
        let qa = self.qa;
        let qb = self.qb;
        if qa > 0 && qb > 0 {
            if qa == 255 && qb == 64 {
                let out = sum / 255 + i64::from(self.b1);
                if let Some(num) = out.checked_mul(i64::from(self.scale)) {
                    return (num / (255 * 64)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                        as i32;
                }
            } else {
                let qa64 = i64::from(qa);
                let out = sum / qa64 + i64::from(self.b1);
                if let (Some(num), Some(denom)) = (
                    out.checked_mul(i64::from(self.scale)),
                    qa64.checked_mul(i64::from(qb)),
                ) {
                    return (num / denom).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                }
            }
        }
        self.finish_i128(sum)
    }

    #[cold]
    fn finish_i128(&self, sum: i64) -> i32 {
        let qa = self.qa;
        let out = if qa == 0 {
            i64::from(self.b1)
        } else {
            sum / i64::from(qa) + i64::from(self.b1)
        };
        let denom = i128::from(qa) * i128::from(self.qb);
        let scaled = if denom == 0 {
            0
        } else {
            i128::from(out) * i128::from(self.scale) / denom
        };
        scaled.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    }
}

/// Indeks cechy bierki `p` na polu `sq` z perspektywy koloru `persp`.
#[inline]
pub fn feature(persp: Color, p: Piece, sq: Square) -> usize {
    let rel = if persp == Color::White {
        sq.idx()
    } else {
        sq.idx() ^ 56
    };
    (if p.color == persp { 0 } else { 384 }) + 64 * p.kind.idx() + rel
}

/// Zmiany cech wywołane ruchem: najwyżej 2 dodane i 2 usunięte bierki.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Delta {
    pub add: [Option<(Piece, Square)>; 2],
    pub sub: [Option<(Piece, Square)>; 2],
}

/// Zmiany cech dla ruchu `m` w pozycji `pos` (przed wykonaniem ruchu).
#[inline]
pub fn move_delta(pos: &Position, m: Move) -> Delta {
    let us = pos.side_to_move();
    let from = m.from();
    let to = m.to();
    let moving = pos.piece_on(from).expect("ruch z pustego pola");
    let mut d = Delta::default();
    match m.kind() {
        MoveKind::Castling => {
            let rook = Piece::new(us, PieceType::Rook);
            let (kt, rt) = castling_targets(us, to.file() < from.file());
            d.sub = [Some((moving, from)), Some((rook, to))];
            d.add = [Some((moving, kt)), Some((rook, rt))];
        }
        MoveKind::EnPassant => {
            let cap = Square::new(to.file(), from.rank());
            d.sub = [
                Some((moving, from)),
                Some((Piece::new(!us, PieceType::Pawn), cap)),
            ];
            d.add = [Some((moving, to)), None];
        }
        MoveKind::Promotion => {
            d.sub = [Some((moving, from)), pos.piece_on(to).map(|p| (p, to))];
            d.add = [Some((Piece::new(us, m.promo()), to)), None];
        }
        MoveKind::Normal => {
            d.sub = [Some((moving, from)), pos.piece_on(to).map(|p| (p, to))];
            d.add = [Some((moving, to)), None];
        }
    }
    d
}

/// Stos akumulatorów (po jednym na ply), dla obu perspektyw.
///
/// Leniwy: [`AccStack::apply`] tylko zapamiętuje zmiany ruchu, a akumulator liczy się
/// dopiero przy ocenie ([`AccStack::evaluate`] / [`AccStack::update`]), od najbliższego
/// policzonego ply w górę. Węzły odcięte przed oceną nie płacą za aktualizację.
#[derive(Clone)]
pub struct AccStack {
    hidden: usize,
    data: Vec<i16>,
    /// `pending[p]`: zmiany prowadzące z ply `p - 1` do `p` (pusta = ruch zerowy).
    pending: Vec<Delta>,
    /// Czy akumulator na danym ply jest policzony dla bieżącej linii.
    computed: Vec<bool>,
    /// Sieć (adres), dla której sprawdzono szybką ścieżkę wyjścia, i wynik sprawdzenia.
    small_for: (usize, bool),
}

impl std::fmt::Debug for AccStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AccStack(H {}, {} ply)",
            self.hidden,
            self.data.len() / (2 * self.hidden.max(1))
        )
    }
}

impl AccStack {
    pub fn new(hidden: usize, plies: usize) -> AccStack {
        AccStack {
            hidden,
            data: vec![0; 2 * hidden * plies],
            pending: vec![Delta::default(); plies],
            computed: vec![false; plies],
            small_for: (0, false),
        }
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Czyści cache szybkiej ścieżki wyjścia (np. po podmianie sieci o tym samym `hidden`).
    pub fn invalidate_cache(&mut self) {
        self.small_for = (0, false);
    }

    #[inline]
    fn range(&self, ply: usize, c: Color) -> std::ops::Range<usize> {
        let start = (2 * ply + c.idx()) * self.hidden;
        start..start + self.hidden
    }

    /// Akumulator perspektywy `c` na danym ply (wcześniej [`AccStack::update`]).
    pub fn get(&self, ply: usize, c: Color) -> &[i16] {
        debug_assert!(self.computed[ply], "akumulator na ply {ply} niepoliczony");
        &self.data[self.range(ply, c)]
    }

    /// Dolicza akumulator na `ply` z zapamiętanych zmian.
    pub fn update(&mut self, ply: usize, net: &Network) {
        let mut k = ply;
        while !self.computed[k] {
            assert!(k > 0, "brak policzonego akumulatora u podstawy (refresh)");
            k -= 1;
        }
        for p in k + 1..=ply {
            let d = self.pending[p];
            self.apply_now(p - 1, &d, net);
            self.computed[p] = true;
        }
    }

    /// Liczy akumulator na `ply` od zera.
    pub fn refresh(&mut self, ply: usize, pos: &Position, net: &Network) {
        let adres = net as *const Network as usize;
        self.small_for = (adres, net.small_output_weights());
        let h = self.hidden;
        self.computed[ply] = true;
        for c in Color::ALL {
            let r = self.range(ply, c);
            let acc = &mut self.data[r];
            acc.copy_from_slice(&net.b0);
            let mut occ = pos.occupied();
            while occ != 0 {
                let sq = Square(occ.trailing_zeros() as u8);
                occ &= occ - 1;
                let p = pos.piece_on(sq).expect("zajęte pole");
                let f = feature(c, p, sq) * h;
                for (a, &w) in acc.iter_mut().zip(&net.w0[f..f + h]) {
                    *a = a.wrapping_add(w);
                }
            }
        }
    }

    /// Ruch z `ply` na `ply + 1`: zapamiętuje zmiany (liczone dopiero przy ocenie).
    #[inline]
    pub fn apply(&mut self, ply: usize, delta: &Delta, _net: &Network) {
        self.pending[ply + 1] = *delta;
        self.computed[ply + 1] = false;
    }

    /// Akumulator na `ply + 1` = akumulator na `ply` + zmiany ruchu (jedno przejście po
    /// pamięci na perspektywę: kopia i wszystkie dodane/usunięte cechy naraz).
    fn apply_now(&mut self, ply: usize, delta: &Delta, net: &Network) {
        let h = self.hidden;
        for c in Color::ALL {
            let src = self.range(ply, c).start;
            let dst = self.range(ply + 1, c).start;
            let row = |(p, sq): (Piece, Square)| {
                let f = feature(c, p, sq) * h;
                &net.w0[f..f + h]
            };
            let add: [Option<&[i16]>; 2] = delta.add.map(|x| x.map(row));
            let sub: [Option<&[i16]>; 2] = delta.sub.map(|x| x.map(row));
            // `dst` leży za `src` (kolejne ply), więc da się je rozdzielić.
            let (lo, hi) = self.data.split_at_mut(dst);
            let from = &lo[src..src + h];
            let to = &mut hi[..h];
            match (add, sub) {
                ([Some(a), None], [Some(s), None]) => simd::add1_sub1(to, from, a, s),
                ([Some(a), None], [Some(s1), Some(s2)]) => simd::add1_sub2(to, from, a, s1, s2),
                ([Some(a1), Some(a2)], [Some(s1), Some(s2)]) => {
                    simd::add2_sub2(to, from, a1, a2, s1, s2)
                }
                _ => {
                    to.copy_from_slice(from);
                    for w in add.iter().flatten() {
                        for (x, &v) in to.iter_mut().zip(*w) {
                            *x = x.wrapping_add(v);
                        }
                    }
                    for w in sub.iter().flatten() {
                        for (x, &v) in to.iter_mut().zip(*w) {
                            *x = x.wrapping_sub(v);
                        }
                    }
                }
            }
        }
    }

    /// Ruch zerowy: akumulator bez zmian (pusta lista zmian = kopia).
    #[inline]
    pub fn copy_up(&mut self, ply: usize) {
        self.pending[ply + 1] = Delta::default();
        self.computed[ply + 1] = false;
    }

    /// Ocena w centypionach z perspektywy strony na ruchu `stm` (dolicza akumulator).
    pub fn evaluate(&mut self, ply: usize, stm: Color, net: &Network) -> i32 {
        self.update(ply, net);
        let (us, them) = (self.get(ply, stm), self.get(ply, !stm));
        // Szybka ścieżka tylko dla sieci sprawdzonej przy `refresh` (ten sam adres).
        if self.small_for == (net as *const Network as usize, true) {
            net.output_small(us, them)
        } else {
            net.output(us, them)
        }
    }
}

/// Jądra obliczeń sieci. Pętle są napisane tak, żeby kompilator je zwektoryzował; na x86-64
/// każde jądro ma też wersję skompilowaną z AVX2, wybieraną w czasie działania (działa także
/// w binarce budowanej bez `target-cpu=native`). Wyniki są bitowo identyczne z prostą
/// arytmetyką: akumulator liczony modulo 2^16 (`wrapping`), iloczyn y²·w zawsze mieści się
/// w i32 (y ≤ QA ≤ 255: 65025 · 32768 < 2^31), suma w i64.
///
/// `unsafe` tylko przy wywołaniu wersji AVX2 po sprawdzeniu procesora; test
/// `simd_matches_plain_path` porównuje ją ze ścieżką bez `unsafe`.
#[allow(unsafe_code)]
pub mod simd {
    #[inline(always)]
    fn screlu_dot_impl(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        if !(0..=255).contains(&qa) {
            // Poza zakresem, dla którego iloczyn mieści się w i32: wolno, ale dokładnie.
            return acc
                .iter()
                .zip(w)
                .map(|(&x, &w)| {
                    let y = i64::from(x).clamp(0, i64::from(qa.max(0)));
                    y * y * i64::from(w)
                })
                .sum();
        }
        let mut sum: i64 = 0;
        for (&x, &w) in acc.iter().zip(w) {
            let y = i32::from(x).clamp(0, qa);
            sum += i64::from(y * y * i32::from(w));
        }
        sum
    }

    /// Wersja dla |w| ≤ 127, QA ≤ 255: y·(y·w), gdzie y·w mieści się w i16. Sumy
    /// częściowe w i32 przenoszone do i64 co [`BLOK`] elementów.
    #[inline(always)]
    fn screlu_dot_small_impl(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        let qa = qa.clamp(0, 255) as i16;
        let mut sum: i64 = 0;
        for (a, w) in acc.chunks(BLOK).zip(w.chunks(BLOK)) {
            let mut part: i32 = 0;
            for (&x, &w) in a.iter().zip(w) {
                let y = x.clamp(0, qa);
                part += i32::from(y) * i32::from(y.wrapping_mul(w));
            }
            sum += i64::from(part);
        }
        sum
    }

    /// Wersja pairwise: Σ clamp(a_i, 0, QA) · clamp(b_i, 0, QA) · w_i.
    #[inline(always)]
    fn pairwise_dot_impl(a: &[i16], b: &[i16], w: &[i16], qa: i32) -> i64 {
        let qa = i64::from(qa.max(0));
        a.iter()
            .zip(b)
            .zip(w)
            .map(|((&x, &y), &w)| {
                let cx = i64::from(x).clamp(0, qa);
                let cy = i64::from(y).clamp(0, qa);
                cx * cy * i64::from(w)
            })
            .sum()
    }

    /// Wersja pairwise dla |w| ≤ 127, QA ≤ 255.
    #[inline(always)]
    fn pairwise_dot_small_impl(a: &[i16], b: &[i16], w: &[i16], qa: i32) -> i64 {
        let qa = qa.clamp(0, 255) as i16;
        let mut sum: i64 = 0;
        for ((ca, cb), cw) in a.chunks(BLOK).zip(b.chunks(BLOK)).zip(w.chunks(BLOK)) {
            let mut part: i32 = 0;
            for ((&x, &y), &w) in ca.iter().zip(cb).zip(cw) {
                let cx = x.clamp(0, qa);
                let cy = y.clamp(0, qa);
                part += i32::from(cx) * i32::from(cy.wrapping_mul(w));
            }
            sum += i64::from(part);
        }
        sum
    }

    /// Długość bloku sumy w i32: 64 · 255 · 32385 < 2^31 (także w każdym torze AVX2).
    const BLOK: usize = 64;

    #[inline(always)]
    fn add1_sub1_impl(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16]) {
        let n = to.len();
        let (from, a, s) = (&from[..n], &a[..n], &s[..n]);
        for i in 0..n {
            to[i] = from[i].wrapping_add(a[i]).wrapping_sub(s[i]);
        }
    }

    #[inline(always)]
    fn add1_sub2_impl(to: &mut [i16], from: &[i16], a: &[i16], s1: &[i16], s2: &[i16]) {
        let n = to.len();
        let (from, a, s1, s2) = (&from[..n], &a[..n], &s1[..n], &s2[..n]);
        for i in 0..n {
            to[i] = from[i]
                .wrapping_add(a[i])
                .wrapping_sub(s1[i])
                .wrapping_sub(s2[i]);
        }
    }

    #[inline(always)]
    fn add2_sub2_impl(
        to: &mut [i16],
        from: &[i16],
        a1: &[i16],
        a2: &[i16],
        s1: &[i16],
        s2: &[i16],
    ) {
        let n = to.len();
        let (from, a1, a2, s1, s2) = (&from[..n], &a1[..n], &a2[..n], &s1[..n], &s2[..n]);
        for i in 0..n {
            to[i] = from[i]
                .wrapping_add(a1[i])
                .wrapping_add(a2[i])
                .wrapping_sub(s1[i])
                .wrapping_sub(s2[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod avx2 {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn screlu_madd_step(
            pa: *const i16,
            pw: *const i16,
            offset: usize,
            zero: __m256i,
            gora: __m256i,
        ) -> __m256i {
            // SAFETY: wywołujący gwarantuje `offset + 16 <= n`.
            let x = unsafe { _mm256_loadu_si256(pa.add(offset).cast()) };
            let v = unsafe { _mm256_loadu_si256(pw.add(offset).cast()) };
            let y = _mm256_min_epi16(_mm256_max_epi16(x, zero), gora);
            let t = _mm256_mullo_epi16(y, v);
            _mm256_madd_epi16(y, t)
        }

        /// `screlu_dot_small_impl` instrukcjami AVX2: 2× rozwinięcie, sumowanie poziome w `i64`.
        #[target_feature(enable = "avx2")]
        unsafe fn screlu_dot_small_inner(acc: &[i16], w: &[i16], qa: i32) -> i64 {
            let n = acc.len().min(w.len());
            let wektory = n / 16;
            let (pa, pw) = (acc.as_ptr(), w.as_ptr());
            let zero = _mm256_setzero_si256();
            let gora = _mm256_set1_epi16(qa.clamp(0, 255) as i16);
            let mut vsum = _mm256_setzero_si256();
            let mut i = 0;
            while i < wektory {
                // Maksymalnie 64 wektory (32 pary) na blok: |tor| <= 64·2·255·32385 < 2^30 < i32::MAX.
                let koniec = (i + 64).min(wektory);
                let mut part0 = _mm256_setzero_si256();
                let mut part1 = _mm256_setzero_si256();
                while i + 1 < koniec {
                    // SAFETY: (i + 1) * 16 + 16 <= wektory * 16 <= n.
                    let m0 = unsafe { screlu_madd_step(pa, pw, i * 16, zero, gora) };
                    let m1 = unsafe { screlu_madd_step(pa, pw, (i + 1) * 16, zero, gora) };
                    part0 = _mm256_add_epi32(part0, m0);
                    part1 = _mm256_add_epi32(part1, m1);
                    i += 2;
                }
                if i < koniec {
                    // SAFETY: i * 16 + 16 <= wektory * 16 <= n.
                    part0 = _mm256_add_epi32(part0, unsafe {
                        screlu_madd_step(pa, pw, i * 16, zero, gora)
                    });
                    i += 1;
                }
                let part = _mm256_add_epi32(part0, part1);
                let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(part));
                let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(part));
                vsum = _mm256_add_epi64(vsum, _mm256_add_epi64(lo, hi));
            }
            let mut tory = [0i64; 4];
            // SAFETY: zapis 32 bajtów do tablicy 4 × i64.
            unsafe { _mm256_storeu_si256(tory.as_mut_ptr().cast(), vsum) };
            let sum = tory[0] + tory[1] + tory[2] + tory[3];
            let reszta = wektory * 16;
            sum + super::screlu_dot_small_impl(&acc[reszta..n], &w[reszta..n], qa)
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn screlu_dot_small(acc: &[i16], w: &[i16], qa: i32) -> i64 {
            // SAFETY: funkcja ma aktywne AVX2.
            unsafe { screlu_dot_small_inner(acc, w, qa) }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn screlu_dot_small_pair(
            us: &[i16],
            w_us: &[i16],
            them: &[i16],
            w_them: &[i16],
            qa: i32,
        ) -> i64 {
            // SAFETY: funkcja ma aktywne AVX2.
            unsafe {
                screlu_dot_small_inner(us, w_us, qa) + screlu_dot_small_inner(them, w_them, qa)
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn screlu_dot(acc: &[i16], w: &[i16], qa: i32) -> i64 {
            super::screlu_dot_impl(acc, w, qa)
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn pairwise_madd_step(
            pa: *const i16,
            pb: *const i16,
            pw: *const i16,
            offset: usize,
            zero: __m256i,
            gora: __m256i,
        ) -> __m256i {
            // SAFETY: wywołujący gwarantuje `offset + 16 <= n`.
            let xa = unsafe { _mm256_loadu_si256(pa.add(offset).cast()) };
            let xb = unsafe { _mm256_loadu_si256(pb.add(offset).cast()) };
            let v = unsafe { _mm256_loadu_si256(pw.add(offset).cast()) };
            let ya = _mm256_min_epi16(_mm256_max_epi16(xa, zero), gora);
            let yb = _mm256_min_epi16(_mm256_max_epi16(xb, zero), gora);
            let t = _mm256_mullo_epi16(yb, v);
            _mm256_madd_epi16(ya, t)
        }

        #[target_feature(enable = "avx2")]
        unsafe fn pairwise_dot_small_inner(a: &[i16], b: &[i16], w: &[i16], qa: i32) -> i64 {
            let n = a.len().min(b.len()).min(w.len());
            let wektory = n / 16;
            let (pa, pb, pw) = (a.as_ptr(), b.as_ptr(), w.as_ptr());
            let zero = _mm256_setzero_si256();
            let gora = _mm256_set1_epi16(qa.clamp(0, 255) as i16);
            let mut vsum = _mm256_setzero_si256();
            let mut i = 0;
            while i < wektory {
                let koniec = (i + 64).min(wektory);
                let mut part0 = _mm256_setzero_si256();
                let mut part1 = _mm256_setzero_si256();
                while i + 1 < koniec {
                    let m0 = unsafe { pairwise_madd_step(pa, pb, pw, i * 16, zero, gora) };
                    let m1 = unsafe { pairwise_madd_step(pa, pb, pw, (i + 1) * 16, zero, gora) };
                    part0 = _mm256_add_epi32(part0, m0);
                    part1 = _mm256_add_epi32(part1, m1);
                    i += 2;
                }
                if i < koniec {
                    part0 = _mm256_add_epi32(part0, unsafe {
                        pairwise_madd_step(pa, pb, pw, i * 16, zero, gora)
                    });
                    i += 1;
                }
                let part = _mm256_add_epi32(part0, part1);
                let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(part));
                let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(part));
                vsum = _mm256_add_epi64(vsum, _mm256_add_epi64(lo, hi));
            }
            let mut tory = [0i64; 4];
            unsafe { _mm256_storeu_si256(tory.as_mut_ptr().cast(), vsum) };
            let sum = tory[0] + tory[1] + tory[2] + tory[3];
            let reszta = wektory * 16;
            sum + super::pairwise_dot_small_impl(&a[reszta..n], &b[reszta..n], &w[reszta..n], qa)
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn pairwise_dot_small_pair(
            us_a: &[i16],
            us_b: &[i16],
            w_us: &[i16],
            them_a: &[i16],
            them_b: &[i16],
            w_them: &[i16],
            qa: i32,
        ) -> i64 {
            unsafe {
                pairwise_dot_small_inner(us_a, us_b, w_us, qa)
                    + pairwise_dot_small_inner(them_a, them_b, w_them, qa)
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn add1_sub1(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16]) {
            let n = to.len().min(from.len()).min(a.len()).min(s.len());
            let (pt, pf, pa, ps) = (to.as_mut_ptr(), from.as_ptr(), a.as_ptr(), s.as_ptr());
            let mut i = 0;
            while i + 64 <= n {
                for k in 0..4 {
                    let off = i + k * 16;
                    // SAFETY: off + 16 <= n, `to` nie zachodzi na slice'y wejściowe.
                    unsafe {
                        let vf = _mm256_loadu_si256(pf.add(off).cast());
                        let va = _mm256_loadu_si256(pa.add(off).cast());
                        let vs = _mm256_loadu_si256(ps.add(off).cast());
                        let vr = _mm256_sub_epi16(_mm256_add_epi16(vf, va), vs);
                        _mm256_storeu_si256(pt.add(off).cast(), vr);
                    }
                }
                i += 64;
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let vf = _mm256_loadu_si256(pf.add(i).cast());
                    let va = _mm256_loadu_si256(pa.add(i).cast());
                    let vs = _mm256_loadu_si256(ps.add(i).cast());
                    let vr = _mm256_sub_epi16(_mm256_add_epi16(vf, va), vs);
                    _mm256_storeu_si256(pt.add(i).cast(), vr);
                }
                i += 16;
            }
            if i < n {
                super::add1_sub1_impl(&mut to[i..n], &from[i..n], &a[i..n], &s[i..n]);
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn add1_sub2(to: &mut [i16], from: &[i16], a: &[i16], s1: &[i16], s2: &[i16]) {
            let n = to
                .len()
                .min(from.len())
                .min(a.len())
                .min(s1.len())
                .min(s2.len());
            let (pt, pf, pa, ps1, ps2) = (
                to.as_mut_ptr(),
                from.as_ptr(),
                a.as_ptr(),
                s1.as_ptr(),
                s2.as_ptr(),
            );
            let mut i = 0;
            while i + 64 <= n {
                for k in 0..4 {
                    let off = i + k * 16;
                    // SAFETY: off + 16 <= n, `to` nie zachodzi na slice'y wejściowe.
                    unsafe {
                        let vf = _mm256_loadu_si256(pf.add(off).cast());
                        let va = _mm256_loadu_si256(pa.add(off).cast());
                        let vs1 = _mm256_loadu_si256(ps1.add(off).cast());
                        let vs2 = _mm256_loadu_si256(ps2.add(off).cast());
                        let vr =
                            _mm256_sub_epi16(_mm256_add_epi16(vf, va), _mm256_add_epi16(vs1, vs2));
                        _mm256_storeu_si256(pt.add(off).cast(), vr);
                    }
                }
                i += 64;
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let vf = _mm256_loadu_si256(pf.add(i).cast());
                    let va = _mm256_loadu_si256(pa.add(i).cast());
                    let vs1 = _mm256_loadu_si256(ps1.add(i).cast());
                    let vs2 = _mm256_loadu_si256(ps2.add(i).cast());
                    let vr = _mm256_sub_epi16(_mm256_add_epi16(vf, va), _mm256_add_epi16(vs1, vs2));
                    _mm256_storeu_si256(pt.add(i).cast(), vr);
                }
                i += 16;
            }
            if i < n {
                super::add1_sub2_impl(&mut to[i..n], &from[i..n], &a[i..n], &s1[i..n], &s2[i..n]);
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn add2_sub2(
            to: &mut [i16],
            from: &[i16],
            a1: &[i16],
            a2: &[i16],
            s1: &[i16],
            s2: &[i16],
        ) {
            let n = to
                .len()
                .min(from.len())
                .min(a1.len())
                .min(a2.len())
                .min(s1.len())
                .min(s2.len());
            let (pt, pf, pa1, pa2, ps1, ps2) = (
                to.as_mut_ptr(),
                from.as_ptr(),
                a1.as_ptr(),
                a2.as_ptr(),
                s1.as_ptr(),
                s2.as_ptr(),
            );
            let mut i = 0;
            while i + 64 <= n {
                for k in 0..4 {
                    let off = i + k * 16;
                    // SAFETY: off + 16 <= n, `to` nie zachodzi na slice'y wejściowe.
                    unsafe {
                        let vf = _mm256_loadu_si256(pf.add(off).cast());
                        let va1 = _mm256_loadu_si256(pa1.add(off).cast());
                        let va2 = _mm256_loadu_si256(pa2.add(off).cast());
                        let vs1 = _mm256_loadu_si256(ps1.add(off).cast());
                        let vs2 = _mm256_loadu_si256(ps2.add(off).cast());
                        let sum_a = _mm256_add_epi16(vf, _mm256_add_epi16(va1, va2));
                        let sum_s = _mm256_add_epi16(vs1, vs2);
                        let vr = _mm256_sub_epi16(sum_a, sum_s);
                        _mm256_storeu_si256(pt.add(off).cast(), vr);
                    }
                }
                i += 64;
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let vf = _mm256_loadu_si256(pf.add(i).cast());
                    let va1 = _mm256_loadu_si256(pa1.add(i).cast());
                    let va2 = _mm256_loadu_si256(pa2.add(i).cast());
                    let vs1 = _mm256_loadu_si256(ps1.add(i).cast());
                    let vs2 = _mm256_loadu_si256(ps2.add(i).cast());
                    let sum_a = _mm256_add_epi16(vf, _mm256_add_epi16(va1, va2));
                    let sum_s = _mm256_add_epi16(vs1, vs2);
                    let vr = _mm256_sub_epi16(sum_a, sum_s);
                    _mm256_storeu_si256(pt.add(i).cast(), vr);
                }
                i += 16;
            }
            if i < n {
                super::add2_sub2_impl(
                    &mut to[i..n],
                    &from[i..n],
                    &a1[i..n],
                    &a2[i..n],
                    &s1[i..n],
                    &s2[i..n],
                );
            }
        }
    }

    /// Czy używać wersji AVX2 (sprawdzane raz; `POTATOZERO_BEZ_SIMD=1` wyłącza, do testów).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn avx2() -> bool {
        use std::sync::atomic::{AtomicU8, Ordering};
        static STAN: AtomicU8 = AtomicU8::new(0);
        match STAN.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let tak = std::is_x86_feature_detected!("avx2")
                    && std::env::var_os("POTATOZERO_BEZ_SIMD").is_none();
                STAN.store(if tak { 1 } else { 2 }, Ordering::Relaxed);
                tak
            }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    pub fn avx2() -> bool {
        false
    }

    /// Σ SCReLU(acc)·w = Σ clamp(x, 0, QA)²·w.
    #[inline]
    pub fn screlu_dot(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2 (sprawdzone w `avx2()`).
            return unsafe { avx2::screlu_dot(acc, w, qa) };
        }
        screlu_dot_impl(acc, w, qa)
    }

    /// Σ SCReLU(acc)·w dla |w| ≤ 127 i QA ≤ 255 (szybciej niż [`screlu_dot`], ten sam wynik).
    #[inline]
    pub fn screlu_dot_small(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        debug_assert!(w.iter().all(|&w| (-127..=127).contains(&w)) && (0..=255).contains(&qa));
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2 (sprawdzone w `avx2()`).
            return unsafe { avx2::screlu_dot_small(acc, w, qa) };
        }
        screlu_dot_small_impl(acc, w, qa)
    }

    /// Para akumulatorów `us`/`them` liczona w jednym wywołaniu SIMD.
    #[inline]
    pub fn screlu_dot_small_pair(
        us: &[i16],
        w_us: &[i16],
        them: &[i16],
        w_them: &[i16],
        qa: i32,
    ) -> i64 {
        debug_assert!(
            w_us.iter().all(|&w| (-127..=127).contains(&w))
                && w_them.iter().all(|&w| (-127..=127).contains(&w))
                && (0..=255).contains(&qa)
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2 (sprawdzone w `avx2()`).
            return unsafe { avx2::screlu_dot_small_pair(us, w_us, them, w_them, qa) };
        }
        screlu_dot_small_impl(us, w_us, qa) + screlu_dot_small_impl(them, w_them, qa)
    }

    /// Σ clamp(a_i, 0, QA) · clamp(b_i, 0, QA) · w_i.
    #[inline]
    pub fn pairwise_dot(a: &[i16], b: &[i16], w: &[i16], qa: i32) -> i64 {
        pairwise_dot_impl(a, b, w, qa)
    }

    /// Para akumulatorów pairwise dla |w| ≤ 127 i QA ≤ 255.
    #[inline]
    pub fn pairwise_dot_small_pair(
        us_a: &[i16],
        us_b: &[i16],
        w_us: &[i16],
        them_a: &[i16],
        them_b: &[i16],
        w_them: &[i16],
        qa: i32,
    ) -> i64 {
        debug_assert!(
            w_us.iter().all(|&w| (-127..=127).contains(&w))
                && w_them.iter().all(|&w| (-127..=127).contains(&w))
                && (0..=255).contains(&qa)
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            return unsafe {
                avx2::pairwise_dot_small_pair(us_a, us_b, w_us, them_a, them_b, w_them, qa)
            };
        }
        pairwise_dot_small_impl(us_a, us_b, w_us, qa)
            + pairwise_dot_small_impl(them_a, them_b, w_them, qa)
    }

    /// `to = from + a - s` (modulo 2^16).
    #[inline]
    pub fn add1_sub1(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: jak wyżej.
            return unsafe { avx2::add1_sub1(to, from, a, s) };
        }
        add1_sub1_impl(to, from, a, s)
    }

    /// `to = from + a - s1 - s2` (bicie).
    #[inline]
    pub fn add1_sub2(to: &mut [i16], from: &[i16], a: &[i16], s1: &[i16], s2: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: jak wyżej.
            return unsafe { avx2::add1_sub2(to, from, a, s1, s2) };
        }
        add1_sub2_impl(to, from, a, s1, s2)
    }

    /// `to = from + a1 + a2 - s1 - s2` (roszada).
    #[inline]
    pub fn add2_sub2(to: &mut [i16], from: &[i16], a1: &[i16], a2: &[i16], s1: &[i16], s2: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: jak wyżej.
            return unsafe { avx2::add2_sub2(to, from, a1, a2, s1, s2) };
        }
        add2_sub2_impl(to, from, a1, a2, s1, s2)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn data(n: usize, seed: u64) -> Vec<i16> {
            let mut x = seed | 1;
            (0..n)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    // Także skrajne wartości: przepełnienia modulo 2^16 i obcinanie SCReLU.
                    match i % 7 {
                        0 => i16::MAX,
                        1 => i16::MIN,
                        _ => x as i16,
                    }
                })
                .collect()
        }

        #[test]
        fn simd_matches_plain_path() {
            for n in [
                1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256, 264, 512, 1024,
            ] {
                let v: Vec<Vec<i16>> = (0..6)
                    .map(|k| data(n, 11 + k as u64 * 31 + n as u64))
                    .collect();
                for qa in [0, 1, 181, 255] {
                    assert_eq!(
                        screlu_dot(&v[0], &v[1], qa),
                        screlu_dot_impl(&v[0], &v[1], qa)
                    );
                }
                let (mut x, mut y) = (vec![0; n], vec![0; n]);
                add1_sub1(&mut x, &v[0], &v[1], &v[2]);
                add1_sub1_impl(&mut y, &v[0], &v[1], &v[2]);
                assert_eq!(x, y, "add1_sub1 n={n}");
                add1_sub2(&mut x, &v[0], &v[1], &v[2], &v[3]);
                add1_sub2_impl(&mut y, &v[0], &v[1], &v[2], &v[3]);
                assert_eq!(x, y, "add1_sub2 n={n}");
                add2_sub2(&mut x, &v[0], &v[1], &v[2], &v[3], &v[4]);
                add2_sub2_impl(&mut y, &v[0], &v[1], &v[2], &v[3], &v[4]);
                assert_eq!(x, y, "add2_sub2 n={n}");
            }
        }

        #[test]
        fn small_path_matches_exact_path() {
            for n in [
                1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 200, 256, 512, 1024, 2048,
            ] {
                let a = data(n, 3 + n as u64);
                let b = data(n, 19 + n as u64);
                let w: Vec<i16> = data(n, 77 + n as u64)
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| match i % 5 {
                        0 => 127,
                        1 => -127,
                        _ => x % 128,
                    })
                    .collect();
                let w2: Vec<i16> = data(n, 99 + n as u64)
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| match i % 5 {
                        0 => -127,
                        1 => 127,
                        _ => x % 128,
                    })
                    .collect();
                for qa in [0, 1, 200, 255] {
                    let want = screlu_dot_impl(&a, &w, qa);
                    assert_eq!(screlu_dot_small(&a, &w, qa), want, "n {n} qa {qa}");
                    assert_eq!(screlu_dot_small_impl(&a, &w, qa), want, "n {n} qa {qa}");
                    let want_pair = want + screlu_dot_impl(&b, &w2, qa);
                    assert_eq!(
                        screlu_dot_small_pair(&a, &w, &b, &w2, qa),
                        want_pair,
                        "pair n {n} qa {qa}"
                    );
                }
                // Najgorszy przypadek przepełnienia: wszystko na maksimum.
                let (a, w) = (vec![i16::MAX; n], vec![-127i16; n]);
                assert_eq!(screlu_dot_small(&a, &w, 255), screlu_dot_impl(&a, &w, 255));
                assert_eq!(
                    screlu_dot_small_pair(&a, &w, &a, &w, 255),
                    2 * screlu_dot_impl(&a, &w, 255)
                );
            }
        }

        #[test]
        fn finish_fast_paths_match_i128_reference() {
            for (scale, qa, qb, b1) in [
                (400, 255, 64, 17),
                (400, 255, 64, -500),
                (400, 181, 64, 0),
                (600, 128, 32, 1024),
                (i32::MAX, i32::MAX, 1, i32::MAX),
                (400, 0, 64, 12),
                (400, 255, 0, 12),
            ] {
                let net = super::super::Network {
                    hidden: 1,
                    pairwise: false,
                    scale,
                    qa,
                    qb,
                    w0: vec![0; super::super::INPUTS],
                    b0: vec![0],
                    w1: vec![0, 0],
                    b1,
                };
                for sum in [
                    0i64,
                    1,
                    -1,
                    255,
                    -255,
                    1_000_000,
                    -1_000_000,
                    100_000_000_000,
                    -100_000_000_000,
                    i64::MAX / 4,
                    i64::MIN / 4,
                ] {
                    assert_eq!(
                        net.finish(sum),
                        net.finish_i128(sum),
                        "scale={scale} qa={qa} qb={qb} b1={b1} sum={sum}"
                    );
                }
            }
        }

        #[test]
        fn screlu_dot_matches_i64_reference() {
            let (a, w) = (data(512, 5), data(512, 9));
            for qa in [0, 255, 1000] {
                let want: i64 = a
                    .iter()
                    .zip(&w)
                    .map(|(&x, &w)| {
                        let y = i64::from(x).clamp(0, i64::from(qa));
                        y * y * i64::from(w)
                    })
                    .sum();
                assert_eq!(screlu_dot(&a, &w, qa), want);
            }
        }

        #[test]
        fn pairwise_dot_small_pair_matches_reference() {
            let (ua, ub, wu) = (data(133, 3), data(133, 5), data(133, 7));
            let (ta, tb, wt) = (data(133, 11), data(133, 13), data(133, 17));
            let wu: Vec<i16> = wu.into_iter().map(|v| v.clamp(-127, 127)).collect();
            let wt: Vec<i16> = wt.into_iter().map(|v| v.clamp(-127, 127)).collect();
            assert_eq!(
                pairwise_dot_small_pair(&ua, &ub, &wu, &ta, &tb, &wt, 255),
                pairwise_dot(&ua, &ub, &wu, 255) + pairwise_dot(&ta, &tb, &wt, 255)
            );
        }
    }
}

/// Deterministyczna sieć z pseudolosowymi wagami (testy zgodności, bez pliku).
pub fn random_network(hidden: usize, seed: u64) -> Network {
    let mut s = seed | 1;
    let mut next = |range: i16| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % (2 * range as u64 + 1)) as i16 - range
    };
    Network {
        hidden,
        pairwise: false,
        scale: 400,
        qa: 255,
        qb: 64,
        w0: (0..INPUTS * hidden).map(|_| next(60)).collect(),
        b0: (0..hidden).map(|_| next(60)).collect(),
        w1: (0..2 * hidden).map(|_| next(100)).collect(),
        b1: i32::from(next(1000)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_round_trip_and_corruption() {
        let net = random_network(16, 7);
        let bytes = net.to_bytes();
        assert_eq!(Network::from_bytes(&bytes).unwrap(), net);
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(Network::from_bytes(&bad).unwrap_err().contains("suma"));
        assert!(Network::from_bytes(&bytes[..bytes.len() - 2]).is_err());
        assert!(Network::from_bytes(b"XXXX").is_err());
        let mut v2 = bytes;
        v2[4] = 9;
        assert!(Network::from_bytes(&v2).unwrap_err().contains("wersja"));
    }

    #[test]
    fn features_match_bullet_chess768() {
        // Biały pion e2 z perspektywy białych: 0 + 0 + 12; z perspektywy czarnych: 384 + 0 + (12 ^ 56).
        let p = Piece::new(Color::White, PieceType::Pawn);
        let e2 = Square::new(4, 1);
        assert_eq!(feature(Color::White, p, e2), 12);
        assert_eq!(feature(Color::Black, p, e2), 384 + 52);
        let k = Piece::new(Color::Black, PieceType::King);
        let e8 = Square::new(4, 7);
        assert_eq!(feature(Color::Black, k, e8), 5 * 64 + 4);
        assert_eq!(feature(Color::White, k, e8), 384 + 5 * 64 + 60);
    }

    #[test]
    fn incremental_matches_refresh_in_random_games() {
        let net = random_network(32, 11);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let fens = [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        ];
        let mut checked = 0;
        for fen in fens {
            for _ in 0..40 {
                let mut pos = Position::from_fen(fen).unwrap();
                let mut acc = AccStack::new(net.hidden, 202);
                let mut fresh = AccStack::new(net.hidden, 1);
                acc.refresh(0, &pos, &net);
                for ply in 0..200 {
                    let moves = chess::generate_legal(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let m = moves.as_slice()[(rng % moves.len() as u64) as usize];
                    let d = move_delta(&pos, m);
                    acc.apply(ply, &d, &net);
                    pos.do_move(m);
                    // Leniwie: sprawdzane co kilka ply, więc liczy się łańcuch zmian.
                    if !rng.is_multiple_of(4) {
                        continue;
                    }
                    fresh.refresh(0, &pos, &net);
                    acc.update(ply + 1, &net);
                    for c in Color::ALL {
                        assert_eq!(
                            acc.get(ply + 1, c),
                            fresh.get(0, c),
                            "{} po {m:?}",
                            pos.to_fen()
                        );
                    }
                    assert_eq!(
                        acc.evaluate(ply + 1, pos.side_to_move(), &net),
                        fresh.evaluate(0, pos.side_to_move(), &net)
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 2_500, "za mało sprawdzonych ruchów: {checked}");
    }

    #[test]
    fn evaluation_is_colour_symmetric() {
        let net = random_network(32, 3);
        for fen in [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let flipped = pos.flipped();
            let mut a = AccStack::new(net.hidden, 1);
            let mut b = AccStack::new(net.hidden, 1);
            a.refresh(0, &pos, &net);
            b.refresh(0, &flipped, &net);
            assert_eq!(
                a.evaluate(0, pos.side_to_move(), &net),
                b.evaluate(0, flipped.side_to_move(), &net)
            );
        }
    }
}
