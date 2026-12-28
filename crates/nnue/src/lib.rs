//! Sieć NNUE: format pliku, cechy, stos akumulatorów i inferencja (ścieżka skalarna).
//!
//! # Obsługiwane architektury i formaty PZNN
//!
//! Nagłówek pliku ma zawsze 28 bajtów (little-endian): `b"PZNN"`, `u32` wersja, `u32` H,
//! `i32` skala, `i32` QA, `i32` QB, `u32` CRC-32 danych (payloadu). Dalej payload bez
//! paddingu. Obsługiwane wersje:
//!
//! - **v1** (`FORMAT_VERSION = 1`): `(768 → H)×2 → 1`, SCReLU. Payload: `w0` (768×H `i16`,
//!   wiersze cech: `w0[f*H + h]`), `b0` (H `i16`), `w1` (2H `i16`: najpierw strona na ruchu),
//!   `b1` (`i32`).
//! - **v2** (`FORMAT_VERSION_PAIRWISE = 2`): jak v1, ale pairwise: `w1` (H `i16`, H parzyste),
//!   połowa `w1[..H/2]` dla strony na ruchu, `w1[H/2..]` dla przeciwnej. Ewaluacja v1/v2
//!   pozostała bitowo identyczna z poprzednią wersją.
//! - **v3** (`FORMAT_VERSION_V3 = 3`, PLAN.md 3.3 / klasa Halogen 16):
//!   `8 kubełków króla × 768 cech (ChessBucketsMirrored) → L0 H ×2 perspektywy,
//!   pairwise CReLU (H/2 iloczynów na perspektywę, konkatenacja daje H) → L1 16 SCReLU
//!   → L2 32 SCReLU → L3 8 kubełków wyjściowych (materiał) → 1 wartość`.
//!   Stałe architektury: `INPUT_BUCKETS = 8`, `L1 = 16`, `L2 = 32`, `OUTPUT_BUCKETS = 8`;
//!   H musi być dodatnie i parzyste.
//!
//! Payload v3 (kolejność little-endian, bez paddingu):
//! `w0` (8×768×H `i16`: najpierw kubełek, potem wiersz cechy, w wierszu H wag),
//! `b0` (H `i16`), `w1` (H×16 `i16`, wiersz wejścia: `w1[i*16 + o]`), `b1` (16 `i32`),
//! `w2` (16×32 `i16`, `w2[i*32 + o]`), `b2` (32 `i32`),
//! `w3` (32×8 `i16`, `w3[i*8 + k]`), `b3` (8 `i32`).
//! Układ `w0` jest dokładnie układem `new_affine("l0", 768*8, H)` z bulleta (wagi
//! kolumnowe macierzy `(H, 768*8)`), a `w1/w2/w3` są w układzie wierszy wejściowych
//! (kolumnowym bulleta, bez `transpose()`), tzn. ostatni wymiar to wyjście.
//!
//! - **v4** (`FORMAT_VERSION_V4 = 4`):
//!   `8 kubełków króla × 768 cech (ChessBucketsMirrored, z faktoryzerem l0f w treningu)
//!   → L0 H ×2 perspektywy, pairwise CReLU → 8 kubełków wyjściowych (MaterialCount::<8>)
//!   → 1 wartość` (bez warstw L1/L2).
//!   Payload v4 (little-endian, bez paddingu):
//!   `w0` (8×768×H `i16`, układ kubełkowy jak w v3), `b0` (H `i16`),
//!   `w1` (8×H `i16`: kubełek `k` to blok `w1[k*H..(k+1)*H]`, `[..H/2]` dla strony na ruchu,
//!   `[H/2..H]` dla przeciwnej), `b1` (8 `i32`, jednostka `QA*QB`).
//!   H musi być dodatnie i parzyste (`2..=MAX_HIDDEN`).
//!
//! - **v5** (`FORMAT_VERSION_V5 = 5`):
//!   `768 cech (Chess768, bez kubełków króla) → L0 H ×2 perspektywy, pairwise CReLU
//!   → 8 kubełków wyjściowych (MaterialCount::<8>) → 1 wartość`.
//!   Zachowuje mały rozmiar `w0` jak w v2 (1,57 MB przy `H=1024`), zero kosztu `FinnyTable`
//!   i pełną prędkość v2 przy jednoczesnym zysku z 8 niezależnych wyjść materiałowych.
//!   Payload v5 (little-endian, bez paddingu):
//!   `w0` (768×H `i16`), `b0` (H `i16`), `w1` (8×H `i16`), `b1` (8 `i32`, jednostka `QA*QB`).
//!   H musi być dodatnie i parzyste (`2..=MAX_HIDDEN`).
//!
//! # Cechy i kubełki (bullet `ChessBucketsMirrored`)
//!
//! `Chess768` z perspektywy `P` (jak `bullet_lib::game::inputs::Chess768`): pole względne
//! `rel = sq` dla białych, `sq ^ 56` dla czarnych; indeks
//! `feature(P,p,sq) = [0,384][p.kolor != P] + 64*typ + rel`.
//! `ChessBucketsMirrored::new(layout32)` rozszerza 32-elementowy układ do 64 pól:
//! `buckets64[idx] = layout32[(idx/8)*4 + min(idx%8, 7-idx%8)]` (lustro poziome
//! `[0,1,2,3,3,2,1,0]`). Indeks cechy v3 to:
//! `bucket = buckets64[rel_sq(P, ksq_P)]`,
//! `flip = 7` gdy `file(rel_sq(P,ksq_P)) > 3`, inaczej `0`,
//! `feature_v3 = bucket*768 + (feature(P,p,sq) ^ flip)`.
//! `ksq_P` to pole króla perspektywy `P`; `rel_sq` odbija pionowo czarne (jak w Chess768),
//! a `flip` odbija poziomo pliki (XOR 7 na niskich 3 bitach indeksu) po stronie króla.
//! Nasz stały `BUCKET_LAYOUT` (32 wpisy, wartości 0..7, wiersze od 1. linii perspektywy):
//! `[0,1,2,3, 4,4,5,5, 6,6,6,6, 7,7,7,7, 7,7,7,7, 7,7,7,7, 7,7,7,7, 7,7,7,7]`.
//!
//! Kubełek wyjściowy v3 jest zgodny z bullet `MaterialCount::<8>`:
//! `divisor = 32.div_ceil(8) = 4`, `bucket = (occupied.count_ones() - 2) / 4`, u nas
//! bezpiecznie `min(7, piece_count.saturating_sub(2) / 4)` (dla pozycji legalnych, ≥2 bierek,
//! formuły są identyczne; 32 bierki dają kubełek 7).
//!
//! # Kwantyzacja i arytmetyka v3
//!
//! Domyślnie `QA = 255`, `QB = 64`, `scale = 400`. Wagi L0 i `b0` są skwantowane przez QA,
//! wagi warstw ukrytych/wyjścia przez QB, a ich biasy przez `QA*QB`. Oznaczmy
//! `S = QA*QB`. Akumulator L0 (i16, modulo 2^16) ma jednostkę QA.
//! Obliczenia v3 (wszystko całkowite, i64 z i128 w finalnym skalowaniu):
//! 1. `p_stm[j] = clamp(us[j],0,QA) * clamp(us[j+H/2],0,QA)` dla `j < H/2`,
//!    `p_ntm[j] = clamp(them[j],0,QA) * clamp(them[j+H/2],0,QA)`;
//!    wektor wejścia L1 to `[p_stm, p_ntm]` (jednostka QA²).
//! 2. L1: `d = Σ p[i]*w1[i,o]` (jednostka QA²·QB), `z1 = d/QA + b1[o]` (jednostka S,
//!    dzielenie obcina ku zeru), `a1[o] = clamp(z1,0,S)² / S` (SCReLU, jednostka S).
//! 3. L2: `d = Σ a1[i]*w2[i,o]` (jednostka S·QB), `z2 = d/QB + b2[o]` (jednostka S),
//!    `a2[o] = clamp(z2,0,S)² / S` (SCReLU, jednostka S).
//! 4. L3: `d = Σ a2[i]*w3[i,k]` dla kubełka materiałowego `k`,
//!    `z3 = d/QB + b3[k]` (jednostka S).
//! 5. Wyjście w centypionach: `z3 * scale / (QA*QB)` (z fallbackiem i128 i nasyceniem do
//!    i32), analogicznie do `finish` v1/v2. Wszystkie sumy mieszczą się w i64 dla stałych
//!    z walidowanego zakresu (`QA,QB <= 4096`), a finalne mnożenie przez skalę ma ścieżkę
//!    i128.
//!
//! Kamienie milowe `AccStack`: `refresh` liczy oba akumulatory od zera; `apply` tylko
//! zapisuje deltę (leniwie); `update/evaluate` doliczają od najbliższego policzonego ply.
//! Dla v3 stos prowadzi lekki stan planszy na ply (tylko wtedy, gdy sieć jest v3) i tabelę
//! Finny'ego (cache per perspektywa × 16 stref = 8 kubełków × 2 strony lustra, z odciskiem
//! planszy). Zmiana kubełka/lustra króla przelicza akumulator danej perspektywy z tej
//! planszy (z użyciem cache przy trafieniu), a zmiana w obrębie strefy idzie szybką
//! ścieżką add/sub. Dzięki temu `update` daje wynik bitowo równy świeżemu `refresh`.

pub mod params;

use chess::position::castling_targets;
use chess::{Color, Move, MoveKind, Piece, PieceType, Position, Square};

include!(concat!(env!("OUT_DIR"), "/wbudowana.rs"));

/// Wersja formatu pliku sieci: 1 = SCReLU (`w1`: 2H), 2 = Pairwise SCReLU (`w1`: H, H parzyste).
pub const FORMAT_VERSION: u32 = 1;
pub const FORMAT_VERSION_PAIRWISE: u32 = 2;
pub const FORMAT_VERSION_V3: u32 = 3;
pub const FORMAT_VERSION_V4: u32 = 4;
pub const FORMAT_VERSION_V5: u32 = 5;
pub const MAGIC: &[u8; 4] = b"PZNN";
pub const INPUTS: usize = 768;
pub const MAX_HIDDEN: usize = 4096;
const HEADER: usize = 28;

/// Stałe architektury v3 (PLAN.md 3.3).
pub const INPUT_BUCKETS: usize = 8;
pub const L1: usize = 16;
pub const L2: usize = 32;
pub const OUTPUT_BUCKETS: usize = 8;

/// Układ 32 półplansz kubełków króla v3 (wiersze od 1. linii perspektywy, pliki 0..3).
/// Lustro poziome wypełnia pliki 4..7 (jak `bullet_lib::game::inputs::ChessBucketsMirrored`).
#[rustfmt::skip]
pub const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];

/// Górne bezpieczne ograniczenie stałych kwantyzacji v3 (aby iloczyny mieściły się w i64).
const MAX_Q_V3: i32 = 4096;
/// Największe `|w|` warstw `w2/w3` na szybkiej ścieżce v3 (przy `QB = 64` to ±16.0;
/// trener obcina te wagi do ±8). Granica redukcji i32 przy aktywacjach `<= 32385`:
/// L2 `16·32385·1024 = 530_595_840`, L3 (blok 32) `32·32385·1024 = 1_061_191_680`,
/// a `dot/QB + b` z `|b| <= 1e9` mieści się w i32 — wszystko `< i32::MAX`.
const V3_MAX_W23: i16 = 1024;

/// Wagi warstw ukrytych v3 w wewnętrznym układzie wyjściowym (każdy neuron wyjściowy
/// ma ciągły wiersz wag wejściowych — wygodny dla SIMD). Na zewnątrz (`from_bytes`,
/// `to_bytes`, `from_v3_weights`) obowiązuje układ wierszy wejściowych z opisu modułu.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct V3Weights {
    w1: Vec<i16>,
    b1: [i32; L1],
    w2: Vec<i16>,
    b2: [i32; L2],
    w3: Vec<i16>,
    b3: [i32; OUTPUT_BUCKETS],
    /// Spakowany `w1` (i8, bo `small_weights` ∈ ±127) dla szybkiej ścieżki AVX2:
    /// `[persp][blok 8 wyjść][chunk j][k][16 lane]`. Pochodna `w1` (nie serializowana),
    /// pusta gdy `!small_weights` lub `half < 16`.
    w1_fast: Vec<i8>,
    /// Korekta do sztuczki z przesunięciem `p' = p - 32768` w spakowanym jądrze L1:
    /// `32768 * Σ_i w1[o*h + i]` dla każdego wyjścia `o` (pochodna `w1`, nie serializowana).
    w1_corr: [i64; L1],
    /// Wszystkie biasy `b1/b2/b3` w `±1e9` (pozwala liczyć `z` w `i32` na ścieżce szybkiej;
    /// pochodna biasów, nie serializowana).
    small_biases: bool,
    /// Wagi `w1` w `-127..=127` (pakowane do i8), a `w2/w3` w `±V3_MAX_W23` (liczone raz
    /// przy budowie; nie jest serializowane — wynika wprost z wag).
    small_weights: bool,
}

/// Układa wiersze `w1` (wyjściowe: `w1[o*h + i]`) w strumień dla AVX2:
/// `((persp * 2 + block) * chunks + chunk) * 128 + k * 16 + lane`, gdzie perspektywa
/// `0/1` wybiera pierwszą/drugą połowę wejść, `block` wybiera 8 wyjść (`0..8` / `8..16`),
/// a `chunk` obejmuje 16 kolejnych wejść (`half/16` pełnych chunków; ogon czyta `w1`).
/// Korekta `32768 * Σ_i w1[o*h + i]` dla spakowanego jądra L1 (zob. `w1_corr`).
fn v3_w1_corr(w1_out: &[i16], hidden: usize) -> [i64; L1] {
    debug_assert_eq!(w1_out.len(), L1 * hidden);
    std::array::from_fn(|o| {
        let row = &w1_out[o * hidden..(o + 1) * hidden];
        32768 * row.iter().map(|&w| i64::from(w)).sum::<i64>()
    })
}

fn pack_v3_w1(w1_out: &[i16], hidden: usize) -> Vec<i8> {
    let half = hidden / 2;
    let chunks = half / 16;
    if chunks == 0 {
        return Vec::new();
    }
    debug_assert_eq!(w1_out.len(), L1 * hidden);
    let mut packed = vec![0i8; 4 * chunks * 128];
    for persp in 0..2 {
        for block in 0..2 {
            for c in 0..chunks {
                for k in 0..8 {
                    let o = block * 8 + k;
                    let src = o * hidden + persp * half + c * 16;
                    let dst = ((persp * 2 + block) * chunks + c) * 128 + k * 16;
                    for lane in 0..16 {
                        let w = w1_out[src + lane];
                        debug_assert!((-127..=127).contains(&w));
                        packed[dst + lane] = w as i8;
                    }
                }
            }
        }
    }
    packed
}

/// Wagi wyjściowe v4: 8 niezależnych wektorów `w1` (po `H` wag `i16` na kubełek materiałowy)
/// i 8 biasów `b1` (`i32` w jednostkach `QA*QB`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct V4Weights {
    pub w1: Vec<i16>,
    pub b1: [i32; OUTPUT_BUCKETS],
}

/// Wektor `i16` wyrównany do 64 B (wiersze `w0` mają rozmiar `H * 2` B; wyrównanie
/// usuwa dzielone ładowania 32 B z wierszy `w0` w jądrze AVX2).
pub struct AlignedI16 {
    ptr: std::ptr::NonNull<i16>,
    len: usize,
}

// SAFETY: bufor jest niezmienny po utworzeniu, dostęp tylko przez `&[i16]`.
#[allow(unsafe_code)]
unsafe impl Send for AlignedI16 {}
#[allow(unsafe_code)]
unsafe impl Sync for AlignedI16 {}

impl AlignedI16 {
    /// Kopiuje `src` do bufora wyrównanego do 64 B.
    #[allow(unsafe_code)]
    pub fn from_slice(src: &[i16]) -> Self {
        if src.is_empty() {
            return Self {
                ptr: std::ptr::NonNull::dangling(),
                len: 0,
            };
        }
        let layout = std::alloc::Layout::from_size_align(src.len() * 2, 64).expect("layout w0");
        // SAFETY: layout ma niezerowy rozmiar; wskaźnik sprawdzany na null.
        let p = unsafe { std::alloc::alloc(layout) } as *mut i16;
        assert!(!p.is_null(), "brak pamięci na w0");
        // SAFETY: `p` wskazuje `src.len()` elementów `i16`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p, src.len()) };
        Self {
            ptr: std::ptr::NonNull::new(p).expect("niepusty w0"),
            len: src.len(),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[i16] {
        // SAFETY: `ptr` wskazuje `len` zainicjalizowanych elementów `i16`.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.ptr.as_ptr(), self.len)
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const i16 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for AlignedI16 {
    fn default() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling(),
            len: 0,
        }
    }
}

impl Drop for AlignedI16 {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if self.len != 0 {
            let layout = std::alloc::Layout::from_size_align(self.len * 2, 64).expect("layout w0");
            // SAFETY: bufor zaalokowany w `from_slice` z tym samym layoutem.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), layout) };
        }
    }
}

impl Clone for AlignedI16 {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl PartialEq for AlignedI16 {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedI16 {}

impl std::fmt::Debug for AlignedI16 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl std::ops::Deref for AlignedI16 {
    type Target = [i16];

    fn deref(&self) -> &[i16] {
        self.as_slice()
    }
}

impl std::ops::Index<std::ops::Range<usize>> for AlignedI16 {
    type Output = [i16];

    fn index(&self, index: std::ops::Range<usize>) -> &[i16] {
        &self.as_slice()[index]
    }
}

impl std::ops::Index<std::ops::RangeTo<usize>> for AlignedI16 {
    type Output = [i16];

    fn index(&self, index: std::ops::RangeTo<usize>) -> &[i16] {
        &self.as_slice()[index]
    }
}

impl std::ops::Index<std::ops::RangeFrom<usize>> for AlignedI16 {
    type Output = [i16];

    fn index(&self, index: std::ops::RangeFrom<usize>) -> &[i16] {
        &self.as_slice()[index]
    }
}

impl std::ops::Index<usize> for AlignedI16 {
    type Output = i16;

    fn index(&self, index: usize) -> &i16 {
        &self.as_slice()[index]
    }
}

impl<'a> IntoIterator for &'a AlignedI16 {
    type Item = &'a i16;
    type IntoIter = std::slice::Iter<'a, i16>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl From<Vec<i16>> for AlignedI16 {
    fn from(v: Vec<i16>) -> Self {
        Self::from_slice(&v)
    }
}

/// Sieć wczytana do pamięci (wagi skwantowane jak w bullecie).
#[derive(Clone, PartialEq, Eq)]
pub struct Network {
    pub hidden: usize,
    pub pairwise: bool,
    pub scale: i32,
    pub qa: i32,
    pub qb: i32,
    pub w0: AlignedI16,
    pub b0: Vec<i16>,
    pub w1: Vec<i16>,
    pub b1: i32,
    pub v3: Option<Box<V3Weights>>,
    pub v4: Option<Box<V4Weights>>,
}

impl std::fmt::Debug for Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.v3.is_some() {
            return write!(
                f,
                "Network(v3 8x768→{}x2→pairwise→16→32→8, skala {}, QA {}, QB {})",
                self.hidden, self.scale, self.qa, self.qb
            );
        }
        if self.v4.is_some() {
            if self.has_king_buckets() {
                return write!(
                    f,
                    "Network(v4 8x768→{}x2→pairwise→8, skala {}, QA {}, QB {})",
                    self.hidden, self.scale, self.qa, self.qb
                );
            }
            return write!(
                f,
                "Network(v5 768→{}x2→pairwise→8, skala {}, QA {}, QB {})",
                self.hidden, self.scale, self.qa, self.qb
            );
        }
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

fn read_i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn validate_v3_constants(scale: i32, qa: i32, qb: i32) -> Result<(), String> {
    if scale <= 0 || qa <= 0 || qb <= 0 {
        return Err(format!(
            "złe stałe kwantyzacji v3: skala {scale}, QA {qa}, QB {qb}"
        ));
    }
    if qa > MAX_Q_V3 || qb > MAX_Q_V3 {
        return Err(format!(
            "poza zakresem v3: QA {qa}, QB {qb} (maks. {MAX_Q_V3})"
        ));
    }
    Ok(())
}

fn validate_v3_hidden(hidden: usize) -> Result<(), String> {
    if hidden == 0 || hidden > MAX_HIDDEN || !hidden.is_multiple_of(2) {
        return Err(format!("zła szerokość ukryta v3 (parzysta): {hidden}"));
    }
    Ok(())
}

impl V3Weights {
    /// Buduje wewnętrzny (wyjściowy) układ wag z payloadu (wiersze wejściowe).
    fn from_payload(
        hidden: usize,
        w1: &[i16],
        b1: &[i32],
        w2: &[i16],
        b2: &[i32],
        w3: &[i16],
        b3: &[i32],
    ) -> V3Weights {
        let mut w1_out = vec![0i16; L1 * hidden];
        for i in 0..hidden {
            for o in 0..L1 {
                w1_out[o * hidden + i] = w1[i * L1 + o];
            }
        }
        let mut w2_out = vec![0i16; L2 * L1];
        for i in 0..L1 {
            for o in 0..L2 {
                w2_out[o * L1 + i] = w2[i * L2 + o];
            }
        }
        let mut w3_out = vec![0i16; OUTPUT_BUCKETS * L2];
        for i in 0..L2 {
            for k in 0..OUTPUT_BUCKETS {
                w3_out[k * L2 + i] = w3[i * OUTPUT_BUCKETS + k];
            }
        }
        let mut b1_arr = [0i32; L1];
        b1_arr.copy_from_slice(b1);
        let mut b2_arr = [0i32; L2];
        b2_arr.copy_from_slice(b2);
        let mut b3_arr = [0i32; OUTPUT_BUCKETS];
        b3_arr.copy_from_slice(b3);
        let small_weights = w1.iter().all(|&w| (-127..=127).contains(&w))
            && w2
                .iter()
                .chain(w3)
                .all(|&w| (-V3_MAX_W23..=V3_MAX_W23).contains(&w));
        let w1_fast = if small_weights {
            pack_v3_w1(&w1_out, hidden)
        } else {
            Vec::new()
        };
        let w1_corr = v3_w1_corr(&w1_out, hidden);
        let small_biases = b1_arr
            .iter()
            .chain(b2_arr.iter())
            .chain(b3_arr.iter())
            .all(|&b| (-1_000_000_000..=1_000_000_000).contains(&b));
        V3Weights {
            w1: w1_out,
            b1: b1_arr,
            w2: w2_out,
            b2: b2_arr,
            w3: w3_out,
            b3: b3_arr,
            w1_fast,
            w1_corr,
            small_biases,
            small_weights,
        }
    }
}

impl Network {
    /// Rozmiar danych (bez nagłówka) dla danego H i trybu pairwise (v1/v2).
    fn payload_len(hidden: usize, pairwise: bool) -> usize {
        let w1_len = if pairwise { hidden } else { 2 * hidden };
        2 * (INPUTS * hidden + hidden + w1_len) + 4
    }

    /// Rozmiar payloadu v3 (bez nagłówka).
    fn v3_payload_len(hidden: usize) -> usize {
        let i16_len =
            INPUT_BUCKETS * INPUTS * hidden + hidden + L1 * hidden + L2 * L1 + OUTPUT_BUCKETS * L2;
        let i32_len = L1 + L2 + OUTPUT_BUCKETS;
        2 * i16_len + 4 * i32_len
    }

    /// Rozmiar payloadu v4 (bez nagłówka).
    fn v4_payload_len(hidden: usize) -> usize {
        let i16_len = INPUT_BUCKETS * INPUTS * hidden + hidden + OUTPUT_BUCKETS * hidden;
        2 * i16_len + 4 * OUTPUT_BUCKETS
    }

    /// Rozmiar payloadu v5 (bez nagłówka, bez kubełków króla).
    fn v5_payload_len(hidden: usize) -> usize {
        let i16_len = INPUTS * hidden + hidden + OUTPUT_BUCKETS * hidden;
        2 * i16_len + 4 * OUTPUT_BUCKETS
    }

    /// Czy sieć używa kubełków króla (`ChessBucketsMirrored`) i tabeli Finny'ego (v3/v4).
    #[inline]
    pub fn has_king_buckets(&self) -> bool {
        self.v3.is_some()
            || (self.v4.is_some() && self.w0.len() == INPUT_BUCKETS * INPUTS * self.hidden)
    }

    /// Czy sieć używa kubełków materiałowych wyjścia (`MaterialCount::<8>`: v3/v4/v5).
    #[inline]
    pub fn has_output_buckets(&self) -> bool {
        self.v3.is_some() || self.v4.is_some()
    }

    /// Wczytuje sieć z bajtów pliku; błąd zamiast paniki przy złym pliku.
    pub fn from_bytes(b: &[u8]) -> Result<Network, String> {
        // Search parameters stored after the net (`params`) are not part of it.
        let (b, _) = params::split(b);
        if b.len() < HEADER || &b[..4] != MAGIC {
            return Err("to nie jest plik sieci PZNN".into());
        }
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let version = u32_at(4);
        let (scale, qa, qb) = (u32_at(12) as i32, u32_at(16) as i32, u32_at(20) as i32);
        let data = &b[HEADER..];
        let crc = u32_at(24);
        match version {
            FORMAT_VERSION | FORMAT_VERSION_PAIRWISE => {
                let pairwise = version == FORMAT_VERSION_PAIRWISE;
                let hidden = u32_at(8) as usize;
                if hidden == 0 || hidden > MAX_HIDDEN || (pairwise && !hidden.is_multiple_of(2)) {
                    return Err(format!("zła szerokość warstwy ukrytej {hidden}"));
                }
                if scale <= 0 || qa <= 0 || qb <= 0 {
                    return Err(format!(
                        "złe stałe kwantyzacji: skala {scale}, QA {qa}, QB {qb}"
                    ));
                }
                let expected_len = Network::payload_len(hidden, pairwise);
                if data.len() != expected_len {
                    return Err(format!(
                        "zły rozmiar danych: {} B, oczekiwano {} B",
                        data.len(),
                        expected_len
                    ));
                }
                if crc32(data) != crc {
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
                    w0: read_i16s(w0).into(),
                    b0: read_i16s(b0),
                    w1: read_i16s(w1),
                    b1: i32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]),
                    v3: None,
                    v4: None,
                })
            }
            FORMAT_VERSION_V3 => {
                let hidden = u32_at(8) as usize;
                validate_v3_hidden(hidden)?;
                validate_v3_constants(scale, qa, qb)?;
                let expected_len = Network::v3_payload_len(hidden);
                if data.len() != expected_len {
                    return Err(format!(
                        "zły rozmiar danych v3: {} B, oczekiwano {} B",
                        data.len(),
                        expected_len
                    ));
                }
                if crc32(data) != crc {
                    return Err("suma kontrolna się nie zgadza (uszkodzony plik)".into());
                }
                let w0_bytes = 2 * INPUT_BUCKETS * INPUTS * hidden;
                let b0_bytes = 2 * hidden;
                let w1_bytes = 2 * L1 * hidden;
                let b1_bytes = 4 * L1;
                let w2_bytes = 2 * L2 * L1;
                let b2_bytes = 4 * L2;
                let w3_bytes = 2 * OUTPUT_BUCKETS * L2;
                let b3_bytes = 4 * OUTPUT_BUCKETS;
                let (w0b, rest) = data.split_at(w0_bytes);
                let (b0b, rest) = rest.split_at(b0_bytes);
                let (w1b, rest) = rest.split_at(w1_bytes);
                let (b1b, rest) = rest.split_at(b1_bytes);
                let (w2b, rest) = rest.split_at(w2_bytes);
                let (b2b, rest) = rest.split_at(b2_bytes);
                let (w3b, rest) = rest.split_at(w3_bytes);
                let (b3b, _) = rest.split_at(b3_bytes);
                let w0 = read_i16s(w0b);
                let b0 = read_i16s(b0b);
                let w1 = read_i16s(w1b);
                let b1 = read_i32s(b1b);
                let w2 = read_i16s(w2b);
                let b2 = read_i32s(b2b);
                let w3 = read_i16s(w3b);
                let b3 = read_i32s(b3b);
                let v3 = V3Weights::from_payload(hidden, &w1, &b1, &w2, &b2, &w3, &b3);
                Ok(Network {
                    hidden,
                    pairwise: true,
                    scale,
                    qa,
                    qb,
                    w0: w0.into(),
                    b0,
                    w1: Vec::new(),
                    b1: 0,
                    v3: Some(Box::new(v3)),
                    v4: None,
                })
            }
            FORMAT_VERSION_V4 => {
                let hidden = u32_at(8) as usize;
                validate_v3_hidden(hidden)?;
                if scale <= 0 || qa <= 0 || qb <= 0 {
                    return Err(format!(
                        "złe stałe kwantyzacji v4: skala {scale}, QA {qa}, QB {qb}"
                    ));
                }
                let expected_len = Network::v4_payload_len(hidden);
                if data.len() != expected_len {
                    return Err(format!(
                        "zły rozmiar danych v4: {} B, oczekiwano {} B",
                        data.len(),
                        expected_len
                    ));
                }
                if crc32(data) != crc {
                    return Err("suma kontrolna się nie zgadza (uszkodzony plik)".into());
                }
                let w0_bytes = 2 * INPUT_BUCKETS * INPUTS * hidden;
                let b0_bytes = 2 * hidden;
                let w1_bytes = 2 * OUTPUT_BUCKETS * hidden;
                let b1_bytes = 4 * OUTPUT_BUCKETS;
                let (w0b, rest) = data.split_at(w0_bytes);
                let (b0b, rest) = rest.split_at(b0_bytes);
                let (w1b, rest) = rest.split_at(w1_bytes);
                let (b1b, _) = rest.split_at(b1_bytes);
                let mut b1_arr = [0i32; OUTPUT_BUCKETS];
                b1_arr.copy_from_slice(&read_i32s(b1b));
                Ok(Network {
                    hidden,
                    pairwise: true,
                    scale,
                    qa,
                    qb,
                    w0: read_i16s(w0b).into(),
                    b0: read_i16s(b0b),
                    w1: Vec::new(),
                    b1: 0,
                    v3: None,
                    v4: Some(Box::new(V4Weights {
                        w1: read_i16s(w1b),
                        b1: b1_arr,
                    })),
                })
            }
            FORMAT_VERSION_V5 => {
                let hidden = u32_at(8) as usize;
                validate_v3_hidden(hidden)?;
                if scale <= 0 || qa <= 0 || qb <= 0 {
                    return Err(format!(
                        "złe stałe kwantyzacji v5: skala {scale}, QA {qa}, QB {qb}"
                    ));
                }
                let expected_len = Network::v5_payload_len(hidden);
                if data.len() != expected_len {
                    return Err(format!(
                        "zły rozmiar danych v5: {} B, oczekiwano {} B",
                        data.len(),
                        expected_len
                    ));
                }
                if crc32(data) != crc {
                    return Err("suma kontrolna się nie zgadza (uszkodzony plik)".into());
                }
                let w0_bytes = 2 * INPUTS * hidden;
                let b0_bytes = 2 * hidden;
                let w1_bytes = 2 * OUTPUT_BUCKETS * hidden;
                let b1_bytes = 4 * OUTPUT_BUCKETS;
                let (w0b, rest) = data.split_at(w0_bytes);
                let (b0b, rest) = rest.split_at(b0_bytes);
                let (w1b, rest) = rest.split_at(w1_bytes);
                let (b1b, _) = rest.split_at(b1_bytes);
                let mut b1_arr = [0i32; OUTPUT_BUCKETS];
                b1_arr.copy_from_slice(&read_i32s(b1b));
                Ok(Network {
                    hidden,
                    pairwise: true,
                    scale,
                    qa,
                    qb,
                    w0: read_i16s(w0b).into(),
                    b0: read_i16s(b0b),
                    w1: Vec::new(),
                    b1: 0,
                    v3: None,
                    v4: Some(Box::new(V4Weights {
                        w1: read_i16s(w1b),
                        b1: b1_arr,
                    })),
                })
            }
            _ => Err(format!(
                "wersja formatu {version}, obsługiwane {FORMAT_VERSION}, {FORMAT_VERSION_PAIRWISE}, {FORMAT_VERSION_V3}, {FORMAT_VERSION_V4} lub {FORMAT_VERSION_V5}"
            )),
        }
    }

    /// Buduje sieć v3 z płaskich plastrów wag w kolejności payloadu PZNN
    /// (wiersze wejściowe; patrz opis modułu). Stałe: skala 400, QA 255, QB 64.
    #[allow(clippy::too_many_arguments)]
    pub fn v3(
        hidden: usize,
        w0: &[i16],
        b0: &[i16],
        w1: &[i16],
        b1: &[i32],
        w2: &[i16],
        b2: &[i32],
        w3: &[i16],
        b3: &[i32],
    ) -> Result<Network, String> {
        Network::from_v3_weights(hidden, 400, 255, 64, w0, b0, w1, b1, w2, b2, w3, b3)
    }

    /// Buduje sieć v3 z plastrów skwantowanych wag (kolejność = payload PZNN).
    /// Długości: `w0 = 8*768*H`, `b0 = H`, `w1 = H*16`, `b1 = 16`, `w2 = 16*32`,
    /// `b2 = 32`, `w3 = 32*8`, `b3 = 8`; H parzyste.
    #[allow(clippy::too_many_arguments)]
    pub fn from_v3_weights(
        hidden: usize,
        scale: i32,
        qa: i32,
        qb: i32,
        w0: &[i16],
        b0: &[i16],
        w1: &[i16],
        b1: &[i32],
        w2: &[i16],
        b2: &[i32],
        w3: &[i16],
        b3: &[i32],
    ) -> Result<Network, String> {
        validate_v3_hidden(hidden)?;
        validate_v3_constants(scale, qa, qb)?;
        let check = |name: &str, got: usize, want: usize| {
            if got != want {
                Err(format!("zła długość {name} v3: {got}, oczekiwano {want}"))
            } else {
                Ok(())
            }
        };
        check("w0", w0.len(), INPUT_BUCKETS * INPUTS * hidden)?;
        check("b0", b0.len(), hidden)?;
        check("w1", w1.len(), hidden * L1)?;
        check("b1", b1.len(), L1)?;
        check("w2", w2.len(), L1 * L2)?;
        check("b2", b2.len(), L2)?;
        check("w3", w3.len(), L2 * OUTPUT_BUCKETS)?;
        check("b3", b3.len(), OUTPUT_BUCKETS)?;
        let v3 = V3Weights::from_payload(hidden, w1, b1, w2, b2, w3, b3);
        Ok(Network {
            hidden,
            pairwise: true,
            scale,
            qa,
            qb,
            w0: AlignedI16::from_slice(w0),
            b0: b0.to_vec(),
            w1: Vec::new(),
            b1: 0,
            v3: Some(Box::new(v3)),
            v4: None,
        })
    }

    /// Buduje sieć v4 (kubełki króla + pairwise + kubełki wyjściowe) ze stałymi
    /// skala 400, QA 255, QB 64.
    pub fn v4(
        hidden: usize,
        w0: &[i16],
        b0: &[i16],
        w1: &[i16],
        b1: &[i32],
    ) -> Result<Network, String> {
        Network::from_v4_weights(hidden, 400, 255, 64, w0, b0, w1, b1)
    }

    /// Buduje sieć v4 z plastrów skwantowanych wag (kolejność = payload PZNN v4).
    /// Długości: `w0 = 8*768*H`, `b0 = H`, `w1 = 8*H`, `b1 = 8`; H parzyste.
    #[allow(clippy::too_many_arguments)]
    pub fn from_v4_weights(
        hidden: usize,
        scale: i32,
        qa: i32,
        qb: i32,
        w0: &[i16],
        b0: &[i16],
        w1: &[i16],
        b1: &[i32],
    ) -> Result<Network, String> {
        validate_v3_hidden(hidden)?;
        if scale <= 0 || qa <= 0 || qb <= 0 {
            return Err(format!(
                "złe stałe kwantyzacji v4: skala {scale}, QA {qa}, QB {qb}"
            ));
        }
        let check = |name: &str, got: usize, want: usize| {
            if got != want {
                Err(format!("zła długość {name} v4: {got}, oczekiwano {want}"))
            } else {
                Ok(())
            }
        };
        check("w0", w0.len(), INPUT_BUCKETS * INPUTS * hidden)?;
        check("b0", b0.len(), hidden)?;
        check("w1", w1.len(), OUTPUT_BUCKETS * hidden)?;
        check("b1", b1.len(), OUTPUT_BUCKETS)?;
        let mut b1_arr = [0i32; OUTPUT_BUCKETS];
        b1_arr.copy_from_slice(b1);
        Ok(Network {
            hidden,
            pairwise: true,
            scale,
            qa,
            qb,
            w0: AlignedI16::from_slice(w0),
            b0: b0.to_vec(),
            w1: Vec::new(),
            b1: 0,
            v3: None,
            v4: Some(Box::new(V4Weights {
                w1: w1.to_vec(),
                b1: b1_arr,
            })),
        })
    }

    /// Buduje sieć v5 (768 cech bez kubełków króla + pairwise + kubełki wyjściowe) ze stałymi
    /// skala 400, QA 255, QB 64.
    pub fn v5(
        hidden: usize,
        w0: &[i16],
        b0: &[i16],
        w1: &[i16],
        b1: &[i32],
    ) -> Result<Network, String> {
        Network::from_v5_weights(hidden, 400, 255, 64, w0, b0, w1, b1)
    }

    /// Buduje sieć v5 z plastrów skwantowanych wag (kolejność = payload PZNN v5).
    /// Długości: `w0 = 768*H`, `b0 = H`, `w1 = 8*H`, `b1 = 8`; H parzyste.
    #[allow(clippy::too_many_arguments)]
    pub fn from_v5_weights(
        hidden: usize,
        scale: i32,
        qa: i32,
        qb: i32,
        w0: &[i16],
        b0: &[i16],
        w1: &[i16],
        b1: &[i32],
    ) -> Result<Network, String> {
        validate_v3_hidden(hidden)?;
        if scale <= 0 || qa <= 0 || qb <= 0 {
            return Err(format!(
                "złe stałe kwantyzacji v5: skala {scale}, QA {qa}, QB {qb}"
            ));
        }
        let check = |name: &str, got: usize, want: usize| {
            if got != want {
                Err(format!("zła długość {name} v5: {got}, oczekiwano {want}"))
            } else {
                Ok(())
            }
        };
        check("w0", w0.len(), INPUTS * hidden)?;
        check("b0", b0.len(), hidden)?;
        check("w1", w1.len(), OUTPUT_BUCKETS * hidden)?;
        check("b1", b1.len(), OUTPUT_BUCKETS)?;
        let mut b1_arr = [0i32; OUTPUT_BUCKETS];
        b1_arr.copy_from_slice(b1);
        Ok(Network {
            hidden,
            pairwise: true,
            scale,
            qa,
            qb,
            w0: AlignedI16::from_slice(w0),
            b0: b0.to_vec(),
            w1: Vec::new(),
            b1: 0,
            v3: None,
            v4: Some(Box::new(V4Weights {
                w1: w1.to_vec(),
                b1: b1_arr,
            })),
        })
    }

    pub fn load(path: &std::path::Path) -> Result<Network, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Network::from_bytes(&b).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Plik w formacie PZNN (konwerter z bulleta i testy).
    pub fn to_bytes(&self) -> Vec<u8> {
        if let Some(v) = &self.v3 {
            let h = self.hidden;
            let mut data = Vec::with_capacity(Network::v3_payload_len(h));
            for &x in &self.w0 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &self.b0 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for i in 0..h {
                for o in 0..L1 {
                    data.extend_from_slice(&v.w1[o * h + i].to_le_bytes());
                }
            }
            for &x in &v.b1 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for i in 0..L1 {
                for o in 0..L2 {
                    data.extend_from_slice(&v.w2[o * L1 + i].to_le_bytes());
                }
            }
            for &x in &v.b2 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for i in 0..L2 {
                for k in 0..OUTPUT_BUCKETS {
                    data.extend_from_slice(&v.w3[k * L2 + i].to_le_bytes());
                }
            }
            for &x in &v.b3 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            let mut out = Vec::with_capacity(HEADER + data.len());
            out.extend_from_slice(MAGIC);
            for x in [
                FORMAT_VERSION_V3,
                h as u32,
                self.scale as u32,
                self.qa as u32,
                self.qb as u32,
                crc32(&data),
            ] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&data);
            return out;
        }
        if let Some(v) = &self.v4 {
            let h = self.hidden;
            let has_kb = self.has_king_buckets();
            let ver = if has_kb {
                FORMAT_VERSION_V4
            } else {
                FORMAT_VERSION_V5
            };
            let cap = if has_kb {
                Network::v4_payload_len(h)
            } else {
                Network::v5_payload_len(h)
            };
            let mut data = Vec::with_capacity(cap);
            for &x in &self.w0 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &self.b0 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &v.w1 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &v.b1 {
                data.extend_from_slice(&x.to_le_bytes());
            }
            let mut out = Vec::with_capacity(HEADER + data.len());
            out.extend_from_slice(MAGIC);
            for x in [
                ver,
                h as u32,
                self.scale as u32,
                self.qa as u32,
                self.qb as u32,
                crc32(&data),
            ] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&data);
            return out;
        }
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

    /// Czy działa szybka ścieżka wyjścia ([`simd::screlu_dot_small`]): dla v1/v2/v4 QA ≤ 255
    /// i |w₁| ≤ 127; dla v3 QA ≤ 255, `w1` w ±127 i `w2/w3` w ±`V3_MAX_W23`.
    pub fn small_output_weights(&self) -> bool {
        if let Some(v) = &self.v3 {
            return (0..=255).contains(&self.qa) && v.small_weights;
        }
        if let Some(v) = &self.v4 {
            return (0..=255).contains(&self.qa) && v.w1.iter().all(|&w| (-127..=127).contains(&w));
        }
        (0..=255).contains(&self.qa) && self.w1.iter().all(|&w| (-127..=127).contains(&w))
    }

    /// Wyjście sieci w centypionach z perspektywy właściciela `us`. Dla v1/v2 jak dotąd;
    /// dla v3/v4 używa kubełka wyjściowego 0 (pełna ocena v3/v4 używa
    /// [`Network::output_with_bucket`] / [`AccStack::evaluate`]).
    ///
    /// # Panics
    /// Dla v3/v4 panikuje, gdy `us.len()` lub `them.len()` jest mniejsze niż `self.hidden`.
    pub fn output(&self, us: &[i16], them: &[i16]) -> i32 {
        if self.v3.is_some() {
            return self.output_v3(us, them, 0);
        }
        if self.v4.is_some() {
            return self.output_v4(us, them, 0, false);
        }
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
    ///
    /// # Panics
    /// Dla v3/v4 panikuje, gdy `us.len()` lub `them.len()` jest mniejsze niż `self.hidden`.
    pub fn output_small(&self, us: &[i16], them: &[i16]) -> i32 {
        if self.v3.is_some() {
            return self.output_v3(us, them, 0);
        }
        if self.v4.is_some() {
            return self.output_v4(us, them, 0, true);
        }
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

    /// Wyjście z jawnym kubełkiem materiałowym (v3/v4: 0..7; v1/v2 ignoruje kubełek).
    ///
    /// # Panics
    /// Dla v3/v4 panikuje, gdy `us.len()` lub `them.len()` jest mniejsze niż `self.hidden`.
    pub fn output_with_bucket(&self, us: &[i16], them: &[i16], bucket: usize) -> i32 {
        if self.v3.is_some() {
            return self.output_v3(us, them, bucket);
        }
        if self.v4.is_some() {
            return self.output_v4(us, them, bucket, false);
        }
        self.output(us, them)
    }

    /// Szybki wariant [`Network::output_with_bucket`] (dla v3 identyczna arytmetyka).
    ///
    /// # Panics
    /// Dla v3/v4 panikuje, gdy `us.len()` lub `them.len()` jest mniejsze niż `self.hidden`.
    pub fn output_small_with_bucket(&self, us: &[i16], them: &[i16], bucket: usize) -> i32 {
        if self.v3.is_some() {
            return self.output_v3(us, them, bucket);
        }
        if self.v4.is_some() {
            return self.output_v4(us, them, bucket, true);
        }
        self.output_small(us, them)
    }

    /// Inferencja v4 (pairwise CReLU z kubełkiem wyjściowym `bucket`) w centypionach.
    fn output_v4(&self, us: &[i16], them: &[i16], bucket: usize, small: bool) -> i32 {
        let v = self.v4.as_ref().expect("wywołano output_v4 bez wag v4");
        let h = self.hidden;
        assert!(
            us.len() >= h && them.len() >= h,
            "output_v4: akumulatory krótsze niż H = {h} (us={}, them={})",
            us.len(),
            them.len()
        );
        let h2 = h / 2;
        let k = bucket.min(OUTPUT_BUCKETS - 1);
        let w1 = &v.w1[k * h..(k + 1) * h];
        let sum = if small {
            simd::pairwise_dot_small_pair(
                &us[..h2],
                &us[h2..h],
                &w1[..h2],
                &them[..h2],
                &them[h2..h],
                &w1[h2..],
                self.qa,
            )
        } else {
            simd::pairwise_dot(&us[..h2], &us[h2..h], &w1[..h2], self.qa)
                + simd::pairwise_dot(&them[..h2], &them[h2..h], &w1[h2..], self.qa)
        };
        self.finish_with_bias(sum, v.b1[k])
    }

    /// Inferencja v3 w centypionach dla wskazanego kubełka wyjściowego.
    #[cold]
    #[inline(never)]
    fn output_v3(&self, us: &[i16], them: &[i16], bucket: usize) -> i32 {
        let v = self.v3.as_ref().expect("wywołano output_v3 bez wag v3");
        let (qa, qb) = (self.qa, self.qb);
        let h = self.hidden;
        assert!(
            us.len() >= h && them.len() >= h,
            "output_v3: akumulatory krótsze niż H = {h} (us={}, them={})",
            us.len(),
            them.len()
        );
        if qa <= 0 || qb <= 0 {
            return 0;
        }
        if simd::fast() && v.small_weights && (1..=255).contains(&qa) && (1..=127).contains(&qb) {
            self.output_v3_small(us, them, bucket, v)
        } else {
            self.output_v3_exact(us, them, bucket, v)
        }
    }

    /// Szybka ścieżka v3: `w1` w `-127..=127`, `w2/w3` w ±`V3_MAX_W23`, `QA <= 255`, `QB <= 127`
    /// (`S = QA*QB <= 32385` mieści aktywacje SCReLU w `i16`). Arytmetyka bitowo równa
    /// [`Network::output_v3_exact`].
    fn output_v3_small(&self, us: &[i16], them: &[i16], bucket: usize, v: &V3Weights) -> i32 {
        if self.qa == 255 && self.qb == 64 {
            return self.output_v3_small_qa255_qb64(us, them, bucket, v);
        }
        self.output_v3_small_generic(us, them, bucket, v)
    }

    /// Najczęstszy przypadek (`QA = 255, QB = 64`): dzielenia przez stałe i `S = 16320`.
    fn output_v3_small_qa255_qb64(
        &self,
        us: &[i16],
        them: &[i16],
        bucket: usize,
        v: &V3Weights,
    ) -> i32 {
        const QA: i64 = 255;
        const QB: i64 = 64;
        const S: i32 = (QA * QB) as i32;
        let h = self.hidden;
        let half = h / 2;
        let mut dots = [0i64; L1];
        simd::v3_l1_dots_small_packed(
            &us[..h],
            &them[..h],
            half,
            self.qa,
            &v.w1_fast,
            &v.w1,
            &v.w1_corr,
            &mut dots,
        );
        let mut a1 = [0i16; L1];
        if v.small_biases {
            let mut z1 = [0i32; L1];
            for o in 0..L1 {
                z1[o] = (dots[o] / QA + i64::from(v.b1[o])) as i32;
            }
            simd::v3_screlu_s16320(&z1, &mut a1);
        } else {
            for o in 0..L1 {
                let z = dots[o] / QA + i64::from(v.b1[o]);
                let y = v3_clamp_units(z, i64::from(S));
                a1[o] = ((y * y) / S as u32) as i16;
            }
        }
        let mut a2 = [0i16; L2];
        if v.small_biases {
            simd::v3_l2_screlu_qa255_qb64(&a1, &v.w2, &v.b2, &mut a2);
        } else {
            let mut dots2 = [0i32; L2];
            simd::v3_l2_dots_small_i32(&a1, &v.w2, &mut dots2);
            for o in 0..L2 {
                let z = i64::from(dots2[o]) / QB + i64::from(v.b2[o]);
                let y = v3_clamp_units(z, i64::from(S));
                a2[o] = ((y * y) / S as u32) as i16;
            }
        }
        let k = bucket.min(OUTPUT_BUCKETS - 1);
        let dot = simd::v3_dot_i16_small(&a2, &v.w3[k * L2..(k + 1) * L2]);
        let z = dot / QB + i64::from(v.b3[k]);
        self.finish_units(z)
    }

    /// Ogólna szybka ścieżka v3 dla dowolnych `QA ∈ 1..=255`, `QB ∈ 1..=127` i małych wag.
    fn output_v3_small_generic(
        &self,
        us: &[i16],
        them: &[i16],
        bucket: usize,
        v: &V3Weights,
    ) -> i32 {
        let h = self.hidden;
        let half = h / 2;
        let qa64 = i64::from(self.qa);
        let qb64 = i64::from(self.qb);
        let s32 = self.qa * self.qb;
        let inv_s = 1.0 / f64::from(s32);
        let mut dots = [0i64; L1];
        simd::v3_l1_dots_small_packed(
            &us[..h],
            &them[..h],
            half,
            self.qa,
            &v.w1_fast,
            &v.w1,
            &v.w1_corr,
            &mut dots,
        );
        let mut a1 = [0i16; L1];
        for o in 0..L1 {
            let z = dots[o] / qa64 + i64::from(v.b1[o]);
            a1[o] = v3_screlu_small(z, s32, inv_s) as i16;
        }
        let mut dots2 = [0i64; L2];
        simd::v3_l2_dots_small(&a1, &v.w2, &mut dots2);
        let mut a2 = [0i16; L2];
        for o in 0..L2 {
            let z = dots2[o] / qb64 + i64::from(v.b2[o]);
            a2[o] = v3_screlu_small(z, s32, inv_s) as i16;
        }
        let k = bucket.min(OUTPUT_BUCKETS - 1);
        let dot = simd::v3_dot_i16_small(&a2, &v.w3[k * L2..(k + 1) * L2]);
        let z = dot / qb64 + i64::from(v.b3[k]);
        self.finish_units(z)
    }

    /// Dokładna ścieżka v3 (i32 pairwise + i64 akumulacja), bez alokacji na stercie.
    #[inline(never)]
    fn output_v3_exact(&self, us: &[i16], them: &[i16], bucket: usize, v: &V3Weights) -> i32 {
        let h = self.hidden;
        let half = h / 2;
        let qa64 = i64::from(self.qa);
        let qb64 = i64::from(self.qb);
        let s = qa64 * qb64;
        let mut buf = [0i32; MAX_HIDDEN];
        let p = &mut buf[..h];
        simd::v3_pairwise_products(&us[..h], &them[..h], half, self.qa, p);
        let mut a1 = [0i32; L1];
        for o in 0..L1 {
            let dot = simd::dot_i32_i16(p, &v.w1[o * h..(o + 1) * h]);
            let z = dot / qa64 + i64::from(v.b1[o]);
            a1[o] = v3_screlu(z, s);
        }
        let mut a2 = [0i32; L2];
        for o in 0..L2 {
            let dot = simd::dot_i32_i16(&a1, &v.w2[o * L1..(o + 1) * L1]);
            let z = dot / qb64 + i64::from(v.b2[o]);
            a2[o] = v3_screlu(z, s);
        }
        let k = bucket.min(OUTPUT_BUCKETS - 1);
        let dot = simd::dot_i32_i16(&a2, &v.w3[k * L2..(k + 1) * L2]);
        let z = dot / qb64 + i64::from(v.b3[k]);
        self.finish_units(z)
    }

    /// Finalne skalowanie. Dla v1/v2/v4 `sum` to suma SCReLU/pairwise (jednostka QA²·QB)
    /// i wynik to `(sum/QA + b1) * scale / (QA*QB)`; dla v3 `sum` jest już w jednostce QA*QB
    /// (po biasie L3), więc wynik to `sum * scale / (QA*QB)`.
    fn finish(&self, sum: i64) -> i32 {
        if self.v3.is_some() {
            return self.finish_units(sum);
        }
        self.finish_with_bias(sum, self.b1)
    }

    fn finish_with_bias(&self, sum: i64, bias: i32) -> i32 {
        let qa = self.qa;
        let qb = self.qb;
        if qa > 0 && qb > 0 {
            if qa == 255 && qb == 64 {
                let out = sum / 255 + i64::from(bias);
                if let Some(num) = out.checked_mul(i64::from(self.scale)) {
                    return (num / (255 * 64)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                        as i32;
                }
            } else {
                let qa64 = i64::from(qa);
                let out = sum / qa64 + i64::from(bias);
                if let (Some(num), Some(denom)) = (
                    out.checked_mul(i64::from(self.scale)),
                    qa64.checked_mul(i64::from(qb)),
                ) {
                    return (num / denom).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                }
            }
        }
        self.finish_with_bias_i128(sum, bias)
    }

    #[cfg(test)]
    #[cold]
    fn finish_i128(&self, sum: i64) -> i32 {
        self.finish_with_bias_i128(sum, self.b1)
    }

    #[cold]
    fn finish_with_bias_i128(&self, sum: i64, bias: i32) -> i32 {
        let qa = self.qa;
        let out = if qa == 0 {
            i64::from(bias)
        } else {
            sum / i64::from(qa) + i64::from(bias)
        };
        let denom = i128::from(qa) * i128::from(self.qb);
        let scaled = if denom == 0 {
            0
        } else {
            i128::from(out) * i128::from(self.scale) / denom
        };
        scaled.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    }

    fn finish_units(&self, units: i64) -> i32 {
        let (qa, qb) = (self.qa, self.qb);
        if qa > 0 && qb > 0 {
            if qa == 255 && qb == 64 {
                if let Some(num) = units.checked_mul(i64::from(self.scale)) {
                    return (num / (255 * 64)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                        as i32;
                }
            } else if let (Some(num), Some(denom)) = (
                units.checked_mul(i64::from(self.scale)),
                i64::from(qa).checked_mul(i64::from(qb)),
            ) {
                return (num / denom).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
        }
        self.finish_units_i128(units)
    }

    #[cold]
    fn finish_units_i128(&self, units: i64) -> i32 {
        let denom = i128::from(self.qa) * i128::from(self.qb);
        if denom == 0 {
            return 0;
        }
        let scaled = i128::from(units) * i128::from(self.scale) / denom;
        scaled.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    }
}

/// SCReLU w jednostkach S = QA*QB: `clamp(z,0,S)^2 / S` (obcina ku zeru).
#[inline]
fn v3_screlu(z: i64, s: i64) -> i32 {
    let y = z.clamp(0, s);
    ((y * y) / s) as i32
}

/// Bezgałęziowe `clamp(z, 0, s) as u32` dla `0 <= s <= i32::MAX` (używane w gorącej
/// pętli SCReLU, gdzie gałęzie `clamp` bywają źle przewidywane).
#[inline]
fn v3_clamp_units(z: i64, s: i64) -> u32 {
    let pos = z & !(z >> 63);
    let d = pos - s;
    (pos - (d & !(d >> 63))) as u32
}

/// Szybki, bitowo równy wariant [`v3_screlu`] dla `1 <= s <= 32385` (ścieżka małych wag).
/// `y*y` i wynik mieszczą się w `i32`; `inv_s = 1.0 / s` daje aproksymację ilorazu,
/// korygowaną jednym mnożeniem całkowitym (błąd f64 < 1e-10, więc różnica ≤ 1).
#[inline]
fn v3_screlu_small(z: i64, s: i32, inv_s: f64) -> i32 {
    debug_assert!((1..=i32::from(i16::MAX)).contains(&s));
    let y = v3_clamp_units(z, i64::from(s)) as i32;
    let n = y * y;
    let mut q = (f64::from(n) * inv_s) as i32;
    if q * s > n {
        q -= 1;
    } else if (q + 1) * s <= n {
        q += 1;
    }
    q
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

/// Pole `sq` we współrzędnych perspektywy `persp` (odbicie pionowe dla czarnych).
#[inline]
fn rel_sq(persp: Color, sq: Square) -> usize {
    if persp == Color::White {
        sq.idx()
    } else {
        sq.idx() ^ 56
    }
}

/// Kubełek i strona lustra króla `ksq` dla perspektywy `persp` (jedno wyliczenie).
#[inline]
fn king_params(persp: Color, ksq: Square) -> (usize, usize) {
    let rel = rel_sq(persp, ksq);
    let file = rel % 8;
    let bucket = BUCKET_LAYOUT[(rel / 8) * 4 + file.min(7 - file)];
    let flip = if file > 3 { 7 } else { 0 };
    (bucket, flip)
}

/// Kubełek króla `ksq` (pole króla perspektywy `persp`) wg `ChessBucketsMirrored`.
/// Rozszerzony układ 64 pól: `buckets[(rank/8)*4 + min(file, 7-file)]`.
#[inline]
pub fn king_bucket(persp: Color, ksq: Square) -> usize {
    king_params(persp, ksq).0
}

/// Indeks cechy v3: `bucket*768 + (feature(persp,p,sq) ^ flip)`, gdzie kubełek i flip
/// wynikają z pola króla `persp_king` (fizyczne pole, jak w `Position`).
#[inline]
pub fn feature_v3(persp: Color, p: Piece, sq: Square, persp_king: Square) -> usize {
    let (bucket, flip) = king_params(persp, persp_king);
    bucket * INPUTS + (feature(persp, p, sq) ^ flip)
}

/// Kubełek materiałowy wyjścia v3: zgodny z bullet `MaterialCount::<8>`
/// `(piece_count - 2) / (32.div_ceil(8))` = `(piece_count - 2) / 4`, z bezpiecznym
/// nasyceniem dla pozycji bez 2 królów.
#[inline]
pub fn output_bucket(piece_count: usize) -> usize {
    let divisor = 32usize.div_ceil(OUTPUT_BUCKETS);
    (piece_count.saturating_sub(2) / divisor).min(OUTPUT_BUCKETS - 1)
}

/// Strefa Finny'ego: kubełek × strona lustra (0..16).
#[inline]
fn king_zone(persp: Color, ksq: Square) -> usize {
    let (bucket, flip) = king_params(persp, ksq);
    bucket * 2 + usize::from(flip != 0)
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

/// Kompaktowy stan planszy (64 bajty, bitboardy) prowadzony leniwie dla sieci v3/v4,
/// potrzebny przy zmianie kubełka/lustra króla oraz przy różnicowym odświeżaniu FinnyTable.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
struct BitBoardState {
    by_color: [u64; 2],
    by_type: [u64; 6],
}

impl BitBoardState {
    fn from_pos(pos: &Position) -> BitBoardState {
        BitBoardState {
            by_color: [pos.pieces_c(Color::White), pos.pieces_c(Color::Black)],
            by_type: std::array::from_fn(|pt| pos.pieces_t(PieceType::from_idx(pt))),
        }
    }

    #[inline]
    fn piece_count(&self) -> usize {
        (self.by_color[0] | self.by_color[1]).count_ones() as usize
    }

    /// Stosuje `d` do planszy: najpierw usuwa wszystkie bity z `d.sub`, potem dodaje z `d.add`
    /// (istotne m.in. przy roszadzie Chess960, gdzie pola króla i wieży mogą się pokrywać).
    #[inline]
    fn apply_delta(&self, d: &Delta) -> BitBoardState {
        let mut next = *self;
        for (p, sq) in d.sub.into_iter().flatten() {
            let bit = 1u64 << sq.idx();
            next.by_color[p.color.idx()] &= !bit;
            next.by_type[p.kind.idx()] &= !bit;
        }
        for (p, sq) in d.add.into_iter().flatten() {
            let bit = 1u64 << sq.idx();
            next.by_color[p.color.idx()] |= bit;
            next.by_type[p.kind.idx()] |= bit;
        }
        next
    }

    fn for_each_piece(&self, mut f: impl FnMut(Piece, Square)) {
        for c in Color::ALL {
            let cb = self.by_color[c.idx()];
            for pt in PieceType::ALL {
                let mut bb = cb & self.by_type[pt.idx()];
                let p = Piece::new(c, pt);
                while bb != 0 {
                    let sq = Square(bb.trailing_zeros() as u8);
                    bb &= bb - 1;
                    f(p, sq);
                }
            }
        }
    }
}

/// Dodaje do `acc` (modulo 2^16) wiersze `w0` wszystkich bierek planszy widzianych
/// z perspektywy `persp` z królem `king`. Dla ≤32 bierek korzysta z `simd::sum_rows`;
/// powyżej (niemożliwe w poprawnej partii) spada do dokładnej pętli skalarnej.
#[cold]
#[inline(never)]
fn add_v3_piece_rows(
    acc: &mut [i16],
    board: &BitBoardState,
    persp: Color,
    king: Square,
    net: &Network,
    piece_count: usize,
) {
    let h = acc.len();
    // Wspólne dla wszystkich bierek: kubełek i lustro króla wyliczone raz.
    let (bucket, flip) = king_params(persp, king);
    let bucket_off = bucket * INPUTS * h;
    if piece_count <= 32 {
        let mut rows: [&[i16]; 32] = [&[]; 32];
        let mut n = 0usize;
        board.for_each_piece(|p, sq| {
            let f = bucket_off + (feature(persp, p, sq) ^ flip) * h;
            rows[n] = &net.w0[f..f + h];
            n += 1;
        });
        debug_assert_eq!(n, piece_count);
        simd::sum_rows(acc, &net.b0, &rows[..n]);
        return;
    }
    acc.copy_from_slice(&net.b0);
    board.for_each_piece(|p, sq| {
        let f = bucket_off + (feature(persp, p, sq) ^ flip) * h;
        for (a, &w) in acc.iter_mut().zip(&net.w0[f..f + h]) {
            *a = a.wrapping_add(w);
        }
    });
}

/// Wpis tabeli Finny'ego: akumulator wyrównany do 64 B dla jednej strefy króla
/// wraz z dokładnym stanem bitboardów planszy, dla której został policzony.
#[derive(Clone)]
struct FinnyEntry {
    valid: bool,
    board: BitBoardState,
    acc: Vec<simd::Align64I16>,
}

/// Prawdziwa tabela Finny'ego: cache per perspektywa × 16 stref
/// (`kubełek * 2 + strona lustra`). Przy zmianie strefy króla różnicuje 12 bitboardów
/// względem zapisanego stanu i aktualizuje akumulator w miejscu jednym przebiegiem SIMD,
/// gdy liczba różnic ≤ liczba bierek; w przeciwnym razie przebudowuje od zera.
#[derive(Clone)]
struct FinnyTable {
    entries: [[FinnyEntry; 16]; 2],
}

impl FinnyTable {
    fn new(stride_blocks: usize) -> FinnyTable {
        FinnyTable {
            entries: std::array::from_fn(|_| {
                std::array::from_fn(|_| FinnyEntry {
                    valid: false,
                    board: BitBoardState::default(),
                    acc: vec![simd::Align64I16::default(); stride_blocks],
                })
            }),
        }
    }

    fn clear(&mut self) {
        for row in &mut self.entries {
            for e in row {
                e.valid = false;
            }
        }
    }

    #[cfg(test)]
    fn get(
        &self,
        persp: usize,
        zone: usize,
        board: &BitBoardState,
        hidden: usize,
    ) -> Option<&[i16]> {
        let e = &self.entries[persp][zone];
        (e.valid && &e.board == board).then_some(&simd::blocks_as_i16(&e.acc)[..hidden])
    }

    fn put(&mut self, persp: usize, zone: usize, board: BitBoardState, acc: &[i16]) {
        let e = &mut self.entries[persp][zone];
        simd::blocks_as_i16_mut(&mut e.acc)[..acc.len()].copy_from_slice(acc);
        e.board = board;
        e.valid = true;
    }

    /// Wypełnia `dst` akumulatorem perspektywy `c` dla `board` (zakładając `zone = king_zone(c, king)`),
    /// używając różnicowej aktualizacji Finny'ego lub pełnego przebudowania.
    #[cold]
    #[inline(never)]
    fn compute_into(
        &mut self,
        c: Color,
        zone: usize,
        king: Square,
        board: BitBoardState,
        net: &Network,
        dst: &mut [i16],
    ) {
        let h = dst.len();
        let entry = &mut self.entries[c.idx()][zone];
        if entry.valid && entry.board == board {
            dst.copy_from_slice(&simd::blocks_as_i16(&entry.acc)[..h]);
            return;
        }
        let piece_count = board.piece_count();
        if entry.valid {
            let (bucket, flip) = king_params(c, king);
            let bucket_off = bucket * INPUTS * h;
            let mut adds: [&[i16]; 32] = [&[]; 32];
            let mut subs: [&[i16]; 32] = [&[]; 32];
            let mut n_add = 0usize;
            let mut n_sub = 0usize;
            let mut overflow = false;
            'diff: for col in Color::ALL {
                for pt in PieceType::ALL {
                    let old_bb = entry.board.by_color[col.idx()] & entry.board.by_type[pt.idx()];
                    let new_bb = board.by_color[col.idx()] & board.by_type[pt.idx()];
                    let diff = old_bb ^ new_bb;
                    if diff == 0 {
                        continue;
                    }
                    let piece = Piece::new(col, pt);
                    let mut rem = old_bb & diff;
                    let mut add = new_bb & diff;
                    while rem != 0 {
                        if n_sub == 32 {
                            overflow = true;
                            break 'diff;
                        }
                        let sq = Square(rem.trailing_zeros() as u8);
                        rem &= rem - 1;
                        let f = bucket_off + (feature(c, piece, sq) ^ flip) * h;
                        subs[n_sub] = &net.w0[f..f + h];
                        n_sub += 1;
                    }
                    while add != 0 {
                        if n_add == 32 {
                            overflow = true;
                            break 'diff;
                        }
                        let sq = Square(add.trailing_zeros() as u8);
                        add &= add - 1;
                        let f = bucket_off + (feature(c, piece, sq) ^ flip) * h;
                        adds[n_add] = &net.w0[f..f + h];
                        n_add += 1;
                    }
                }
            }
            if !overflow && n_add + n_sub <= piece_count {
                let eacc = &mut simd::blocks_as_i16_mut(&mut entry.acc)[..h];
                simd::add_sub_rows_inplace_copy(eacc, dst, &adds[..n_add], &subs[..n_sub]);
                entry.board = board;
                return;
            }
        }
        add_v3_piece_rows(dst, &board, c, king, net, piece_count);
        simd::blocks_as_i16_mut(&mut entry.acc)[..h].copy_from_slice(dst);
        entry.board = board;
        entry.valid = true;
    }
}

/// Stan v3/v4 stosu akumulatorów: lekkie metadane na gorącej ścieżce (pola królów + liczba bierek),
/// Metadane jednego ply stosu akumulatorów (w jednej strukturze: lepsza lokalność cache).
#[derive(Clone, Copy, Debug, Default)]
struct PlyMeta {
    /// Indeks slotu w `data` (wielokrotność `stride_blocks`) dla perspektywy białych/czarnych.
    slot: [u16; 2],
    /// Liczba bierek na planszy na danym ply (dla kubełków wyjściowych v3/v4/v5).
    pieces: u8,
    /// Czy akumulator na danym ply i dla danej perspektywy jest policzony dla bieżącej linii.
    computed: [bool; 2],
    /// Zmiany prowadzące z ply `p - 1` do `p` (pusta = ruch zerowy).
    pending: Delta,
}

/// leniwe bitboardy plansz (liczone tylko przy zmianie strefy króla) i tabela Finny'ego.
#[derive(Clone)]
struct V3StackState {
    ksq: Vec<[u8; 2]>,
    pieces: Vec<u8>,
    meta_computed: Vec<bool>,
    boards: Vec<BitBoardState>,
    board_computed: Vec<bool>,
    finny: FinnyTable,
}

impl V3StackState {
    fn new(plies: usize, stride_blocks: usize) -> V3StackState {
        V3StackState {
            ksq: vec![[0; 2]; plies],
            pieces: vec![0; plies],
            meta_computed: vec![false; plies],
            boards: vec![BitBoardState::default(); plies],
            board_computed: vec![false; plies],
            finny: FinnyTable::new(stride_blocks),
        }
    }

    #[cold]
    #[inline(never)]
    fn ensure_board(&mut self, ply: usize, pending: &[PlyMeta]) -> BitBoardState {
        if !self.board_computed[ply] {
            let mut bk = ply;
            while !self.board_computed[bk] {
                assert!(bk > 0, "brak policzonej planszy u podstawy (refresh)");
                bk -= 1;
            }
            for p in bk + 1..=ply {
                self.boards[p] = self.boards[p - 1].apply_delta(&pending[p].pending);
                self.board_computed[p] = true;
            }
        }
        self.boards[ply]
    }
}

/// Stos akumulatorów (po jednym na ply), dla obu perspektyw, wyrównany do 64 B.
///
/// Leniwy per perspektywa: [`AccStack::apply`] i [`AccStack::copy_up`] tylko zapamiętują
/// zmiany ruchu; ruch zerowy współdzieli slot bez kopiowania. Przy zmianie strefy króla v3/v4
/// przeskakuje pośrednie ply i korzysta z różnicowej tabeli Finny'ego.
#[derive(Clone)]
pub struct AccStack {
    hidden: usize,
    stride_blocks: usize,
    data: Vec<simd::Align64I16>,
    /// Metadane `[ply]`: sloty, liczba bierek, gotowość perspektyw i zmiany ruchu.
    meta: Vec<PlyMeta>,
    /// Sieć (adres), dla której sprawdzono szybką ścieżkę wyjścia, i wynik sprawdzenia.
    small_for: (usize, bool),
    /// Czy sieć spełnia warunki fused pairwise update+dot (bez kubełków króla, pairwise, H%64).
    fast_pairwise: bool,
    /// Dodatkowy stan v3/v4 (bitboardy + tabela Finny'ego); `None` dla v1/v2.
    v3: Option<Box<V3StackState>>,
}

impl std::fmt::Debug for AccStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "AccStack(H {}, {} ply)",
            self.hidden,
            self.data.len() / (2 * self.stride_blocks.max(1))
        )
    }
}

impl AccStack {
    pub fn new(hidden: usize, plies: usize) -> AccStack {
        let stride_blocks = hidden.div_ceil(32).max(1);
        AccStack {
            hidden,
            stride_blocks,
            data: vec![simd::Align64I16::default(); 2 * stride_blocks * plies],
            meta: vec![PlyMeta::default(); plies],
            small_for: (0, false),
            fast_pairwise: false,
            v3: None,
        }
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Czyści cache szybkiej ścieżki wyjścia i tabelę Finny'ego po podmianie sieci.
    pub fn invalidate_cache(&mut self) {
        self.small_for = (0, false);
        self.fast_pairwise = false;
        if let Some(st) = &mut self.v3 {
            st.finny.clear();
        }
    }

    #[inline]
    fn slot_slice(&self, slot_idx: usize) -> &[i16] {
        let start = slot_idx * self.stride_blocks;
        &simd::blocks_as_i16(&self.data[start..start + self.stride_blocks])[..self.hidden]
    }

    #[inline]
    fn slot_slice_mut(&mut self, slot_idx: usize) -> &mut [i16] {
        let start = slot_idx * self.stride_blocks;
        &mut simd::blocks_as_i16_mut(&mut self.data[start..start + self.stride_blocks])
            [..self.hidden]
    }

    fn ensure_v3(&mut self) {
        if self.v3.is_none() {
            let plies = self.meta.len();
            self.v3 = Some(Box::new(V3StackState::new(plies, self.stride_blocks)));
        }
    }

    /// Akumulator perspektywy `c` na danym ply (wcześniej [`AccStack::update`]).
    #[inline]
    pub fn get(&self, ply: usize, c: Color) -> &[i16] {
        debug_assert!(
            self.meta[ply].computed[c.idx()],
            "akumulator na ply {ply} persp {} niepoliczony",
            c.idx()
        );
        self.slot_slice(self.meta[ply].slot[c.idx()] as usize)
    }

    #[cfg(test)]
    fn board_at(&mut self, ply: usize) -> BitBoardState {
        let pending = &self.meta;
        self.v3
            .as_mut()
            .expect("brak stanu v3")
            .ensure_board(ply, pending)
    }

    /// Dolicza akumulator na `ply` z zapamiętanych zmian (leniwie per perspektywa).
    pub fn update(&mut self, ply: usize, net: &Network) {
        if self.meta[ply].computed == [true, true] {
            return;
        }
        if net.has_king_buckets() {
            self.update_king_buckets(ply, net);
            return;
        }
        let h = self.hidden;
        let sb = self.stride_blocks;
        for c in Color::ALL {
            let ci = c.idx();
            if self.meta[ply].computed[ci] {
                continue;
            }
            let mut k = ply;
            while !self.meta[k].computed[ci] {
                assert!(k > 0, "brak policzonego akumulatora u podstawy (refresh)");
                k -= 1;
            }
            for p in k + 1..=ply {
                let d = self.meta[p].pending;
                if d.add[0].is_none()
                    && d.add[1].is_none()
                    && d.sub[0].is_none()
                    && d.sub[1].is_none()
                {
                    self.meta[p].slot[ci] = self.meta[p - 1].slot[ci];
                    self.meta[p].computed[ci] = true;
                    continue;
                }
                let src_slot = self.meta[p - 1].slot[ci] as usize;
                let dst_slot = 2 * p + ci;
                debug_assert!(src_slot < dst_slot);
                let row = |(piece, sq): (Piece, Square)| {
                    let f = feature(c, piece, sq) * h;
                    &net.w0[f..f + h]
                };
                let add: [Option<&[i16]>; 2] = d.add.map(|x| x.map(row));
                let sub: [Option<&[i16]>; 2] = d.sub.map(|x| x.map(row));
                let (lo, hi) = self.data.split_at_mut(dst_slot * sb);
                let from = &simd::blocks_as_i16(&lo[src_slot * sb..(src_slot + 1) * sb])[..h];
                let to = &mut simd::blocks_as_i16_mut(&mut hi[..sb])[..h];
                apply_delta_rows(to, from, add, sub);
                self.meta[p].slot[ci] = dst_slot as u16;
                self.meta[p].computed[ci] = true;
            }
        }
    }

    /// Ścieżka v3/v4 (z kubełkami króla i tabelą Finny'ego), wydzielona poza gorący I-cache v2/v5.
    #[cold]
    #[inline(never)]
    fn update_king_buckets(&mut self, ply: usize, net: &Network) {
        let h = self.hidden;
        let sb = self.stride_blocks;
        let st = self.v3.as_mut().expect("brak stanu v3 (refresh)");
        let mut mk = ply;
        while !st.meta_computed[mk] {
            assert!(mk > 0, "brak policzonych metadanych u podstawy (refresh)");
            mk -= 1;
        }
        for p in mk + 1..=ply {
            let d = self.meta[p].pending;
            let mut ksq = st.ksq[p - 1];
            let mut count = st.pieces[p - 1];
            let n_sub = u8::from(d.sub[0].is_some()) + u8::from(d.sub[1].is_some());
            let n_add = u8::from(d.add[0].is_some()) + u8::from(d.add[1].is_some());
            count = count.saturating_sub(n_sub).saturating_add(n_add);
            for (piece, sq) in d.add.into_iter().flatten() {
                if piece.kind == PieceType::King {
                    ksq[piece.color.idx()] = sq.idx() as u8;
                }
            }
            st.ksq[p] = ksq;
            st.pieces[p] = count;
            st.meta_computed[p] = true;
        }
        for c in Color::ALL {
            let ci = c.idx();
            if self.meta[ply].computed[ci] {
                continue;
            }
            let mut start_p = ply;
            while !self.meta[start_p].computed[ci] {
                assert!(
                    start_p > 0,
                    "brak policzonego akumulatora u podstawy (refresh)"
                );
                let prev_ksq = st.ksq[start_p - 1][ci];
                let cur_ksq = st.ksq[start_p][ci];
                if prev_ksq != cur_ksq
                    && king_zone(c, Square(prev_ksq)) != king_zone(c, Square(cur_ksq))
                {
                    break;
                }
                start_p -= 1;
            }
            if !self.meta[start_p].computed[ci] {
                let board = st.ensure_board(start_p, &self.meta);
                let king = Square(st.ksq[start_p][ci]);
                let zone = king_zone(c, king);
                let dst_slot = 2 * start_p + ci;
                let dst_start = dst_slot * sb;
                let dst_slice =
                    &mut simd::blocks_as_i16_mut(&mut self.data[dst_start..dst_start + sb])[..h];
                st.finny.compute_into(c, zone, king, board, net, dst_slice);
                self.meta[start_p].slot[ci] = dst_slot as u16;
                self.meta[start_p].computed[ci] = true;
            }
            if start_p < ply {
                let (bucket, flip) = king_params(c, Square(st.ksq[ply][ci]));
                let base = bucket * INPUTS * h;
                for p in start_p + 1..=ply {
                    let d = self.meta[p].pending;
                    if d.add[0].is_none()
                        && d.add[1].is_none()
                        && d.sub[0].is_none()
                        && d.sub[1].is_none()
                    {
                        self.meta[p].slot[ci] = self.meta[p - 1].slot[ci];
                        self.meta[p].computed[ci] = true;
                        continue;
                    }
                    let src_slot = self.meta[p - 1].slot[ci] as usize;
                    let dst_slot = 2 * p + ci;
                    debug_assert!(src_slot < dst_slot);
                    let row = |(piece, sq): (Piece, Square)| {
                        let f = base + (feature(c, piece, sq) ^ flip) * h;
                        &net.w0[f..f + h]
                    };
                    let add: [Option<&[i16]>; 2] = d.add.map(|x| x.map(row));
                    let sub: [Option<&[i16]>; 2] = d.sub.map(|x| x.map(row));
                    let (lo, hi) = self.data.split_at_mut(dst_slot * sb);
                    let from = &simd::blocks_as_i16(&lo[src_slot * sb..(src_slot + 1) * sb])[..h];
                    let to = &mut simd::blocks_as_i16_mut(&mut hi[..sb])[..h];
                    apply_delta_rows(to, from, add, sub);
                    self.meta[p].slot[ci] = dst_slot as u16;
                    self.meta[p].computed[ci] = true;
                }
            }
        }
    }

    /// Liczy akumulator na `ply` od zera.
    pub fn refresh(&mut self, ply: usize, pos: &Position, net: &Network) {
        let adres = net as *const Network as usize;
        self.small_for = (adres, net.small_output_weights());
        self.fast_pairwise = !net.has_king_buckets()
            && net.pairwise
            && self.hidden >= 64
            && self.hidden.is_multiple_of(64)
            && self.hidden <= MAX_HIDDEN;
        self.meta[ply].pieces = pos.occupied().count_ones() as u8;
        if net.has_king_buckets() {
            self.refresh_v3(ply, pos, net);
            return;
        }
        let h = self.hidden;
        self.meta[ply].slot = [(2 * ply) as u16, (2 * ply + 1) as u16];
        self.meta[ply].computed = [true, true];
        let mut occ = pos.occupied();
        let piece_count = occ.count_ones() as usize;
        if piece_count <= 32 {
            let mut pieces = [(
                Piece {
                    color: Color::White,
                    kind: PieceType::Pawn,
                },
                Square(0),
            ); 32];
            let mut n = 0usize;
            while occ != 0 {
                let sq = Square(occ.trailing_zeros() as u8);
                occ &= occ - 1;
                pieces[n] = (pos.piece_on(sq).expect("zajęte pole"), sq);
                n += 1;
            }
            for c in Color::ALL {
                let slot_idx = 2 * ply + c.idx();
                let mut rows: [&[i16]; 32] = [&[]; 32];
                for (dst, &(p, sq)) in rows[..n].iter_mut().zip(&pieces[..n]) {
                    let f = feature(c, p, sq) * h;
                    *dst = &net.w0[f..f + h];
                }
                let acc = self.slot_slice_mut(slot_idx);
                simd::sum_rows(acc, &net.b0, &rows[..n]);
            }
            return;
        }
        for c in Color::ALL {
            let slot_idx = 2 * ply + c.idx();
            let acc = self.slot_slice_mut(slot_idx);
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

    fn refresh_v3(&mut self, ply: usize, pos: &Position, net: &Network) {
        let h = self.hidden;
        let sb = self.stride_blocks;
        let board = BitBoardState::from_pos(pos);
        let piece_count = board.piece_count();
        let ksq = [pos.king_sq(Color::White), pos.king_sq(Color::Black)];
        self.ensure_v3();
        {
            let st = self.v3.as_mut().expect("stan v3");
            st.ksq[ply] = [ksq[0].idx() as u8, ksq[1].idx() as u8];
            st.pieces[ply] = piece_count as u8;
            st.meta_computed[ply] = true;
            st.boards[ply] = board;
            st.board_computed[ply] = true;
            st.finny.clear();
        }
        self.meta[ply].slot = [(2 * ply) as u16, (2 * ply + 1) as u16];
        self.meta[ply].computed = [true, true];
        for c in Color::ALL {
            let slot_idx = 2 * ply + c.idx();
            let king = ksq[c.idx()];
            let acc = self.slot_slice_mut(slot_idx);
            add_v3_piece_rows(acc, &board, c, king, net, piece_count);
        }
        let zones = [
            king_zone(Color::White, ksq[0]),
            king_zone(Color::Black, ksq[1]),
        ];
        let st = self.v3.as_mut().expect("stan v3");
        for (c, &zone) in zones.iter().enumerate() {
            let start = (2 * ply + c) * sb;
            let slice = &simd::blocks_as_i16(&self.data[start..start + sb])[..h];
            st.finny.put(c, zone, board, slice);
        }
    }

    /// Ruch z `ply` na `ply + 1`: zapamiętuje zmiany (liczone dopiero przy ocenie).
    #[inline]
    pub fn apply(&mut self, ply: usize, delta: &Delta, _net: &Network) {
        self.meta[ply + 1].pending = *delta;
        self.meta[ply + 1].computed = [false, false];
        let n_sub = u8::from(delta.sub[0].is_some()) + u8::from(delta.sub[1].is_some());
        let n_add = u8::from(delta.add[0].is_some()) + u8::from(delta.add[1].is_some());
        self.meta[ply + 1].pieces = self.meta[ply]
            .pieces
            .saturating_sub(n_sub)
            .saturating_add(n_add);
        if let Some(st) = &mut self.v3 {
            st.meta_computed[ply + 1] = false;
            st.board_computed[ply + 1] = false;
        }
    }

    /// Ruch zerowy: akumulator bez zmian (pusta lista zmian = współdzielony slot bez kopii).
    #[inline]
    pub fn copy_up(&mut self, ply: usize) {
        self.meta[ply + 1].pending = Delta::default();
        self.meta[ply + 1].computed = [false, false];
        self.meta[ply + 1].pieces = self.meta[ply].pieces;
        if let Some(st) = &mut self.v3 {
            st.meta_computed[ply + 1] = false;
            st.board_computed[ply + 1] = false;
        }
    }

    /// Ocena w centypionach z perspektywy strony na ruchu `stm` (dolicza akumulator).
    pub fn evaluate(&mut self, ply: usize, stm: Color, net: &Network) -> i32 {
        let small_ok = self.small_for == (net as *const Network as usize, true);
        if small_ok
            && self.fast_pairwise
            && ply > 0
            && self.meta[ply].computed == [false, false]
            && {
                if self.meta[ply - 1].computed != [true, true] {
                    // Rodzic bywa niepoliczony (szach, ruch zerowy, eval z TT): dolicz go,
                    // żeby dziecko i tak poszło szybką fuzją zamiast osobnym dotem.
                    let d = self.meta[ply].pending;
                    if matches!(
                        (d.add, d.sub),
                        ([Some(_), None], [Some(_), None]) | ([Some(_), None], [Some(_), Some(_)])
                    ) {
                        self.update(ply - 1, net);
                    }
                }
                self.meta[ply - 1].computed == [true, true]
            }
        {
            let d = self.meta[ply].pending;
            if let ([Some(a), None], [Some(s1), sub2]) = (d.add, d.sub) {
                let h = self.hidden;
                let h2 = h / 2;
                let sb = self.stride_blocks;
                let src_w = self.meta[ply - 1].slot[0] as usize;
                let src_b = self.meta[ply - 1].slot[1] as usize;
                let dst_base = 2 * ply;
                let (lo, hi) = self.data.split_at_mut(dst_base * sb);
                let (hi_w, hi_b) = hi.split_at_mut(sb);
                let from_w = &simd::blocks_as_i16(&lo[src_w * sb..(src_w + 1) * sb])[..h];
                let from_b = &simd::blocks_as_i16(&lo[src_b * sb..(src_b + 1) * sb])[..h];
                let to_w = &mut simd::blocks_as_i16_mut(hi_w)[..h];
                let to_b = &mut simd::blocks_as_i16_mut(&mut hi_b[..sb])[..h];
                let row = |c: Color, (piece, sq): (Piece, Square)| {
                    let f = feature(c, piece, sq) * h;
                    &net.w0[f..f + h]
                };
                let (w1, bias) = if let Some(v) = &net.v4 {
                    let k =
                        output_bucket(usize::from(self.meta[ply].pieces)).min(OUTPUT_BUCKETS - 1);
                    (&v.w1[k * h..(k + 1) * h], v.b1[k])
                } else {
                    (&net.w1[..h], net.b1)
                };
                let (w1_w, w1_b) = if stm == Color::White {
                    (&w1[..h2], &w1[h2..h])
                } else {
                    (&w1[h2..h], &w1[..h2])
                };
                let sum = match sub2 {
                    None => {
                        simd::add1_sub1_and_pairwise_dot_one(
                            to_w,
                            from_w,
                            row(Color::White, a),
                            row(Color::White, s1),
                            w1_w,
                            net.qa,
                        ) + simd::add1_sub1_and_pairwise_dot_one(
                            to_b,
                            from_b,
                            row(Color::Black, a),
                            row(Color::Black, s1),
                            w1_b,
                            net.qa,
                        )
                    }
                    Some(s2) => {
                        simd::add1_sub2_and_pairwise_dot_one(
                            to_w,
                            from_w,
                            row(Color::White, a),
                            row(Color::White, s1),
                            row(Color::White, s2),
                            w1_w,
                            net.qa,
                        ) + simd::add1_sub2_and_pairwise_dot_one(
                            to_b,
                            from_b,
                            row(Color::Black, a),
                            row(Color::Black, s1),
                            row(Color::Black, s2),
                            w1_b,
                            net.qa,
                        )
                    }
                };
                self.meta[ply].slot = [dst_base as u16, (dst_base + 1) as u16];
                self.meta[ply].computed = [true, true];
                return net.finish_with_bias(sum, bias);
            }
        }
        self.update(ply, net);
        let bucket = if net.has_output_buckets() {
            output_bucket(usize::from(self.meta[ply].pieces))
        } else {
            0
        };
        let (us, them) = (self.get(ply, stm), self.get(ply, !stm));
        // Szybka ścieżka tylko dla sieci sprawdzonej przy `refresh` (ten sam adres).
        if small_ok {
            net.output_small_with_bucket(us, them, bucket)
        } else {
            net.output_with_bucket(us, them, bucket)
        }
    }
}

#[inline(always)]
fn apply_delta_rows(
    to: &mut [i16],
    from: &[i16],
    add: [Option<&[i16]>; 2],
    sub: [Option<&[i16]>; 2],
) {
    match (add, sub) {
        ([Some(a), None], [Some(s), None]) => simd::add1_sub1(to, from, a, s),
        ([Some(a), None], [Some(s1), Some(s2)]) => simd::add1_sub2(to, from, a, s1, s2),
        ([Some(a1), Some(a2)], [Some(s1), Some(s2)]) => simd::add2_sub2(to, from, a1, a2, s1, s2),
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
    /// Blok 32 elementów `i16` (64 bajty) wyrównany do granicy linii cache.
    #[repr(C, align(64))]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Align64I16(pub [i16; 32]);

    #[inline]
    pub fn blocks_as_i16(b: &[Align64I16]) -> &[i16] {
        // SAFETY: Align64I16 to #[repr(C)] nad [i16; 32] bez paddingu.
        unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<i16>(), b.len() * 32) }
    }

    #[inline]
    pub fn blocks_as_i16_mut(b: &mut [Align64I16]) -> &mut [i16] {
        // SAFETY: Align64I16 to #[repr(C)] nad [i16; 32] bez paddingu.
        unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<i16>(), b.len() * 32) }
    }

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

    /// v3: iloczyny CReLU połów akumulatora: `out[j] = clamp(us[j],0,QA) * clamp(us[j+half],0,QA)`,
    /// `out[half+j] = clamp(them[j],0,QA) * clamp(them[j+half],0,QA)` (jednostka QA²).
    #[inline(always)]
    fn v3_pairwise_products_impl(us: &[i16], them: &[i16], half: usize, qa: i32, out: &mut [i32]) {
        let qa = i64::from(qa.max(0));
        for j in 0..half {
            let a = i64::from(us[j]).clamp(0, qa);
            let b = i64::from(us[j + half]).clamp(0, qa);
            out[j] = (a * b) as i32;
            let c = i64::from(them[j]).clamp(0, qa);
            let d = i64::from(them[j + half]).clamp(0, qa);
            out[half + j] = (c * d) as i32;
        }
    }

    /// v3: dokładny iloczyn skalarny `i32 × i16 -> i64` (suma bez przepełnień w i64).
    #[inline(always)]
    fn dot_i32_i16_impl(a: &[i32], w: &[i16]) -> i64 {
        let n = a.len().min(w.len());
        let mut sum: i64 = 0;
        for i in 0..n {
            sum += i64::from(a[i]) * i64::from(w[i]);
        }
        sum
    }

    /// v3: wszystkie 16 wyjść L1 z jednego przebiegu (dokładny wzór jak w `output_v3`);
    /// `w1` w układzie wyjściowym (`w1[o*h + i]`).
    #[inline(always)]
    fn v3_l1_dots_small_impl(
        us: &[i16],
        them: &[i16],
        half: usize,
        qa: i32,
        w1: &[i16],
        out: &mut [i64; crate::L1],
    ) {
        let h = 2 * half;
        let qa = i64::from(qa.clamp(0, 255));
        for o in 0..crate::L1 {
            let row = &w1[o * h..(o + 1) * h];
            let mut sum = 0i64;
            for j in 0..half {
                let a = i64::from(us[j]).clamp(0, qa);
                let b = i64::from(us[j + half]).clamp(0, qa);
                sum += a * b * i64::from(row[j]);
                let c = i64::from(them[j]).clamp(0, qa);
                let d = i64::from(them[j + half]).clamp(0, qa);
                sum += c * d * i64::from(row[half + j]);
            }
            out[o] = sum;
        }
    }

    /// v3 L2: 32 doty `a1 · w2[o]` (ścieżka małych aktywacji `0..=s`, `s <= 32385`).
    #[inline(always)]
    fn v3_l2_dots_small_impl(a1: &[i16; crate::L1], w2: &[i16], out: &mut [i64; crate::L2]) {
        for o in 0..crate::L2 {
            out[o] = dot_i16_i16_impl(a1, &w2[o * crate::L1..(o + 1) * crate::L1]);
        }
    }

    /// v3 L2: jak [`v3_l2_dots_small_impl`], ale wynik w `i32` (mieści się dla małych wag).
    #[inline(always)]
    fn v3_l2_dots_small_i32_impl(a1: &[i16; crate::L1], w2: &[i16], out: &mut [i32; crate::L2]) {
        for (o, slot) in out.iter_mut().enumerate() {
            *slot = dot_i16_i16_impl(a1, &w2[o * crate::L1..(o + 1) * crate::L1]) as i32;
        }
    }

    /// Dokładny SCReLU dla `S = 16320` na `i32`: `clamp(z,0,16320)^2 / 16320`.
    #[inline(always)]
    fn v3_screlu_s16320_impl(inputs: &[i32], out: &mut [i16]) {
        let n = inputs.len().min(out.len());
        for o in 0..n {
            let y = crate::v3_clamp_units(i64::from(inputs[o]), 16320);
            out[o] = ((y * y) / 16320) as i16;
        }
    }

    /// L2 (`L2 = 32`, `L1 = 16`) dla `QA = 255, QB = 64` z SCReLU: dokładny fallback i64.
    #[inline(always)]
    fn v3_l2_screlu_qa255_qb64_impl(
        a1: &[i16; crate::L1],
        w2: &[i16],
        b2: &[i32; crate::L2],
        out: &mut [i16; crate::L2],
    ) {
        for o in 0..crate::L2 {
            let dot = dot_i16_i16_impl(a1, &w2[o * crate::L1..(o + 1) * crate::L1]);
            let z = dot / 64 + i64::from(b2[o]);
            let y = crate::v3_clamp_units(z, 16320);
            out[o] = ((y * y) / 16320) as i16;
        }
    }

    /// Ogon `v3_l1_dots_small` (wejścia `start..half`) doliczany dokładnie w i64
    /// z wierszowego `w1`.
    #[inline(always)]
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    fn v3_l1_dots_tail(
        us: &[i16],
        them: &[i16],
        half: usize,
        qa: i32,
        w1: &[i16],
        start: usize,
        out: &mut [i64; crate::L1],
    ) {
        if start >= half {
            return;
        }
        let h = 2 * half;
        let qa64 = i64::from(qa.clamp(0, 255));
        for o in 0..crate::L1 {
            let row = &w1[o * h..(o + 1) * h];
            let mut tail = 0i64;
            for j in start..half {
                let a = i64::from(us[j]).clamp(0, qa64);
                let b = i64::from(us[j + half]).clamp(0, qa64);
                tail += a * b * i64::from(row[j]);
                let c = i64::from(them[j]).clamp(0, qa64);
                let d = i64::from(them[j + half]).clamp(0, qa64);
                tail += c * d * i64::from(row[half + j]);
            }
            out[o] += tail;
        }
    }

    /// Ogon spakowanego jądra L1: liczy `(p - 32768)·w` (`p = clamp·clamp`) i na końcu
    /// dodaje `w1_corr = 32768·Σw`, więc wynik równa się dokładnie `Σ p·w`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn v3_l1_dots_tail_off(
        us: &[i16],
        them: &[i16],
        half: usize,
        qa: i32,
        w1: &[i16],
        start: usize,
        w1_corr: &[i64; crate::L1],
        out: &mut [i64; crate::L1],
    ) {
        let h = 2 * half;
        let qa64 = i64::from(qa.clamp(0, 255));
        for o in 0..crate::L1 {
            let mut tail = 0i64;
            if start < half {
                let row = &w1[o * h..(o + 1) * h];
                for j in start..half {
                    let a = i64::from(us[j]).clamp(0, qa64);
                    let b = i64::from(us[j + half]).clamp(0, qa64);
                    tail += (a * b - 32768) * i64::from(row[j]);
                    let c = i64::from(them[j]).clamp(0, qa64);
                    let d = i64::from(them[j + half]).clamp(0, qa64);
                    tail += (c * d - 32768) * i64::from(row[half + j]);
                }
            }
            out[o] += tail + w1_corr[o];
        }
    }

    /// v3: dokładny iloczyn skalarny `i16 × i16 -> i64` (dowolne wartości `i16`).
    #[inline(always)]
    fn dot_i16_i16_impl(a: &[i16], w: &[i16]) -> i64 {
        let n = a.len().min(w.len());
        let mut sum = 0i64;
        for i in 0..n {
            sum += i64::from(a[i]) * i64::from(w[i]);
        }
        sum
    }

    /// `to = base + Σ rows` modulo 2^16 (długości przycinane do najkrótszej).
    #[inline(always)]
    fn sum_rows_impl(to: &mut [i16], base: &[i16], rows: &[&[i16]]) {
        let mut n = to.len().min(base.len());
        for r in rows {
            n = n.min(r.len());
        }
        for i in 0..n {
            let mut v = base[i];
            for r in rows {
                v = v.wrapping_add(r[i]);
            }
            to[i] = v;
        }
    }

    /// `acc = acc + Σ adds - Σ subs` modulo 2^16 (w miejscu, przycinane do najkrótszej).
    #[inline(always)]
    fn add_sub_rows_inplace_impl(acc: &mut [i16], adds: &[&[i16]], subs: &[&[i16]]) {
        let mut n = acc.len();
        for r in adds.iter().chain(subs.iter()) {
            n = n.min(r.len());
        }
        for i in 0..n {
            let mut v = acc[i];
            for r in adds {
                v = v.wrapping_add(r[i]);
            }
            for r in subs {
                v = v.wrapping_sub(r[i]);
            }
            acc[i] = v;
        }
    }

    /// `dst = acc = acc + Σ adds - Σ subs` modulo 2^16 w jednym przebiegu.
    #[inline(always)]
    fn add_sub_rows_inplace_copy_impl(
        acc: &mut [i16],
        dst: &mut [i16],
        adds: &[&[i16]],
        subs: &[&[i16]],
    ) {
        let mut n = acc.len().min(dst.len());
        for r in adds.iter().chain(subs.iter()) {
            n = n.min(r.len());
        }
        for i in 0..n {
            let mut v = acc[i];
            for r in adds {
                v = v.wrapping_add(r[i]);
            }
            for r in subs {
                v = v.wrapping_sub(r[i]);
            }
            acc[i] = v;
            dst[i] = v;
        }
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

        /// Bufor `p'` wyrównany do 32 B (brak dzielenia linii cache przez `vmovdqu`).
        #[repr(C, align(32))]
        struct Align32<T>(T);

        // SysV calling convention on every OS (declared `extern "sysv64"` below); `.type`/`.size`
        // exist only in ELF, so they are left out on Windows (COFF).
        #[cfg(not(windows))]
        macro_rules! elf_only {
            ($($s:literal),*) => { concat!($($s),*) };
        }
        #[cfg(windows)]
        macro_rules! elf_only {
            ($($s:literal),*) => {
                ""
            };
        }

        std::arch::global_asm!(
            ".text\n.p2align 4\n.globl __pznn_v3_l1_block8_asm\n",
            elf_only!(".type __pznn_v3_l1_block8_asm, @function\n"),
            r#"
__pznn_v3_l1_block8_asm:
    vpxor ymm0, ymm0, ymm0
    vpxor ymm1, ymm1, ymm1
    vpxor ymm2, ymm2, ymm2
    vpxor ymm3, ymm3, ymm3
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    test r8, r8
    jz .Lpznn_done
    mov r10, r8
.Lpznn_p0:
    vmovdqu ymm8, [rdi]
    vpmovsxbw ymm9, [rdx]
    vpmovsxbw ymm10, [rdx + 16]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm0, ymm0, ymm9
    vpaddd ymm1, ymm1, ymm10
    vpmovsxbw ymm9, [rdx + 32]
    vpmovsxbw ymm10, [rdx + 48]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm2, ymm2, ymm9
    vpaddd ymm3, ymm3, ymm10
    vpmovsxbw ymm9, [rdx + 64]
    vpmovsxbw ymm10, [rdx + 80]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm4, ymm4, ymm9
    vpaddd ymm5, ymm5, ymm10
    vpmovsxbw ymm9, [rdx + 96]
    vpmovsxbw ymm10, [rdx + 112]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm6, ymm6, ymm9
    vpaddd ymm7, ymm7, ymm10
    add rdi, 32
    add rdx, 128
    dec r8
    jnz .Lpznn_p0
    mov rdi, rsi
    mov rdx, rcx
    mov r8, r10
.Lpznn_p1:
    vmovdqu ymm8, [rdi]
    vpmovsxbw ymm9, [rdx]
    vpmovsxbw ymm10, [rdx + 16]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm0, ymm0, ymm9
    vpaddd ymm1, ymm1, ymm10
    vpmovsxbw ymm9, [rdx + 32]
    vpmovsxbw ymm10, [rdx + 48]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm2, ymm2, ymm9
    vpaddd ymm3, ymm3, ymm10
    vpmovsxbw ymm9, [rdx + 64]
    vpmovsxbw ymm10, [rdx + 80]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm4, ymm4, ymm9
    vpaddd ymm5, ymm5, ymm10
    vpmovsxbw ymm9, [rdx + 96]
    vpmovsxbw ymm10, [rdx + 112]
    vpmaddwd ymm9, ymm9, ymm8
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm6, ymm6, ymm9
    vpaddd ymm7, ymm7, ymm10
    add rdi, 32
    add rdx, 128
    dec r8
    jnz .Lpznn_p1
.Lpznn_done:
    vmovdqu [r9], ymm0
    vmovdqu [r9 + 32], ymm1
    vmovdqu [r9 + 64], ymm2
    vmovdqu [r9 + 96], ymm3
    vmovdqu [r9 + 128], ymm4
    vmovdqu [r9 + 160], ymm5
    vmovdqu [r9 + 192], ymm6
    vmovdqu [r9 + 224], ymm7
    vzeroupper
    ret
"#,
            elf_only!(".size __pznn_v3_l1_block8_asm, .-__pznn_v3_l1_block8_asm\n"),
        );

        unsafe extern "sysv64" {
            fn __pznn_v3_l1_block8_asm(
                pp0: *const i16,
                pp1: *const i16,
                w0: *const i8,
                w1: *const i8,
                chunks: usize,
                out: *mut u8,
            );
        }

        /// Wstępne `p' = clamp(a)·clamp(b) - 32768` (jako i16) dla `vec_len` wejść.
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn v3_l1_precompute_p(
            p_first: *const i16,
            p_second: *const i16,
            vec_len: usize,
            qa: i32,
            pp: *mut i16,
        ) {
            let zero = _mm256_setzero_si256();
            let gora = _mm256_set1_epi16(qa.clamp(0, 255) as i16);
            let sign = _mm256_set1_epi16(i16::MIN);
            let mut j = 0usize;
            while j < vec_len {
                // SAFETY: j + 16 <= vec_len <= half; oba offsety mieszczą się w 2*half.
                unsafe {
                    let x = _mm256_loadu_si256(p_first.add(j).cast());
                    let c1 = _mm256_min_epi16(_mm256_max_epi16(x, zero), gora);
                    let y = _mm256_loadu_si256(p_second.add(j).cast());
                    let c2 = _mm256_min_epi16(_mm256_max_epi16(y, zero), gora);
                    let p = _mm256_xor_si256(_mm256_mullo_epi16(c1, c2), sign);
                    _mm256_storeu_si256(pp.add(j).cast(), p);
                }
                j += 16;
            }
        }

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
            let n = us_a.len();
            let wektory = n / 16;
            // Fuzja obu perspektyw w 4 niezależne akumulatory i32 (dla H <= 2048).
            // Maks. wartość toru i32: 32 * 2 * 255 * 255 * 127 = 528_482_400 < i32::MAX.
            if us_b.len() == n
                && w_us.len() == n
                && them_a.len() == n
                && them_b.len() == n
                && w_them.len() == n
                && wektory <= 64
            {
                let zero = _mm256_setzero_si256();
                let gora = _mm256_set1_epi16(qa.clamp(0, 255) as i16);
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();
                let vec_n = wektory * 16;
                for (a, b, w) in [(us_a, us_b, w_us), (them_a, them_b, w_them)] {
                    let (pa, pb, pw) = (a.as_ptr(), b.as_ptr(), w.as_ptr());
                    let mut i = 0usize;
                    while i + 64 <= vec_n {
                        // SAFETY: i + 64 <= vec_n <= n.
                        unsafe {
                            let m0 = pairwise_madd_step(pa, pb, pw, i, zero, gora);
                            let m1 = pairwise_madd_step(pa, pb, pw, i + 16, zero, gora);
                            let m2 = pairwise_madd_step(pa, pb, pw, i + 32, zero, gora);
                            let m3 = pairwise_madd_step(pa, pb, pw, i + 48, zero, gora);
                            acc0 = _mm256_add_epi32(acc0, m0);
                            acc1 = _mm256_add_epi32(acc1, m1);
                            acc2 = _mm256_add_epi32(acc2, m2);
                            acc3 = _mm256_add_epi32(acc3, m3);
                        }
                        i += 64;
                    }
                    while i < vec_n {
                        // SAFETY: i + 16 <= vec_n <= n.
                        acc0 = _mm256_add_epi32(acc0, unsafe {
                            pairwise_madd_step(pa, pb, pw, i, zero, gora)
                        });
                        i += 16;
                    }
                }
                // Rozszerzamy s01 i s23 do i64 osobno (bez ryzyka przepełnienia przy wektory=64).
                let s01 = _mm256_add_epi32(acc0, acc1);
                let s23 = _mm256_add_epi32(acc2, acc3);
                let sum01 = _mm256_add_epi64(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(s01)),
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(s01)),
                );
                let sum23 = _mm256_add_epi64(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(s23)),
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(s23)),
                );
                let vsum = _mm256_add_epi64(sum01, sum23);
                let mut tory = [0i64; 4];
                // SAFETY: zapis 32 bajtów do tablicy 4 × i64.
                unsafe { _mm256_storeu_si256(tory.as_mut_ptr().cast(), vsum) };
                let mut sum = tory[0] + tory[1] + tory[2] + tory[3];
                if vec_n < n {
                    sum += super::pairwise_dot_small_impl(
                        &us_a[vec_n..n],
                        &us_b[vec_n..n],
                        &w_us[vec_n..n],
                        qa,
                    );
                    sum += super::pairwise_dot_small_impl(
                        &them_a[vec_n..n],
                        &them_b[vec_n..n],
                        &w_them[vec_n..n],
                        qa,
                    );
                }
                return sum;
            }
            unsafe {
                pairwise_dot_small_inner(us_a, us_b, w_us, qa)
                    + pairwise_dot_small_inner(them_a, them_b, w_them, qa)
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn add1_sub1(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16]) {
            let n = to.len().min(from.len()).min(a.len()).min(s.len());
            let (mut pt, mut pf, mut pa, mut ps) =
                (to.as_mut_ptr(), from.as_ptr(), a.as_ptr(), s.as_ptr());
            let mut i = 0usize;
            if n >= 128 {
                let cnt = n / 128;
                i = cnt * 128;
                // SAFETY: cnt * 128 <= n; `to` nie zachodzi na slice'y wejściowe.
                unsafe {
                    std::arch::asm!(
                        "2:",
                        "vmovdqu ymm0, [{pf}]",
                        "vmovdqu ymm1, [{pf} + 32]",
                        "vmovdqu ymm2, [{pf} + 64]",
                        "vmovdqu ymm3, [{pf} + 96]",
                        "vmovdqu ymm4, [{pf} + 128]",
                        "vmovdqu ymm5, [{pf} + 160]",
                        "vmovdqu ymm6, [{pf} + 192]",
                        "vmovdqu ymm7, [{pf} + 224]",
                        "vpaddw ymm0, ymm0, [{pa}]",
                        "vpaddw ymm1, ymm1, [{pa} + 32]",
                        "vpaddw ymm2, ymm2, [{pa} + 64]",
                        "vpaddw ymm3, ymm3, [{pa} + 96]",
                        "vpaddw ymm4, ymm4, [{pa} + 128]",
                        "vpaddw ymm5, ymm5, [{pa} + 160]",
                        "vpaddw ymm6, ymm6, [{pa} + 192]",
                        "vpaddw ymm7, ymm7, [{pa} + 224]",
                        "vpsubw ymm0, ymm0, [{ps}]",
                        "vpsubw ymm1, ymm1, [{ps} + 32]",
                        "vpsubw ymm2, ymm2, [{ps} + 64]",
                        "vpsubw ymm3, ymm3, [{ps} + 96]",
                        "vpsubw ymm4, ymm4, [{ps} + 128]",
                        "vpsubw ymm5, ymm5, [{ps} + 160]",
                        "vpsubw ymm6, ymm6, [{ps} + 192]",
                        "vpsubw ymm7, ymm7, [{ps} + 224]",
                        "vmovdqu [{pt}], ymm0",
                        "vmovdqu [{pt} + 32], ymm1",
                        "vmovdqu [{pt} + 64], ymm2",
                        "vmovdqu [{pt} + 96], ymm3",
                        "vmovdqu [{pt} + 128], ymm4",
                        "vmovdqu [{pt} + 160], ymm5",
                        "vmovdqu [{pt} + 192], ymm6",
                        "vmovdqu [{pt} + 224], ymm7",
                        "add {pt}, 256",
                        "add {pf}, 256",
                        "add {pa}, 256",
                        "add {ps}, 256",
                        "sub {cnt}, 1",
                        "jnz 2b",
                        pt = inout(reg) pt,
                        pf = inout(reg) pf,
                        pa = inout(reg) pa,
                        ps = inout(reg) ps,
                        cnt = inout(reg) cnt => _,
                        out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                        out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                        options(nostack),
                    );
                }
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let vf = _mm256_loadu_si256(pf.cast());
                    let va = _mm256_loadu_si256(pa.cast());
                    let vs = _mm256_loadu_si256(ps.cast());
                    let vr = _mm256_sub_epi16(_mm256_add_epi16(vf, va), vs);
                    _mm256_storeu_si256(pt.cast(), vr);
                    pt = pt.add(16);
                    pf = pf.add(16);
                    pa = pa.add(16);
                    ps = ps.add(16);
                }
                i += 16;
            }
            if i < n {
                super::add1_sub1_impl(&mut to[i..n], &from[i..n], &a[i..n], &s[i..n]);
            }
        }

        /// Fuzja `to = from + a - s` oraz `Σ clamp(to[i]) * clamp(to[i + half]) * w[i]`
        /// dla jednej perspektywy (`half % 32 == 0`, `32 <= half <= 2048`).
        #[target_feature(enable = "avx2")]
        pub unsafe fn add1_sub1_and_pairwise_dot_one(
            to: &mut [i16],
            from: &[i16],
            a: &[i16],
            s: &[i16],
            w: &[i16],
            qa: i32,
        ) -> i64 {
            let half = to.len() / 2;
            debug_assert!(
                to.len() == 2 * half
                    && from.len() >= 2 * half
                    && a.len() >= 2 * half
                    && s.len() >= 2 * half
                    && w.len() >= half
                    && half >= 32
                    && half.is_multiple_of(32)
                    && half <= 2048
            );
            let pt = to.as_mut_ptr();
            let pf = from.as_ptr();
            let pa = a.as_ptr();
            let ps = s.as_ptr();
            let pw = w.as_ptr();
            let h2_bytes = half * 2;
            let cnt = half / 32;
            let top = qa.clamp(0, 255);
            let acc0: __m256i;
            let acc1: __m256i;
            // SAFETY: sprawdzone `half >= 32`, `half % 32 == 0`, `half <= 2048`,
            // bufory mają co najmniej `2 * half` (i `half` dla `w`).
            unsafe {
                std::arch::asm!(
                    "vpxor ymm12, ymm12, ymm12",
                    "vmovd xmm13, {top:e}",
                    "vpbroadcastw ymm13, xmm13",
                    "vpxor ymm14, ymm14, ymm14",
                    "vpxor ymm15, ymm15, ymm15",
                    "2:",
                    "vmovdqu ymm0, [{pf}]",
                    "vpaddw ymm0, ymm0, [{pa}]",
                    "vpsubw ymm0, ymm0, [{ps}]",
                    "vmovdqu [{pt}], ymm0",
                    "vmovdqu ymm1, [{pf} + 32]",
                    "vpaddw ymm1, ymm1, [{pa} + 32]",
                    "vpsubw ymm1, ymm1, [{ps} + 32]",
                    "vmovdqu [{pt} + 32], ymm1",
                    "vmovdqu ymm2, [{pf} + {h2}]",
                    "vpaddw ymm2, ymm2, [{pa} + {h2}]",
                    "vpsubw ymm2, ymm2, [{ps} + {h2}]",
                    "vmovdqu [{pt} + {h2}], ymm2",
                    "vmovdqu ymm3, [{pf} + {h2} + 32]",
                    "vpaddw ymm3, ymm3, [{pa} + {h2} + 32]",
                    "vpsubw ymm3, ymm3, [{ps} + {h2} + 32]",
                    "vmovdqu [{pt} + {h2} + 32], ymm3",
                    "vpmaxsw ymm0, ymm0, ymm12",
                    "vpminsw ymm0, ymm0, ymm13",
                    "vpmaxsw ymm2, ymm2, ymm12",
                    "vpminsw ymm2, ymm2, ymm13",
                    "vpmullw ymm2, ymm2, [{pw}]",
                    "vpmaddwd ymm0, ymm0, ymm2",
                    "vpaddd ymm14, ymm14, ymm0",
                    "vpmaxsw ymm1, ymm1, ymm12",
                    "vpminsw ymm1, ymm1, ymm13",
                    "vpmaxsw ymm3, ymm3, ymm12",
                    "vpminsw ymm3, ymm3, ymm13",
                    "vpmullw ymm3, ymm3, [{pw} + 32]",
                    "vpmaddwd ymm1, ymm1, ymm3",
                    "vpaddd ymm15, ymm15, ymm1",
                    "add {pt}, 64",
                    "add {pf}, 64",
                    "add {pa}, 64",
                    "add {ps}, 64",
                    "add {pw}, 64",
                    "sub {cnt}, 1",
                    "jnz 2b",
                    pt = inout(reg) pt => _,
                    pf = inout(reg) pf => _,
                    pa = inout(reg) pa => _,
                    ps = inout(reg) ps => _,
                    pw = inout(reg) pw => _,
                    h2 = in(reg) h2_bytes,
                    cnt = inout(reg) cnt => _,
                    top = in(reg) top,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm12") _, out("ymm13") _,
                    out("ymm14") acc0,
                    out("ymm15") acc1,
                    options(nostack),
                );
            }
            let sum0 = _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc0)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc0)),
            );
            let sum1 = _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc1)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc1)),
            );
            let vsum = _mm256_add_epi64(sum0, sum1);
            let mut tory = [0i64; 4];
            // SAFETY: zapis 32 bajtów do tablicy 4 × i64.
            unsafe { _mm256_storeu_si256(tory.as_mut_ptr().cast(), vsum) };
            tory[0] + tory[1] + tory[2] + tory[3]
        }

        /// Fuzja `to = from + a - s1 - s2` oraz `Σ clamp(to[i]) * clamp(to[i + half]) * w[i]`
        /// dla jednej perspektywy (`half % 32 == 0`, `32 <= half <= 2048`).
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn add1_sub2_and_pairwise_dot_one(
            to: &mut [i16],
            from: &[i16],
            a: &[i16],
            s1: &[i16],
            s2: &[i16],
            w: &[i16],
            qa: i32,
        ) -> i64 {
            let half = to.len() / 2;
            debug_assert!(
                to.len() == 2 * half
                    && from.len() >= 2 * half
                    && a.len() >= 2 * half
                    && s1.len() >= 2 * half
                    && s2.len() >= 2 * half
                    && w.len() >= half
                    && half >= 32
                    && half.is_multiple_of(32)
                    && half <= 2048
            );
            let pt = to.as_mut_ptr();
            let pf = from.as_ptr();
            let pa = a.as_ptr();
            let ps1 = s1.as_ptr();
            let ps2 = s2.as_ptr();
            let pw = w.as_ptr();
            let h2_bytes = half * 2;
            let cnt = half / 32;
            let top = qa.clamp(0, 255);
            let acc0: __m256i;
            let acc1: __m256i;
            // SAFETY: jak w `add1_sub1_and_pairwise_dot_one`.
            unsafe {
                std::arch::asm!(
                    "vpxor ymm12, ymm12, ymm12",
                    "vmovd xmm13, {top:e}",
                    "vpbroadcastw ymm13, xmm13",
                    "vpxor ymm14, ymm14, ymm14",
                    "vpxor ymm15, ymm15, ymm15",
                    "2:",
                    "vmovdqu ymm0, [{pf}]",
                    "vpaddw ymm0, ymm0, [{pa}]",
                    "vpsubw ymm0, ymm0, [{ps1}]",
                    "vpsubw ymm0, ymm0, [{ps2}]",
                    "vmovdqu [{pt}], ymm0",
                    "vmovdqu ymm1, [{pf} + 32]",
                    "vpaddw ymm1, ymm1, [{pa} + 32]",
                    "vpsubw ymm1, ymm1, [{ps1} + 32]",
                    "vpsubw ymm1, ymm1, [{ps2} + 32]",
                    "vmovdqu [{pt} + 32], ymm1",
                    "vmovdqu ymm2, [{pf} + {h2}]",
                    "vpaddw ymm2, ymm2, [{pa} + {h2}]",
                    "vpsubw ymm2, ymm2, [{ps1} + {h2}]",
                    "vpsubw ymm2, ymm2, [{ps2} + {h2}]",
                    "vmovdqu [{pt} + {h2}], ymm2",
                    "vmovdqu ymm3, [{pf} + {h2} + 32]",
                    "vpaddw ymm3, ymm3, [{pa} + {h2} + 32]",
                    "vpsubw ymm3, ymm3, [{ps1} + {h2} + 32]",
                    "vpsubw ymm3, ymm3, [{ps2} + {h2} + 32]",
                    "vmovdqu [{pt} + {h2} + 32], ymm3",
                    "vpmaxsw ymm0, ymm0, ymm12",
                    "vpminsw ymm0, ymm0, ymm13",
                    "vpmaxsw ymm2, ymm2, ymm12",
                    "vpminsw ymm2, ymm2, ymm13",
                    "vpmullw ymm2, ymm2, [{pw}]",
                    "vpmaddwd ymm0, ymm0, ymm2",
                    "vpaddd ymm14, ymm14, ymm0",
                    "vpmaxsw ymm1, ymm1, ymm12",
                    "vpminsw ymm1, ymm1, ymm13",
                    "vpmaxsw ymm3, ymm3, ymm12",
                    "vpminsw ymm3, ymm3, ymm13",
                    "vpmullw ymm3, ymm3, [{pw} + 32]",
                    "vpmaddwd ymm1, ymm1, ymm3",
                    "vpaddd ymm15, ymm15, ymm1",
                    "add {pt}, 64",
                    "add {pf}, 64",
                    "add {pa}, 64",
                    "add {ps1}, 64",
                    "add {ps2}, 64",
                    "add {pw}, 64",
                    "sub {cnt}, 1",
                    "jnz 2b",
                    pt = inout(reg) pt => _,
                    pf = inout(reg) pf => _,
                    pa = inout(reg) pa => _,
                    ps1 = inout(reg) ps1 => _,
                    ps2 = inout(reg) ps2 => _,
                    pw = inout(reg) pw => _,
                    h2 = in(reg) h2_bytes,
                    cnt = inout(reg) cnt => _,
                    top = in(reg) top,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm12") _, out("ymm13") _,
                    out("ymm14") acc0,
                    out("ymm15") acc1,
                    options(nostack),
                );
            }
            let sum0 = _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc0)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc0)),
            );
            let sum1 = _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc1)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc1)),
            );
            let vsum = _mm256_add_epi64(sum0, sum1);
            let mut tory = [0i64; 4];
            // SAFETY: zapis 32 bajtów do tablicy 4 × i64.
            unsafe { _mm256_storeu_si256(tory.as_mut_ptr().cast(), vsum) };
            tory[0] + tory[1] + tory[2] + tory[3]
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
                // SAFETY: i + 64 <= n, `to` nie zachodzi na slice'y wejściowe.
                unsafe {
                    let f0 = _mm256_loadu_si256(pf.add(i).cast());
                    let a0 = _mm256_loadu_si256(pa.add(i).cast());
                    let s10 = _mm256_loadu_si256(ps1.add(i).cast());
                    let s20 = _mm256_loadu_si256(ps2.add(i).cast());
                    let f1 = _mm256_loadu_si256(pf.add(i + 16).cast());
                    let a1 = _mm256_loadu_si256(pa.add(i + 16).cast());
                    let s11 = _mm256_loadu_si256(ps1.add(i + 16).cast());
                    let s21 = _mm256_loadu_si256(ps2.add(i + 16).cast());
                    let f2 = _mm256_loadu_si256(pf.add(i + 32).cast());
                    let a2 = _mm256_loadu_si256(pa.add(i + 32).cast());
                    let s12 = _mm256_loadu_si256(ps1.add(i + 32).cast());
                    let s22 = _mm256_loadu_si256(ps2.add(i + 32).cast());
                    let f3 = _mm256_loadu_si256(pf.add(i + 48).cast());
                    let a3 = _mm256_loadu_si256(pa.add(i + 48).cast());
                    let s13 = _mm256_loadu_si256(ps1.add(i + 48).cast());
                    let s23 = _mm256_loadu_si256(ps2.add(i + 48).cast());
                    let r0 = _mm256_sub_epi16(_mm256_add_epi16(f0, a0), _mm256_add_epi16(s10, s20));
                    let r1 = _mm256_sub_epi16(_mm256_add_epi16(f1, a1), _mm256_add_epi16(s11, s21));
                    let r2 = _mm256_sub_epi16(_mm256_add_epi16(f2, a2), _mm256_add_epi16(s12, s22));
                    let r3 = _mm256_sub_epi16(_mm256_add_epi16(f3, a3), _mm256_add_epi16(s13, s23));
                    _mm256_storeu_si256(pt.add(i).cast(), r0);
                    _mm256_storeu_si256(pt.add(i + 16).cast(), r1);
                    _mm256_storeu_si256(pt.add(i + 32).cast(), r2);
                    _mm256_storeu_si256(pt.add(i + 48).cast(), r3);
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
                // SAFETY: i + 64 <= n, `to` nie zachodzi na slice'y wejściowe.
                unsafe {
                    let f0 = _mm256_loadu_si256(pf.add(i).cast());
                    let a10 = _mm256_loadu_si256(pa1.add(i).cast());
                    let a20 = _mm256_loadu_si256(pa2.add(i).cast());
                    let s10 = _mm256_loadu_si256(ps1.add(i).cast());
                    let s20 = _mm256_loadu_si256(ps2.add(i).cast());
                    let r0 = _mm256_sub_epi16(
                        _mm256_add_epi16(f0, _mm256_add_epi16(a10, a20)),
                        _mm256_add_epi16(s10, s20),
                    );
                    let f1 = _mm256_loadu_si256(pf.add(i + 16).cast());
                    let a11 = _mm256_loadu_si256(pa1.add(i + 16).cast());
                    let a21 = _mm256_loadu_si256(pa2.add(i + 16).cast());
                    let s11 = _mm256_loadu_si256(ps1.add(i + 16).cast());
                    let s21 = _mm256_loadu_si256(ps2.add(i + 16).cast());
                    let r1 = _mm256_sub_epi16(
                        _mm256_add_epi16(f1, _mm256_add_epi16(a11, a21)),
                        _mm256_add_epi16(s11, s21),
                    );
                    let f2 = _mm256_loadu_si256(pf.add(i + 32).cast());
                    let a12 = _mm256_loadu_si256(pa1.add(i + 32).cast());
                    let a22 = _mm256_loadu_si256(pa2.add(i + 32).cast());
                    let s12 = _mm256_loadu_si256(ps1.add(i + 32).cast());
                    let s22 = _mm256_loadu_si256(ps2.add(i + 32).cast());
                    let r2 = _mm256_sub_epi16(
                        _mm256_add_epi16(f2, _mm256_add_epi16(a12, a22)),
                        _mm256_add_epi16(s12, s22),
                    );
                    let f3 = _mm256_loadu_si256(pf.add(i + 48).cast());
                    let a13 = _mm256_loadu_si256(pa1.add(i + 48).cast());
                    let a23 = _mm256_loadu_si256(pa2.add(i + 48).cast());
                    let s13 = _mm256_loadu_si256(ps1.add(i + 48).cast());
                    let s23 = _mm256_loadu_si256(ps2.add(i + 48).cast());
                    let r3 = _mm256_sub_epi16(
                        _mm256_add_epi16(f3, _mm256_add_epi16(a13, a23)),
                        _mm256_add_epi16(s13, s23),
                    );
                    _mm256_storeu_si256(pt.add(i).cast(), r0);
                    _mm256_storeu_si256(pt.add(i + 16).cast(), r1);
                    _mm256_storeu_si256(pt.add(i + 32).cast(), r2);
                    _mm256_storeu_si256(pt.add(i + 48).cast(), r3);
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

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn v3_pair_step(
            p1: *const i16,
            p2: *const i16,
            off: usize,
            zero: __m256i,
            gora: __m256i,
            out: *mut i32,
            out_off: usize,
        ) {
            // SAFETY: wywołujący gwarantuje off + 16 <= długość wejść i out_off + 16 <= out.
            unsafe {
                let x1 = _mm256_loadu_si256(p1.add(off).cast());
                let x2 = _mm256_loadu_si256(p2.add(off).cast());
                let c1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), gora);
                let c2 = _mm256_min_epi16(_mm256_max_epi16(x2, zero), gora);
                let lo1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c1));
                let lo2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c2));
                let hi1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(c1));
                let hi2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(c2));
                let plo = _mm256_mullo_epi32(lo1, lo2);
                let phi = _mm256_mullo_epi32(hi1, hi2);
                _mm256_storeu_si256(out.add(out_off).cast(), plo);
                _mm256_storeu_si256(out.add(out_off + 8).cast(), phi);
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_pairwise_products(
            us: &[i16],
            them: &[i16],
            half: usize,
            qa: i32,
            out: &mut [i32],
        ) {
            let zero = _mm256_setzero_si256();
            let gora = _mm256_set1_epi16(qa.clamp(0, i32::from(i16::MAX)) as i16);
            let pu = us.as_ptr();
            let pt = them.as_ptr();
            let po = out.as_mut_ptr();
            let mut j = 0;
            while j + 16 <= half {
                // SAFETY: j + 16 <= half, więc j+half+16 <= 2*half <= długość wejść.
                unsafe {
                    v3_pair_step(pu, pu.add(half), j, zero, gora, po, j);
                    v3_pair_step(pt, pt.add(half), j, zero, gora, po, half + j);
                }
                j += 16;
            }
            let qa64 = i64::from(qa.max(0));
            for k in j..half {
                let a = i64::from(us[k]).clamp(0, qa64);
                let b = i64::from(us[k + half]).clamp(0, qa64);
                out[k] = (a * b) as i32;
                let c = i64::from(them[k]).clamp(0, qa64);
                let d = i64::from(them[k + half]).clamp(0, qa64);
                out[half + k] = (c * d) as i32;
            }
        }

        #[target_feature(enable = "avx2")]
        pub unsafe fn dot_i32_i16(a: &[i32], w: &[i16]) -> i64 {
            let n = a.len().min(w.len());
            let pa = a.as_ptr();
            let pw = w.as_ptr();
            let mut acc = _mm256_setzero_si256();
            let mut i = 0;
            while i + 8 <= n {
                // SAFETY: i + 8 <= n.
                let va = unsafe { _mm256_loadu_si256(pa.add(i).cast()) };
                let vw16 = unsafe { _mm_loadu_si128(pw.add(i).cast()) };
                let vw = _mm256_cvtepi16_epi32(vw16);
                let even = _mm256_mul_epi32(va, vw);
                let va_odd = _mm256_srli_epi64(va, 32);
                let vw_odd = _mm256_srli_epi64(vw, 32);
                let odd = _mm256_mul_epi32(va_odd, vw_odd);
                acc = _mm256_add_epi64(acc, _mm256_add_epi64(even, odd));
                i += 8;
            }
            let mut lanes = [0i64; 4];
            // SAFETY: zapis 32 bajtów do tablicy 4 × i64.
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc) };
            let sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            sum + super::dot_i32_i16_impl(&a[i..n], &w[i..n])
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn hsum_epi64(v: __m256i) -> i64 {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            let s = _mm_add_epi64(lo, hi);
            let high = _mm_unpackhi_epi64(s, s);
            _mm_cvtsi128_si64(_mm_add_epi64(s, high))
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn hsum_epi32_to_i64(v: __m256i) -> i64 {
            let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
            let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(v));
            // SAFETY: funkcja ma aktywne AVX2.
            unsafe { hsum_epi64(_mm256_add_epi64(lo, hi)) }
        }

        /// v3 L1: 16 dotów `pairwise × w1` (wiersze wyjściowe) w jednym przebiegu.
        /// `mullo_epi16(second, w)` jest dokładne w i16 dla `w ∈ ±127`, `second ∈ [0,255]`;
        /// `madd_epi16` sumuje pary w i32. Perspektywy (stm/ntm) mają osobne akumulatory:
        /// maks. na tor i32 to `(half/16) · 2 · 255·255·127 <= 128·2·8_258_175 < 2^31`.
        ///
        /// # Safety
        /// Wymaga AVX2, `us.len() >= 2*half`, `them.len() >= 2*half`,
        /// `w1.len() >= L1 * 2 * half` i wag `w1` w `-127..=127` (dla `qa <= 255`).
        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_l1_dots_small(
            us: &[i16],
            them: &[i16],
            half: usize,
            qa: i32,
            w1: &[i16],
            out: &mut [i64; crate::L1],
        ) {
            let h = 2 * half;
            let zero = _mm256_setzero_si256();
            let gora = _mm256_set1_epi16(qa.clamp(0, 255) as i16);
            let vec_len = (half / 16) * 16;
            out.fill(0);
            if vec_len > 0 {
                let pu = us.as_ptr();
                let pt = them.as_ptr();
                let pw = w1.as_ptr();
                // SAFETY: połowy akumulatorów (offset half) mieszczą się w wejściach.
                let (u_hi, t_hi) = unsafe { (pu.add(half), pt.add(half)) };
                macro_rules! krok {
                    ($r:expr, $a:ident, $j:expr, $c1:ident, $c2:ident) => {{
                        let w = unsafe { _mm256_loadu_si256($r.add($j).cast()) };
                        let t = _mm256_mullo_epi16($c2, w);
                        $a = _mm256_add_epi32($a, _mm256_madd_epi16($c1, t));
                    }};
                }
                for persp in 0..2 {
                    let (p_first, p_second) = if persp == 0 { (pu, u_hi) } else { (pt, t_hi) };
                    let persp_off = persp * half;
                    for block in 0..2 {
                        let o_base = block * 8;
                        // SAFETY: o_base + 7 < L1; wiersz o ma długość h, persp_off < h.
                        let row = |k: usize| unsafe { pw.add((o_base + k) * h + persp_off) };
                        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
                        let (r4, r5, r6, r7) = (row(4), row(5), row(6), row(7));
                        let mut a0 = zero;
                        let mut a1 = zero;
                        let mut a2 = zero;
                        let mut a3 = zero;
                        let mut a4 = zero;
                        let mut a5 = zero;
                        let mut a6 = zero;
                        let mut a7 = zero;
                        let mut j = 0usize;
                        macro_rules! krok_chunk {
                            ($jj:expr) => {{
                                // SAFETY: $jj + 16 <= vec_len <= half, więc oba offsety
                                // mieszczą się w pierwszych 2*half elementach wejść.
                                let c1 = unsafe {
                                    let x = _mm256_loadu_si256(p_first.add($jj).cast());
                                    _mm256_min_epi16(_mm256_max_epi16(x, zero), gora)
                                };
                                // SAFETY: jak wyżej.
                                let c2 = unsafe {
                                    let x = _mm256_loadu_si256(p_second.add($jj).cast());
                                    _mm256_min_epi16(_mm256_max_epi16(x, zero), gora)
                                };
                                krok!(r0, a0, $jj, c1, c2);
                                krok!(r1, a1, $jj, c1, c2);
                                krok!(r2, a2, $jj, c1, c2);
                                krok!(r3, a3, $jj, c1, c2);
                                krok!(r4, a4, $jj, c1, c2);
                                krok!(r5, a5, $jj, c1, c2);
                                krok!(r6, a6, $jj, c1, c2);
                                krok!(r7, a7, $jj, c1, c2);
                            }};
                        }
                        while j + 32 <= vec_len {
                            krok_chunk!(j);
                            krok_chunk!(j + 16);
                            j += 32;
                        }
                        while j < vec_len {
                            krok_chunk!(j);
                            j += 16;
                        }
                        // SAFETY: funkcja ma aktywne AVX2.
                        let sums = unsafe {
                            [
                                hsum_epi32_to_i64(a0),
                                hsum_epi32_to_i64(a1),
                                hsum_epi32_to_i64(a2),
                                hsum_epi32_to_i64(a3),
                                hsum_epi32_to_i64(a4),
                                hsum_epi32_to_i64(a5),
                                hsum_epi32_to_i64(a6),
                                hsum_epi32_to_i64(a7),
                            ]
                        };
                        for (k, &v) in sums.iter().enumerate() {
                            out[o_base + k] += v;
                        }
                    }
                }
            }
            super::v3_l1_dots_tail(us, them, half, qa, w1, vec_len, out);
        }

        /// v3 L1 z wagami w spakowanym układzie `w1_fast`: najpierw raz na perspektywę
        /// liczy `p' = clamp(a)·clamp(b) - 32768` (dokładne w i16), potem dla każdego bloku
        /// 8 wyjść jeden `madd_epi16(p', w)` na chunk. Ogon liczy
        /// [`super::v3_l1_dots_tail_off`] (z tą samą korektą `w1_corr`).
        ///
        /// # Safety
        /// Wymaga AVX2, `us.len() >= 2*half`, `them.len() >= 2*half`,
        /// `w1_rows.len() >= L1 * 2 * half`, `half <= MAX_HIDDEN/2`, a dla `half >= 16` też
        /// `w1_packed.len() >= (half/16) * 512`; wagi w `-127..=127` (`qa <= 255`).
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn v3_l1_dots_small_packed(
            us: &[i16],
            them: &[i16],
            half: usize,
            qa: i32,
            w1_packed: &[i8],
            w1_rows: &[i16],
            w1_corr: &[i64; crate::L1],
            out: &mut [i64; crate::L1],
        ) {
            let chunks = half / 16;
            let vec_len = chunks * 16;
            let zero = _mm256_setzero_si256();
            out.fill(0);
            if chunks > 0 {
                let pu = us.as_ptr();
                let pt = them.as_ptr();
                let pw = w1_packed.as_ptr();
                // SAFETY: połowy akumulatorów (offset half) mieszczą się w wejściach.
                let (u_hi, t_hi) = unsafe { (pu.add(half), pt.add(half)) };
                let seg_stride = chunks * 128;
                let mut pbuf = std::mem::MaybeUninit::<Align32<[i16; crate::MAX_HIDDEN]>>::uninit();
                let pp = pbuf.as_mut_ptr().cast::<i16>();
                // SAFETY: 2 * vec_len <= 2 * half = h <= MAX_HIDDEN.
                unsafe {
                    v3_l1_precompute_p(pu, u_hi, vec_len, qa, pp);
                    v3_l1_precompute_p(pt, t_hi, vec_len, qa, pp.add(vec_len));
                }
                macro_rules! krok_w {
                    ($wp:expr, $off:expr, $a:ident, $p:ident) => {{
                        let w8 = unsafe { _mm_loadu_si128($wp.add($off).cast()) };
                        let w = _mm256_cvtepi8_epi16(w8);
                        $a = _mm256_add_epi32($a, _mm256_madd_epi16($p, w));
                    }};
                }
                // Oba kierunki (stm + ntm) w tych samych akumulatorach i32: przy H = 4096
                // maks. 256 chunków × 2 · 32768 · 127 = 2_130_706_432 < i32::MAX.
                for block in 0..2 {
                    let o_base = block * 8;
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    let mut a4 = zero;
                    let mut a5 = zero;
                    let mut a6 = zero;
                    let mut a7 = zero;
                    for persp in 0..2 {
                        // SAFETY: pp ma 2*vec_len elementów w granicach MAX_HIDDEN.
                        let pbase = unsafe { pp.add(persp * vec_len) };
                        let mut wptr = unsafe { pw.add((persp * 2 + block) * seg_stride) };
                        let mut j = 0usize;
                        while j < vec_len {
                            let pvec = unsafe { _mm256_loadu_si256(pbase.add(j).cast()) };
                            krok_w!(wptr, 0, a0, pvec);
                            krok_w!(wptr, 16, a1, pvec);
                            krok_w!(wptr, 32, a2, pvec);
                            krok_w!(wptr, 48, a3, pvec);
                            krok_w!(wptr, 64, a4, pvec);
                            krok_w!(wptr, 80, a5, pvec);
                            krok_w!(wptr, 96, a6, pvec);
                            krok_w!(wptr, 112, a7, pvec);
                            wptr = unsafe { wptr.add(128) };
                            j += 16;
                        }
                    }
                    // SAFETY: funkcja ma aktywne AVX2.
                    let sums = unsafe {
                        [
                            hsum_epi32_to_i64(a0),
                            hsum_epi32_to_i64(a1),
                            hsum_epi32_to_i64(a2),
                            hsum_epi32_to_i64(a3),
                            hsum_epi32_to_i64(a4),
                            hsum_epi32_to_i64(a5),
                            hsum_epi32_to_i64(a6),
                            hsum_epi32_to_i64(a7),
                        ]
                    };
                    for (k, &v) in sums.iter().enumerate() {
                        out[o_base + k] += v;
                    }
                }
            }
            super::v3_l1_dots_tail_off(us, them, half, qa, w1_rows, vec_len, w1_corr, out);
        }

        /// Wariant `v3_l1_dots_small_packed` z ręcznie zsynchronizowaną pętlą bloku 8 wyjść
        /// w inline asm (`__pznn_v3_l1_block8_asm`): oba kierunki w jednym przebiegu,
        /// 8 akumulatorów `ymm0..ymm7`, `p'` w `ymm8`, wagi `vpmovsxbw` + `vpmaddwd`.
        ///
        /// # Safety
        /// Jak [`v3_l1_dots_small_packed`]; `w1_packed` w układzie i8.
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn v3_l1_dots_small_packed_asm(
            us: &[i16],
            them: &[i16],
            half: usize,
            qa: i32,
            w1_packed: &[i8],
            w1_rows: &[i16],
            w1_corr: &[i64; crate::L1],
            out: &mut [i64; crate::L1],
        ) {
            let chunks = half / 16;
            let vec_len = chunks * 16;
            out.fill(0);
            if chunks > 0 {
                let pu = us.as_ptr();
                let pt = them.as_ptr();
                let pw = w1_packed.as_ptr();
                // SAFETY: połowy akumulatorów (offset half) mieszczą się w wejściach.
                let (u_hi, t_hi) = unsafe { (pu.add(half), pt.add(half)) };
                let seg_stride = chunks * 128;
                let mut pbuf = std::mem::MaybeUninit::<Align32<[i16; crate::MAX_HIDDEN]>>::uninit();
                let pp = pbuf.as_mut_ptr().cast::<i16>();
                // SAFETY: 2 * vec_len <= 2 * half = h <= MAX_HIDDEN.
                unsafe {
                    v3_l1_precompute_p(pu, u_hi, vec_len, qa, pp);
                    v3_l1_precompute_p(pt, t_hi, vec_len, qa, pp.add(vec_len));
                }
                for block in 0..2 {
                    let o_base = block * 8;
                    let mut accs = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                    // SAFETY: wskaźniki w segmentach (persp 0/1, block), pp ma 2*vec_len,
                    // accs ma 8 wektorów; asm zapisuje wszystkie 8.
                    unsafe {
                        __pznn_v3_l1_block8_asm(
                            pp,
                            pp.add(vec_len),
                            pw.add(block * seg_stride),
                            pw.add((2 + block) * seg_stride),
                            chunks,
                            accs.as_mut_ptr().cast::<u8>(),
                        );
                    }
                    // SAFETY: asm zainicjalizował całą tablicę 8 wektorów.
                    let accs = unsafe { accs.assume_init() };
                    // SAFETY: funkcja ma aktywne AVX2.
                    let sums = unsafe {
                        [
                            hsum_epi32_to_i64(accs[0]),
                            hsum_epi32_to_i64(accs[1]),
                            hsum_epi32_to_i64(accs[2]),
                            hsum_epi32_to_i64(accs[3]),
                            hsum_epi32_to_i64(accs[4]),
                            hsum_epi32_to_i64(accs[5]),
                            hsum_epi32_to_i64(accs[6]),
                            hsum_epi32_to_i64(accs[7]),
                        ]
                    };
                    for (k, &v) in sums.iter().enumerate() {
                        out[o_base + k] += v;
                    }
                }
            }
            super::v3_l1_dots_tail_off(us, them, half, qa, w1_rows, vec_len, w1_corr, out);
        }

        /// Dokładny iloczyn skalarny `i16 × i16 -> i64` dla dowolnych wartości `i16`.
        /// `madd_epi16` z wyzerowaną naprzemienną połówką daje pojedyncze iloczyny
        /// (|a·w| <= 2^30 mieści się w i32), które od razu rozszerzamy do i64.
        #[target_feature(enable = "avx2")]
        pub unsafe fn dot_i16_i16(a: &[i16], w: &[i16]) -> i64 {
            let n = a.len().min(w.len());
            let chunks = n / 16;
            let mut sum = _mm256_setzero_si256();
            if chunks > 0 {
                let pa = a.as_ptr();
                let pw = w.as_ptr();
                let lo_mask = _mm256_set1_epi32(0x0000_FFFF);
                let hi_mask = _mm256_set1_epi32(!0x0000_FFFF);
                let mut i = 0usize;
                while i < chunks * 16 {
                    // SAFETY: i + 16 <= chunks*16 <= n.
                    let (va, vw) = unsafe {
                        (
                            _mm256_loadu_si256(pa.add(i).cast()),
                            _mm256_loadu_si256(pw.add(i).cast()),
                        )
                    };
                    let even = _mm256_madd_epi16(va, _mm256_and_si256(vw, lo_mask));
                    let odd = _mm256_madd_epi16(va, _mm256_and_si256(vw, hi_mask));
                    sum =
                        _mm256_add_epi64(sum, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(even)));
                    sum = _mm256_add_epi64(
                        sum,
                        _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(even)),
                    );
                    sum = _mm256_add_epi64(sum, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(odd)));
                    sum = _mm256_add_epi64(
                        sum,
                        _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(odd)),
                    );
                    i += 16;
                }
            }
            // SAFETY: funkcja ma aktywne AVX2.
            let total = unsafe { hsum_epi64(sum) };
            let tail = chunks * 16;
            total + super::dot_i16_i16_impl(&a[tail..n], &w[tail..n])
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn hsum_epi32(v: __m256i) -> i32 {
            let hi = _mm256_extracti128_si256::<1>(v);
            let lo = _mm256_castsi256_si128(v);
            let s = _mm_add_epi32(lo, hi);
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4e>(s));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xb1>(s));
            _mm_cvtsi128_si32(s)
        }

        /// v3 L2: 32 doty `a1 · w2[o]` (`madd_epi16` + redukcja i32; wymaga `a1 ∈ [0, 32385]`,
        /// `w2 ∈ ±1024`, długość wiersza `L1 = 16`). Maks. suma 8 torów po `madd`:
        /// `8·2·32385·1024 = 530_595_840 < i32::MAX`, więc redukcja w i32 jest dokładna.
        ///
        /// # Safety
        /// Wymaga AVX2, `w2.len() >= L1 * L2` oraz ww. zakresów wartości.
        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_l2_dots_small(
            a1: &[i16; crate::L1],
            w2: &[i16],
            out: &mut [i64; crate::L2],
        ) {
            let pa = a1.as_ptr();
            let pw = w2.as_ptr();
            // SAFETY: `a1` ma dokładnie L1 = 16 elementów.
            let va = unsafe { _mm256_loadu_si256(pa.cast()) };
            for (o, slot) in out.iter_mut().enumerate() {
                // SAFETY: kontrakt gwarantuje `w2.len() >= L2 * L1`.
                let vw = unsafe { _mm256_loadu_si256(pw.add(o * crate::L1).cast()) };
                let m = _mm256_madd_epi16(va, vw);
                // SAFETY: funkcja ma aktywne AVX2.
                *slot = i64::from(unsafe { hsum_epi32(m) });
            }
        }

        /// v3 L2: jak [`v3_l2_dots_small`], wynik w `i32` (dokładny dla ścieżki małych wag:
        /// maks. `|dot| <= 16 · 32385 · 1024 = 530_595_840 < i32::MAX`).
        ///
        /// # Safety
        /// Wymaga AVX2, `w2.len() >= L1 * L2` oraz zakresów małych aktywacji/wag.
        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_l2_dots_small_i32(
            a1: &[i16; crate::L1],
            w2: &[i16],
            out: &mut [i32; crate::L2],
        ) {
            let pa = a1.as_ptr();
            let pw = w2.as_ptr();
            // SAFETY: `a1` ma dokładnie L1 = 16 elementów.
            let va = unsafe { _mm256_loadu_si256(pa.cast()) };
            for (o, slot) in out.iter_mut().enumerate() {
                // SAFETY: kontrakt gwarantuje `w2.len() >= L2 * L1`.
                let vw = unsafe { _mm256_loadu_si256(pw.add(o * crate::L1).cast()) };
                let m = _mm256_madd_epi16(va, vw);
                // SAFETY: funkcja ma aktywne AVX2.
                *slot = unsafe { hsum_epi32(m) };
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn div_s16320_epi32(v: __m256i) -> __m256i {
            let lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(v));
            let hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(v));
            let d = _mm256_set1_pd(16320.0);
            let qlo = _mm256_cvttpd_epi32(_mm256_div_pd(lo, d));
            let qhi = _mm256_cvttpd_epi32(_mm256_div_pd(hi, d));
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qlo), qhi)
        }

        /// SCReLU dla `S = 16320` na `i32`: `clamp(z,0,16320)^2 / 16320` (obcięcie ku 0).
        /// `y <= 16320`, `y² <= 266_342_400` jest dokładne w f64, a dzielenie w f64 ma błąd
        /// < 1e-10 << minimalnej odległości od liczby całkowitej (≥ 1/16320), więc trunc jest równy.
        ///
        /// # Safety
        /// Wymaga AVX2; `out` i `inputs` są przycinane do krótszego.
        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_screlu_s16320(inputs: &[i32], out: &mut [i16]) {
            let n = inputs.len().min(out.len());
            let pi = inputs.as_ptr();
            let po = out.as_mut_ptr();
            let zero = _mm256_setzero_si256();
            let s = _mm256_set1_epi32(16320);
            let mut i = 0usize;
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                let (ia, ib) = unsafe {
                    (
                        _mm256_loadu_si256(pi.add(i).cast()),
                        _mm256_loadu_si256(pi.add(i + 8).cast()),
                    )
                };
                let ya = _mm256_min_epi32(_mm256_max_epi32(ia, zero), s);
                let yb = _mm256_min_epi32(_mm256_max_epi32(ib, zero), s);
                let na = _mm256_mullo_epi32(ya, ya);
                let nb = _mm256_mullo_epi32(yb, yb);
                // SAFETY: funkcja ma aktywne AVX2.
                let (qa, qb) = unsafe { (div_s16320_epi32(na), div_s16320_epi32(nb)) };
                let packed = _mm256_packs_epi32(qa, qb);
                let ordered = _mm256_permute4x64_epi64::<0xd8>(packed);
                // SAFETY: i + 16 <= n <= out.len().
                unsafe { _mm256_storeu_si256(po.add(i).cast(), ordered) };
                i += 16;
            }
            if i < n {
                super::v3_screlu_s16320_impl(&inputs[i..n], &mut out[i..n]);
            }
        }

        /// L2 (`L1 = 16 → L2 = 32`) dla `QA = 255, QB = 64`: 32 doty `i32`, skalarne
        /// dzielenie przez 64 z trunc, dodanie `b2`, clamp 0..16320 i SCReLU wektorowo.
        /// Kontrakt: `dot/64 + b2[o]` mieści się w `i32` (spełnione dla `small_biases`,
        /// sprawdzanym przez `V3Weights::small_biases`; fallback liczy i64).
        ///
        /// # Safety
        /// Wymaga AVX2; `w2.len() >= L1*L2`; wartości jak dla małych aktywacji/wag.
        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_l2_screlu_qa255_qb64(
            a1: &[i16; crate::L1],
            w2: &[i16],
            b2: &[i32; crate::L2],
            out: &mut [i16; crate::L2],
        ) {
            let pa = a1.as_ptr();
            let pw = w2.as_ptr();
            // SAFETY: `a1` ma dokładnie L1 = 16 elementów.
            let va = unsafe { _mm256_loadu_si256(pa.cast()) };
            let mut dots = [0i32; crate::L2];
            for (o, slot) in dots.iter_mut().enumerate() {
                // SAFETY: kontrakt gwarantuje `w2.len() >= L2 * L1`.
                let vw = unsafe { _mm256_loadu_si256(pw.add(o * crate::L1).cast()) };
                let m = _mm256_madd_epi16(va, vw);
                // SAFETY: funkcja ma aktywne AVX2.
                *slot = unsafe { hsum_epi32(m) };
            }
            let zero = _mm256_setzero_si256();
            let s = _mm256_set1_epi32(16320);
            let bias63 = _mm256_set1_epi32(63);
            let pb = b2.as_ptr();
            let po = out.as_mut_ptr();
            let dp = dots.as_ptr();
            let mut g = 0usize;
            while g < crate::L2 {
                // SAFETY: g + 16 <= L2; odczyt 8 i32 z `dots`/`b2`.
                let (da, db, ba, bb) = unsafe {
                    (
                        _mm256_loadu_si256(dp.add(g).cast()),
                        _mm256_loadu_si256(dp.add(g + 8).cast()),
                        _mm256_loadu_si256(pb.add(g).cast()),
                        _mm256_loadu_si256(pb.add(g + 8).cast()),
                    )
                };
                // trunc(x / 64) = (x + ((x >> 31) & 63)) >> 6
                let qa = _mm256_srai_epi32::<6>(_mm256_add_epi32(
                    da,
                    _mm256_and_si256(_mm256_srai_epi32::<31>(da), bias63),
                ));
                let qb = _mm256_srai_epi32::<6>(_mm256_add_epi32(
                    db,
                    _mm256_and_si256(_mm256_srai_epi32::<31>(db), bias63),
                ));
                let za = _mm256_add_epi32(qa, ba);
                let zb = _mm256_add_epi32(qb, bb);
                let ya = _mm256_min_epi32(_mm256_max_epi32(za, zero), s);
                let yb = _mm256_min_epi32(_mm256_max_epi32(zb, zero), s);
                let na = _mm256_mullo_epi32(ya, ya);
                let nb = _mm256_mullo_epi32(yb, yb);
                // SAFETY: funkcja ma aktywne AVX2.
                let (qya, qyb) = unsafe { (div_s16320_epi32(na), div_s16320_epi32(nb)) };
                let packed = _mm256_packs_epi32(qya, qyb);
                let ordered = _mm256_permute4x64_epi64::<0xd8>(packed);
                // SAFETY: g + 16 <= L2 = out.len().
                unsafe { _mm256_storeu_si256(po.add(g).cast(), ordered) };
                g += 16;
            }
        }

        /// v3 L3: iloczyn skalarny małych aktywacji (`0..=32385`) i wag `±1024`.
        /// `madd_epi16` w blokach po 32 elementy (≤ 2 wektory na akumulator i32:
        /// maks. 8·2·2·32385·1024 = 1_061_191_680 < i32::MAX) + ogon skalarowy i64.
        ///
        /// # Safety
        /// Wymaga AVX2, `a ∈ [0, 32385]`, `|w| <= 1024` (dla par wektorowych).
        #[target_feature(enable = "avx2")]
        pub unsafe fn v3_dot_i16_small(a: &[i16], w: &[i16]) -> i64 {
            let n = a.len().min(w.len());
            let (pa, pw) = (a.as_ptr(), w.as_ptr());
            let mut total = 0i64;
            let mut i = 0usize;
            while i < n {
                let end = (i + 32).min(n);
                let mut acc = _mm256_setzero_si256();
                let mut j = i;
                while j + 16 <= end {
                    // SAFETY: j + 16 <= end <= n.
                    let va = unsafe { _mm256_loadu_si256(pa.add(j).cast()) };
                    let vw = unsafe { _mm256_loadu_si256(pw.add(j).cast()) };
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vw));
                    j += 16;
                }
                // SAFETY: funkcja ma aktywne AVX2.
                total += i64::from(unsafe { hsum_epi32(acc) });
                for k in j..end {
                    total += i64::from(a[k]) * i64::from(w[k]);
                }
                i = end;
            }
            total
        }

        /// `to = base + Σ rows` modulo 2^16 (wersja AVX2: bloki po 128 elementów = 8 rejestrów YMM).
        #[target_feature(enable = "avx2")]
        pub unsafe fn sum_rows(to: &mut [i16], base: &[i16], rows: &[&[i16]]) {
            let mut n = to.len().min(base.len());
            for r in rows {
                n = n.min(r.len());
            }
            let pt = to.as_mut_ptr();
            let pb = base.as_ptr();
            let mut i = 0usize;
            while i + 128 <= n {
                // SAFETY: i + 128 <= n, wszystkie offsety +16 są w granicach.
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7) = unsafe {
                    (
                        _mm256_loadu_si256(pb.add(i).cast()),
                        _mm256_loadu_si256(pb.add(i + 16).cast()),
                        _mm256_loadu_si256(pb.add(i + 32).cast()),
                        _mm256_loadu_si256(pb.add(i + 48).cast()),
                        _mm256_loadu_si256(pb.add(i + 64).cast()),
                        _mm256_loadu_si256(pb.add(i + 80).cast()),
                        _mm256_loadu_si256(pb.add(i + 96).cast()),
                        _mm256_loadu_si256(pb.add(i + 112).cast()),
                    )
                };
                for r in rows {
                    let pr = r.as_ptr();
                    // SAFETY: i + 128 <= n <= r.len(); `to` nie zachodzi na wejścia.
                    unsafe {
                        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(pr.add(i).cast()));
                        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(pr.add(i + 16).cast()));
                        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(pr.add(i + 32).cast()));
                        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(pr.add(i + 48).cast()));
                        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256(pr.add(i + 64).cast()));
                        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256(pr.add(i + 80).cast()));
                        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256(pr.add(i + 96).cast()));
                        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256(pr.add(i + 112).cast()));
                    }
                }
                // SAFETY: i + 128 <= n.
                unsafe {
                    _mm256_storeu_si256(pt.add(i).cast(), v0);
                    _mm256_storeu_si256(pt.add(i + 16).cast(), v1);
                    _mm256_storeu_si256(pt.add(i + 32).cast(), v2);
                    _mm256_storeu_si256(pt.add(i + 48).cast(), v3);
                    _mm256_storeu_si256(pt.add(i + 64).cast(), v4);
                    _mm256_storeu_si256(pt.add(i + 80).cast(), v5);
                    _mm256_storeu_si256(pt.add(i + 96).cast(), v6);
                    _mm256_storeu_si256(pt.add(i + 112).cast(), v7);
                }
                i += 128;
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let mut v = _mm256_loadu_si256(pb.add(i).cast());
                    for r in rows {
                        let vr = _mm256_loadu_si256(r.as_ptr().add(i).cast());
                        v = _mm256_add_epi16(v, vr);
                    }
                    _mm256_storeu_si256(pt.add(i).cast(), v);
                }
                i += 16;
            }
            for k in i..n {
                let mut v = base[k];
                for r in rows {
                    v = v.wrapping_add(r[k]);
                }
                to[k] = v;
            }
        }

        /// `acc = acc + Σ adds - Σ subs` modulo 2^16 (wersja AVX2: bloki po 128 elementów = 8 YMM).
        #[target_feature(enable = "avx2")]
        pub unsafe fn add_sub_rows_inplace(acc: &mut [i16], adds: &[&[i16]], subs: &[&[i16]]) {
            let mut n = acc.len();
            for r in adds.iter().chain(subs.iter()) {
                n = n.min(r.len());
            }
            let pa = acc.as_mut_ptr();
            let mut i = 0usize;
            while i + 128 <= n {
                // SAFETY: i + 128 <= n.
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7) = unsafe {
                    (
                        _mm256_loadu_si256(pa.add(i).cast()),
                        _mm256_loadu_si256(pa.add(i + 16).cast()),
                        _mm256_loadu_si256(pa.add(i + 32).cast()),
                        _mm256_loadu_si256(pa.add(i + 48).cast()),
                        _mm256_loadu_si256(pa.add(i + 64).cast()),
                        _mm256_loadu_si256(pa.add(i + 80).cast()),
                        _mm256_loadu_si256(pa.add(i + 96).cast()),
                        _mm256_loadu_si256(pa.add(i + 112).cast()),
                    )
                };
                for r in adds {
                    let pr = r.as_ptr();
                    // SAFETY: i + 128 <= n <= r.len().
                    unsafe {
                        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(pr.add(i).cast()));
                        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(pr.add(i + 16).cast()));
                        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(pr.add(i + 32).cast()));
                        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(pr.add(i + 48).cast()));
                        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256(pr.add(i + 64).cast()));
                        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256(pr.add(i + 80).cast()));
                        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256(pr.add(i + 96).cast()));
                        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256(pr.add(i + 112).cast()));
                    }
                }
                for r in subs {
                    let pr = r.as_ptr();
                    // SAFETY: i + 128 <= n <= r.len().
                    unsafe {
                        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(pr.add(i).cast()));
                        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(pr.add(i + 16).cast()));
                        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(pr.add(i + 32).cast()));
                        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(pr.add(i + 48).cast()));
                        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256(pr.add(i + 64).cast()));
                        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256(pr.add(i + 80).cast()));
                        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256(pr.add(i + 96).cast()));
                        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256(pr.add(i + 112).cast()));
                    }
                }
                // SAFETY: i + 128 <= n.
                unsafe {
                    _mm256_storeu_si256(pa.add(i).cast(), v0);
                    _mm256_storeu_si256(pa.add(i + 16).cast(), v1);
                    _mm256_storeu_si256(pa.add(i + 32).cast(), v2);
                    _mm256_storeu_si256(pa.add(i + 48).cast(), v3);
                    _mm256_storeu_si256(pa.add(i + 64).cast(), v4);
                    _mm256_storeu_si256(pa.add(i + 80).cast(), v5);
                    _mm256_storeu_si256(pa.add(i + 96).cast(), v6);
                    _mm256_storeu_si256(pa.add(i + 112).cast(), v7);
                }
                i += 128;
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let mut v = _mm256_loadu_si256(pa.add(i).cast());
                    for r in adds {
                        v = _mm256_add_epi16(v, _mm256_loadu_si256(r.as_ptr().add(i).cast()));
                    }
                    for r in subs {
                        v = _mm256_sub_epi16(v, _mm256_loadu_si256(r.as_ptr().add(i).cast()));
                    }
                    _mm256_storeu_si256(pa.add(i).cast(), v);
                }
                i += 16;
            }
            for k in i..n {
                let mut v = acc[k];
                for r in adds {
                    v = v.wrapping_add(r[k]);
                }
                for r in subs {
                    v = v.wrapping_sub(r[k]);
                }
                acc[k] = v;
            }
        }

        /// `dst = acc = acc + Σ adds - Σ subs` modulo 2^16 w jednym przebiegu AVX2 (128 el. / iteracja).
        #[target_feature(enable = "avx2")]
        pub unsafe fn add_sub_rows_inplace_copy(
            acc: &mut [i16],
            dst: &mut [i16],
            adds: &[&[i16]],
            subs: &[&[i16]],
        ) {
            let mut n = acc.len().min(dst.len());
            for r in adds.iter().chain(subs.iter()) {
                n = n.min(r.len());
            }
            let pa = acc.as_mut_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 128 <= n {
                // SAFETY: i + 128 <= n.
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7) = unsafe {
                    (
                        _mm256_loadu_si256(pa.add(i).cast()),
                        _mm256_loadu_si256(pa.add(i + 16).cast()),
                        _mm256_loadu_si256(pa.add(i + 32).cast()),
                        _mm256_loadu_si256(pa.add(i + 48).cast()),
                        _mm256_loadu_si256(pa.add(i + 64).cast()),
                        _mm256_loadu_si256(pa.add(i + 80).cast()),
                        _mm256_loadu_si256(pa.add(i + 96).cast()),
                        _mm256_loadu_si256(pa.add(i + 112).cast()),
                    )
                };
                for r in adds {
                    let pr = r.as_ptr();
                    // SAFETY: i + 128 <= n <= r.len().
                    unsafe {
                        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(pr.add(i).cast()));
                        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(pr.add(i + 16).cast()));
                        v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(pr.add(i + 32).cast()));
                        v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(pr.add(i + 48).cast()));
                        v4 = _mm256_add_epi16(v4, _mm256_loadu_si256(pr.add(i + 64).cast()));
                        v5 = _mm256_add_epi16(v5, _mm256_loadu_si256(pr.add(i + 80).cast()));
                        v6 = _mm256_add_epi16(v6, _mm256_loadu_si256(pr.add(i + 96).cast()));
                        v7 = _mm256_add_epi16(v7, _mm256_loadu_si256(pr.add(i + 112).cast()));
                    }
                }
                for r in subs {
                    let pr = r.as_ptr();
                    // SAFETY: i + 128 <= n <= r.len().
                    unsafe {
                        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(pr.add(i).cast()));
                        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(pr.add(i + 16).cast()));
                        v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(pr.add(i + 32).cast()));
                        v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(pr.add(i + 48).cast()));
                        v4 = _mm256_sub_epi16(v4, _mm256_loadu_si256(pr.add(i + 64).cast()));
                        v5 = _mm256_sub_epi16(v5, _mm256_loadu_si256(pr.add(i + 80).cast()));
                        v6 = _mm256_sub_epi16(v6, _mm256_loadu_si256(pr.add(i + 96).cast()));
                        v7 = _mm256_sub_epi16(v7, _mm256_loadu_si256(pr.add(i + 112).cast()));
                    }
                }
                // SAFETY: i + 128 <= n; `acc` i `dst` to osobne slice'y (`&mut`).
                unsafe {
                    _mm256_storeu_si256(pa.add(i).cast(), v0);
                    _mm256_storeu_si256(pa.add(i + 16).cast(), v1);
                    _mm256_storeu_si256(pa.add(i + 32).cast(), v2);
                    _mm256_storeu_si256(pa.add(i + 48).cast(), v3);
                    _mm256_storeu_si256(pa.add(i + 64).cast(), v4);
                    _mm256_storeu_si256(pa.add(i + 80).cast(), v5);
                    _mm256_storeu_si256(pa.add(i + 96).cast(), v6);
                    _mm256_storeu_si256(pa.add(i + 112).cast(), v7);
                    _mm256_storeu_si256(pd.add(i).cast(), v0);
                    _mm256_storeu_si256(pd.add(i + 16).cast(), v1);
                    _mm256_storeu_si256(pd.add(i + 32).cast(), v2);
                    _mm256_storeu_si256(pd.add(i + 48).cast(), v3);
                    _mm256_storeu_si256(pd.add(i + 64).cast(), v4);
                    _mm256_storeu_si256(pd.add(i + 80).cast(), v5);
                    _mm256_storeu_si256(pd.add(i + 96).cast(), v6);
                    _mm256_storeu_si256(pd.add(i + 112).cast(), v7);
                }
                i += 128;
            }
            while i + 16 <= n {
                // SAFETY: i + 16 <= n.
                unsafe {
                    let mut v = _mm256_loadu_si256(pa.add(i).cast());
                    for r in adds {
                        v = _mm256_add_epi16(v, _mm256_loadu_si256(r.as_ptr().add(i).cast()));
                    }
                    for r in subs {
                        v = _mm256_sub_epi16(v, _mm256_loadu_si256(r.as_ptr().add(i).cast()));
                    }
                    _mm256_storeu_si256(pa.add(i).cast(), v);
                    _mm256_storeu_si256(pd.add(i).cast(), v);
                }
                i += 16;
            }
            for k in i..n {
                let mut v = acc[k];
                for r in adds {
                    v = v.wrapping_add(r[k]);
                }
                for r in subs {
                    v = v.wrapping_sub(r[k]);
                }
                acc[k] = v;
                dst[k] = v;
            }
        }
    }

    /// Jądra NEON (aarch64, np. Raspberry Pi 4 / Cortex-A72). NEON jest obowiązkowy na
    /// aarch64, więc nie ma sprawdzania procesora (tylko `POTATOZERO_BEZ_SIMD=1`, zob. [`neon`]).
    /// Odpowiednik `madd_epi16` z AVX2 to para `vmlal_s16` / `vmlal_high_s16` do dwóch
    /// akumulatorów i32 (każdy tor dostaje jeden iloczyn na 8 wejść — tyle samo, co tor
    /// AVX2 na 16 wejść), więc ograniczenia przepełnień są takie same jak w AVX2. Wyniki
    /// bitowo równe ścieżce skalarnej (dokładna arytmetyka całkowita, bez przepełnień).
    /// SDOT (`dotprod`) nie jest używany: Cortex-A72 go nie ma.
    #[cfg(target_arch = "aarch64")]
    mod neon {
        use std::arch::aarch64::*;

        #[inline]
        #[target_feature(enable = "neon")]
        fn clamp_s16(x: int16x8_t, zero: int16x8_t, top: int16x8_t) -> int16x8_t {
            vminq_s16(vmaxq_s16(x, zero), top)
        }

        /// `(lo, hi) += y * t` (8 iloczynów i16×i16 do dwóch wektorów i32).
        #[inline]
        #[target_feature(enable = "neon")]
        fn mla8(
            lo: int32x4_t,
            hi: int32x4_t,
            y: int16x8_t,
            t: int16x8_t,
        ) -> (int32x4_t, int32x4_t) {
            (
                vmlal_s16(lo, vget_low_s16(y), vget_low_s16(t)),
                vmlal_high_s16(hi, y, t),
            )
        }

        /// Wspólne jądro v2: `Σ clamp(a)·(clamp(b)·w)` (dla SCReLU `a = b`), bloki po 64
        /// wektory 8-elementowe: na tor i32 maks. 32 · 255 · 32767 < 2^31 (także przy
        /// zawijaniu `clamp(b)·w` jak w ścieżce skalarnej).
        #[inline]
        #[target_feature(enable = "neon")]
        fn dot_small_inner(a: &[i16], b: &[i16], w: &[i16], qa: i32) -> i64 {
            let n = a.len().min(b.len()).min(w.len());
            let wektory = n / 8;
            let (pa, pb, pw) = (a.as_ptr(), b.as_ptr(), w.as_ptr());
            let zero = vdupq_n_s16(0);
            let top = vdupq_n_s16(qa.clamp(0, 255) as i16);
            let mut total = vdupq_n_s64(0);
            let mut i = 0;
            while i < wektory {
                let koniec = (i + 64).min(wektory);
                let (mut s0, mut s1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                let (mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0));
                while i + 1 < koniec {
                    // SAFETY: (i + 1) * 8 + 8 <= wektory * 8 <= n.
                    let (xa0, xb0, w0, xa1, xb1, w1) = unsafe {
                        (
                            vld1q_s16(pa.add(i * 8)),
                            vld1q_s16(pb.add(i * 8)),
                            vld1q_s16(pw.add(i * 8)),
                            vld1q_s16(pa.add(i * 8 + 8)),
                            vld1q_s16(pb.add(i * 8 + 8)),
                            vld1q_s16(pw.add(i * 8 + 8)),
                        )
                    };
                    let t0 = vmulq_s16(clamp_s16(xb0, zero, top), w0);
                    let t1 = vmulq_s16(clamp_s16(xb1, zero, top), w1);
                    (s0, s1) = mla8(s0, s1, clamp_s16(xa0, zero, top), t0);
                    (s2, s3) = mla8(s2, s3, clamp_s16(xa1, zero, top), t1);
                    i += 2;
                }
                if i < koniec {
                    // SAFETY: i * 8 + 8 <= wektory * 8 <= n.
                    let (xa, xb, wv) = unsafe {
                        (
                            vld1q_s16(pa.add(i * 8)),
                            vld1q_s16(pb.add(i * 8)),
                            vld1q_s16(pw.add(i * 8)),
                        )
                    };
                    let t = vmulq_s16(clamp_s16(xb, zero, top), wv);
                    (s0, s1) = mla8(s0, s1, clamp_s16(xa, zero, top), t);
                    i += 1;
                }
                total = vpadalq_s32(total, s0);
                total = vpadalq_s32(total, s1);
                total = vpadalq_s32(total, s2);
                total = vpadalq_s32(total, s3);
            }
            let r = wektory * 8;
            vaddvq_s64(total) + super::pairwise_dot_small_impl(&a[r..n], &b[r..n], &w[r..n], qa)
        }

        #[target_feature(enable = "neon")]
        pub fn screlu_dot_small(acc: &[i16], w: &[i16], qa: i32) -> i64 {
            // `screlu_dot_small_impl` i `pairwise_dot_small_impl(acc, acc, ..)` to ten sam wzór.
            dot_small_inner(acc, acc, w, qa)
        }

        #[cfg(test)]
        #[target_feature(enable = "neon")]
        pub fn pairwise_dot_small(a: &[i16], b: &[i16], w: &[i16], qa: i32) -> i64 {
            dot_small_inner(a, b, w, qa)
        }

        /// Fuzja obu perspektyw pairwise CReLU: 4× rozwinięcie (64 B / iterację),
        /// 8 niezależnych akumulatorów `i32x4` i jedna redukcja do `i64`.
        #[target_feature(enable = "neon")]
        pub fn pairwise_dot_small_pair(
            us_a: &[i16],
            us_b: &[i16],
            w_us: &[i16],
            them_a: &[i16],
            them_b: &[i16],
            w_them: &[i16],
            qa: i32,
        ) -> i64 {
            let n = us_a.len();
            let wektory = n / 8;
            // Maks. składników na tor i32 dla wektory <= 256 (H <= 4096):
            // 2 * (63 + 3) = 132 po maks. 255 * 32768 = 8_355_840 < i32::MAX / 1.9.
            if us_b.len() == n
                && w_us.len() == n
                && them_a.len() == n
                && them_b.len() == n
                && w_them.len() == n
                && wektory <= 256
            {
                let zero = vdupq_n_s16(0);
                let top = vdupq_n_s16(qa.clamp(0, 255) as i16);
                let (mut s0, mut s1) = (vdupq_n_s32(0), vdupq_n_s32(0));
                let (mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0));
                let (mut s4, mut s5) = (vdupq_n_s32(0), vdupq_n_s32(0));
                let (mut s6, mut s7) = (vdupq_n_s32(0), vdupq_n_s32(0));
                for (a, b, w) in [(us_a, us_b, w_us), (them_a, them_b, w_them)] {
                    let (pa, pb, pw) = (a.as_ptr(), b.as_ptr(), w.as_ptr());
                    let mut i = 0usize;
                    while i + 4 <= wektory {
                        // SAFETY: (i + 3) * 8 + 8 <= wektory * 8 <= n.
                        unsafe {
                            let o = i * 8;
                            let t0 = vmulq_s16(
                                clamp_s16(vld1q_s16(pb.add(o)), zero, top),
                                vld1q_s16(pw.add(o)),
                            );
                            let t1 = vmulq_s16(
                                clamp_s16(vld1q_s16(pb.add(o + 8)), zero, top),
                                vld1q_s16(pw.add(o + 8)),
                            );
                            let t2 = vmulq_s16(
                                clamp_s16(vld1q_s16(pb.add(o + 16)), zero, top),
                                vld1q_s16(pw.add(o + 16)),
                            );
                            let t3 = vmulq_s16(
                                clamp_s16(vld1q_s16(pb.add(o + 24)), zero, top),
                                vld1q_s16(pw.add(o + 24)),
                            );
                            (s0, s1) = mla8(s0, s1, clamp_s16(vld1q_s16(pa.add(o)), zero, top), t0);
                            (s2, s3) =
                                mla8(s2, s3, clamp_s16(vld1q_s16(pa.add(o + 8)), zero, top), t1);
                            (s4, s5) =
                                mla8(s4, s5, clamp_s16(vld1q_s16(pa.add(o + 16)), zero, top), t2);
                            (s6, s7) =
                                mla8(s6, s7, clamp_s16(vld1q_s16(pa.add(o + 24)), zero, top), t3);
                        }
                        i += 4;
                    }
                    while i < wektory {
                        // SAFETY: i * 8 + 8 <= wektory * 8 <= n.
                        unsafe {
                            let o = i * 8;
                            let t = vmulq_s16(
                                clamp_s16(vld1q_s16(pb.add(o)), zero, top),
                                vld1q_s16(pw.add(o)),
                            );
                            (s0, s1) = mla8(s0, s1, clamp_s16(vld1q_s16(pa.add(o)), zero, top), t);
                        }
                        i += 1;
                    }
                }
                let mut total = vdupq_n_s64(0);
                total = vpadalq_s32(total, s0);
                total = vpadalq_s32(total, s1);
                total = vpadalq_s32(total, s2);
                total = vpadalq_s32(total, s3);
                total = vpadalq_s32(total, s4);
                total = vpadalq_s32(total, s5);
                total = vpadalq_s32(total, s6);
                total = vpadalq_s32(total, s7);
                let mut sum = vaddvq_s64(total);
                let vec_n = wektory * 8;
                if vec_n < n {
                    sum += super::pairwise_dot_small_impl(
                        &us_a[vec_n..n],
                        &us_b[vec_n..n],
                        &w_us[vec_n..n],
                        qa,
                    );
                    sum += super::pairwise_dot_small_impl(
                        &them_a[vec_n..n],
                        &them_b[vec_n..n],
                        &w_them[vec_n..n],
                        qa,
                    );
                }
                return sum;
            }
            dot_small_inner(us_a, us_b, w_us, qa) + dot_small_inner(them_a, them_b, w_them, qa)
        }

        #[target_feature(enable = "neon")]
        pub fn add1_sub1(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16]) {
            let n = to.len().min(from.len()).min(a.len()).min(s.len());
            let (mut pt, mut pf, mut pa, mut ps) =
                (to.as_mut_ptr(), from.as_ptr(), a.as_ptr(), s.as_ptr());
            let mut i = 0usize;
            if n >= 32 {
                let cnt = n / 32;
                i = cnt * 32;
                // SAFETY: cnt * 32 <= n; `to` nie zachodzi na wejścia (osobne pożyczki).
                unsafe {
                    std::arch::asm!(
                        "2:",
                        "ldp q16, q17, [{pf}], #32",
                        "ldp q18, q19, [{pa}], #32",
                        "ldp q20, q21, [{ps}], #32",
                        "ldp q22, q23, [{pf}], #32",
                        "ldp q24, q25, [{pa}], #32",
                        "ldp q26, q27, [{ps}], #32",
                        "add v16.8h, v16.8h, v18.8h",
                        "add v17.8h, v17.8h, v19.8h",
                        "add v22.8h, v22.8h, v24.8h",
                        "add v23.8h, v23.8h, v25.8h",
                        "sub v16.8h, v16.8h, v20.8h",
                        "sub v17.8h, v17.8h, v21.8h",
                        "sub v22.8h, v22.8h, v26.8h",
                        "sub v23.8h, v23.8h, v27.8h",
                        "stp q16, q17, [{pt}], #32",
                        "stp q22, q23, [{pt}], #32",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        pt = inout(reg) pt,
                        pf = inout(reg) pf,
                        pa = inout(reg) pa,
                        ps = inout(reg) ps,
                        cnt = inout(reg) cnt => _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                        options(nostack),
                    );
                }
            }
            while i + 8 <= n {
                // SAFETY: i + 8 <= n; `to` nie zachodzi na wejścia (osobne pożyczki).
                unsafe {
                    let v = vaddq_s16(vld1q_s16(pf), vld1q_s16(pa));
                    vst1q_s16(pt, vsubq_s16(v, vld1q_s16(ps)));
                    pt = pt.add(8);
                    pf = pf.add(8);
                    pa = pa.add(8);
                    ps = ps.add(8);
                }
                i += 8;
            }
            if i < n {
                super::add1_sub1_impl(&mut to[i..n], &from[i..n], &a[i..n], &s[i..n]);
            }
        }

        #[target_feature(enable = "neon")]
        pub fn add1_sub2(to: &mut [i16], from: &[i16], a: &[i16], s1: &[i16], s2: &[i16]) {
            let n = to
                .len()
                .min(from.len())
                .min(a.len())
                .min(s1.len())
                .min(s2.len());
            let (mut pt, mut pf, mut pa) = (to.as_mut_ptr(), from.as_ptr(), a.as_ptr());
            let (mut ps1, mut ps2) = (s1.as_ptr(), s2.as_ptr());
            let mut i = 0usize;
            if n >= 32 {
                let cnt = n / 32;
                i = cnt * 32;
                // SAFETY: cnt * 32 <= n; `to` nie zachodzi na wejścia (osobne pożyczki).
                unsafe {
                    std::arch::asm!(
                        "2:",
                        "ldp q16, q17, [{pf}], #32",
                        "ldp q18, q19, [{pa}], #32",
                        "ldp q20, q21, [{ps1}], #32",
                        "ldp q22, q23, [{ps2}], #32",
                        "add v16.8h, v16.8h, v18.8h",
                        "add v17.8h, v17.8h, v19.8h",
                        "add v20.8h, v20.8h, v22.8h",
                        "add v21.8h, v21.8h, v23.8h",
                        "sub v16.8h, v16.8h, v20.8h",
                        "sub v17.8h, v17.8h, v21.8h",
                        "stp q16, q17, [{pt}], #32",
                        "ldp q24, q25, [{pf}], #32",
                        "ldp q26, q27, [{pa}], #32",
                        "ldp q28, q29, [{ps1}], #32",
                        "ldp q30, q31, [{ps2}], #32",
                        "add v24.8h, v24.8h, v26.8h",
                        "add v25.8h, v25.8h, v27.8h",
                        "add v28.8h, v28.8h, v30.8h",
                        "add v29.8h, v29.8h, v31.8h",
                        "sub v24.8h, v24.8h, v28.8h",
                        "sub v25.8h, v25.8h, v29.8h",
                        "stp q24, q25, [{pt}], #32",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        pt = inout(reg) pt,
                        pf = inout(reg) pf,
                        pa = inout(reg) pa,
                        ps1 = inout(reg) ps1,
                        ps2 = inout(reg) ps2,
                        cnt = inout(reg) cnt => _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                        out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                        options(nostack),
                    );
                }
            }
            while i + 8 <= n {
                // SAFETY: i + 8 <= n.
                unsafe {
                    let v = vaddq_s16(vld1q_s16(pf), vld1q_s16(pa));
                    let s = vaddq_s16(vld1q_s16(ps1), vld1q_s16(ps2));
                    vst1q_s16(pt, vsubq_s16(v, s));
                    pt = pt.add(8);
                    pf = pf.add(8);
                    pa = pa.add(8);
                    ps1 = ps1.add(8);
                    ps2 = ps2.add(8);
                }
                i += 8;
            }
            if i < n {
                super::add1_sub2_impl(&mut to[i..n], &from[i..n], &a[i..n], &s1[i..n], &s2[i..n]);
            }
        }

        /// Fuzja `to = from + a - s` oraz `Σ clamp(to[i]) * clamp(to[i + half]) * w[i]`
        /// dla jednej perspektywy (`half % 16 == 0`, `16 <= half <= 2048`).
        #[target_feature(enable = "neon")]
        pub fn add1_sub1_and_pairwise_dot_one(
            to: &mut [i16],
            from: &[i16],
            a: &[i16],
            s: &[i16],
            w: &[i16],
            qa: i32,
        ) -> i64 {
            let half = to.len() / 2;
            debug_assert!(
                to.len() == 2 * half
                    && from.len() >= 2 * half
                    && a.len() >= 2 * half
                    && s.len() >= 2 * half
                    && w.len() >= half
                    && half >= 16
                    && half.is_multiple_of(16)
                    && half <= 2048
            );
            let pt_lo = to.as_mut_ptr();
            let pt_hi = unsafe { pt_lo.add(half) };
            let pf_lo = from.as_ptr();
            let pf_hi = unsafe { pf_lo.add(half) };
            let pa_lo = a.as_ptr();
            let pa_hi = unsafe { pa_lo.add(half) };
            let ps_lo = s.as_ptr();
            let ps_hi = unsafe { ps_lo.add(half) };
            let pw = w.as_ptr();
            let cnt = half / 16;
            let top = qa.clamp(0, 255) as u32;
            let out: i64;
            // SAFETY: jak w `avx2::add1_sub1_and_pairwise_dot_one`; używa tylko caller-saved v0..v6 i v16..v29.
            unsafe {
                std::arch::asm!(
                    "movi v0.8h, #0",
                    "dup v1.8h, {top:w}",
                    "movi v2.4s, #0",
                    "movi v3.4s, #0",
                    "movi v4.4s, #0",
                    "movi v5.4s, #0",
                    "2:",
                    "ldp q16, q17, [{pf_lo}], #32",
                    "ldp q18, q19, [{pa_lo}], #32",
                    "ldp q20, q21, [{ps_lo}], #32",
                    "add v16.8h, v16.8h, v18.8h",
                    "add v17.8h, v17.8h, v19.8h",
                    "sub v16.8h, v16.8h, v20.8h",
                    "sub v17.8h, v17.8h, v21.8h",
                    "stp q16, q17, [{pt_lo}], #32",
                    "ldp q22, q23, [{pf_hi}], #32",
                    "ldp q24, q25, [{pa_hi}], #32",
                    "ldp q26, q27, [{ps_hi}], #32",
                    "add v22.8h, v22.8h, v24.8h",
                    "add v23.8h, v23.8h, v25.8h",
                    "sub v22.8h, v22.8h, v26.8h",
                    "sub v23.8h, v23.8h, v27.8h",
                    "stp q22, q23, [{pt_hi}], #32",
                    "ldp q28, q29, [{pw}], #32",
                    "smax v16.8h, v16.8h, v0.8h",
                    "smin v16.8h, v16.8h, v1.8h",
                    "smax v17.8h, v17.8h, v0.8h",
                    "smin v17.8h, v17.8h, v1.8h",
                    "smax v22.8h, v22.8h, v0.8h",
                    "smin v22.8h, v22.8h, v1.8h",
                    "smax v23.8h, v23.8h, v0.8h",
                    "smin v23.8h, v23.8h, v1.8h",
                    "mul v22.8h, v22.8h, v28.8h",
                    "mul v23.8h, v23.8h, v29.8h",
                    "smlal v2.4s, v16.4h, v22.4h",
                    "smlal2 v3.4s, v16.8h, v22.8h",
                    "smlal v4.4s, v17.4h, v23.4h",
                    "smlal2 v5.4s, v17.8h, v23.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "movi v6.2d, #0",
                    "sadalp v6.2d, v2.4s",
                    "sadalp v6.2d, v3.4s",
                    "sadalp v6.2d, v4.4s",
                    "sadalp v6.2d, v5.4s",
                    "addp d6, v6.2d",
                    "fmov {out}, d6",
                    pt_lo = inout(reg) pt_lo => _,
                    pt_hi = inout(reg) pt_hi => _,
                    pf_lo = inout(reg) pf_lo => _,
                    pf_hi = inout(reg) pf_hi => _,
                    pa_lo = inout(reg) pa_lo => _,
                    pa_hi = inout(reg) pa_hi => _,
                    ps_lo = inout(reg) ps_lo => _,
                    ps_hi = inout(reg) ps_hi => _,
                    pw = inout(reg) pw => _,
                    cnt = inout(reg) cnt => _,
                    top = in(reg) top,
                    out = out(reg) out,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _,
                    options(nostack),
                );
            }
            out
        }

        /// Fuzja `to = from + a - s1 - s2` oraz `Σ clamp(to[i]) * clamp(to[i + half]) * w[i]`
        /// dla jednej perspektywy (`half % 16 == 0`, `16 <= half <= 2048`).
        #[target_feature(enable = "neon")]
        #[allow(clippy::too_many_arguments)]
        pub fn add1_sub2_and_pairwise_dot_one(
            to: &mut [i16],
            from: &[i16],
            a: &[i16],
            s1: &[i16],
            s2: &[i16],
            w: &[i16],
            qa: i32,
        ) -> i64 {
            let half = to.len() / 2;
            debug_assert!(
                to.len() == 2 * half
                    && from.len() >= 2 * half
                    && a.len() >= 2 * half
                    && s1.len() >= 2 * half
                    && s2.len() >= 2 * half
                    && w.len() >= half
                    && half >= 16
                    && half.is_multiple_of(16)
                    && half <= 2048
            );
            let pt_lo = to.as_mut_ptr();
            let pt_hi = unsafe { pt_lo.add(half) };
            let pf_lo = from.as_ptr();
            let pf_hi = unsafe { pf_lo.add(half) };
            let pa_lo = a.as_ptr();
            let pa_hi = unsafe { pa_lo.add(half) };
            let ps1_lo = s1.as_ptr();
            let ps1_hi = unsafe { ps1_lo.add(half) };
            let ps2_lo = s2.as_ptr();
            let ps2_hi = unsafe { ps2_lo.add(half) };
            let pw = w.as_ptr();
            let cnt = half / 16;
            let top = qa.clamp(0, 255) as u32;
            let out: i64;
            // SAFETY: jak w `add1_sub1_and_pairwise_dot_one`.
            unsafe {
                std::arch::asm!(
                    "movi v0.8h, #0",
                    "dup v1.8h, {top:w}",
                    "movi v2.4s, #0",
                    "movi v3.4s, #0",
                    "movi v4.4s, #0",
                    "movi v5.4s, #0",
                    "2:",
                    "ldp q16, q17, [{pf_lo}], #32",
                    "ldp q18, q19, [{pa_lo}], #32",
                    "ldp q20, q21, [{ps1_lo}], #32",
                    "add v16.8h, v16.8h, v18.8h",
                    "add v17.8h, v17.8h, v19.8h",
                    "ldp q18, q19, [{ps2_lo}], #32",
                    "sub v16.8h, v16.8h, v20.8h",
                    "sub v17.8h, v17.8h, v21.8h",
                    "sub v16.8h, v16.8h, v18.8h",
                    "sub v17.8h, v17.8h, v19.8h",
                    "stp q16, q17, [{pt_lo}], #32",
                    "ldp q22, q23, [{pf_hi}], #32",
                    "ldp q24, q25, [{pa_hi}], #32",
                    "ldp q26, q27, [{ps1_hi}], #32",
                    "add v22.8h, v22.8h, v24.8h",
                    "add v23.8h, v23.8h, v25.8h",
                    "ldp q24, q25, [{ps2_hi}], #32",
                    "sub v22.8h, v22.8h, v26.8h",
                    "sub v23.8h, v23.8h, v27.8h",
                    "sub v22.8h, v22.8h, v24.8h",
                    "sub v23.8h, v23.8h, v25.8h",
                    "stp q22, q23, [{pt_hi}], #32",
                    "ldp q28, q29, [{pw}], #32",
                    "smax v16.8h, v16.8h, v0.8h",
                    "smin v16.8h, v16.8h, v1.8h",
                    "smax v17.8h, v17.8h, v0.8h",
                    "smin v17.8h, v17.8h, v1.8h",
                    "smax v22.8h, v22.8h, v0.8h",
                    "smin v22.8h, v22.8h, v1.8h",
                    "smax v23.8h, v23.8h, v0.8h",
                    "smin v23.8h, v23.8h, v1.8h",
                    "mul v22.8h, v22.8h, v28.8h",
                    "mul v23.8h, v23.8h, v29.8h",
                    "smlal v2.4s, v16.4h, v22.4h",
                    "smlal2 v3.4s, v16.8h, v22.8h",
                    "smlal v4.4s, v17.4h, v23.4h",
                    "smlal2 v5.4s, v17.8h, v23.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "movi v6.2d, #0",
                    "sadalp v6.2d, v2.4s",
                    "sadalp v6.2d, v3.4s",
                    "sadalp v6.2d, v4.4s",
                    "sadalp v6.2d, v5.4s",
                    "addp d6, v6.2d",
                    "fmov {out}, d6",
                    pt_lo = inout(reg) pt_lo => _,
                    pt_hi = inout(reg) pt_hi => _,
                    pf_lo = inout(reg) pf_lo => _,
                    pf_hi = inout(reg) pf_hi => _,
                    pa_lo = inout(reg) pa_lo => _,
                    pa_hi = inout(reg) pa_hi => _,
                    ps1_lo = inout(reg) ps1_lo => _,
                    ps1_hi = inout(reg) ps1_hi => _,
                    ps2_lo = inout(reg) ps2_lo => _,
                    ps2_hi = inout(reg) ps2_hi => _,
                    pw = inout(reg) pw => _,
                    cnt = inout(reg) cnt => _,
                    top = in(reg) top,
                    out = out(reg) out,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _,
                    options(nostack),
                );
            }
            out
        }

        #[target_feature(enable = "neon")]
        pub fn add2_sub2(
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
            let (pt, pf) = (to.as_mut_ptr(), from.as_ptr());
            let (pa1, pa2, ps1, ps2) = (a1.as_ptr(), a2.as_ptr(), s1.as_ptr(), s2.as_ptr());
            let mut i = 0;
            while i + 32 <= n {
                // SAFETY: i + 32 <= n; `to` nie zachodzi na wejścia (osobne pożyczki).
                unsafe {
                    let a0 = vaddq_s16(vld1q_s16(pa1.add(i)), vld1q_s16(pa2.add(i)));
                    let v0 = vaddq_s16(vld1q_s16(pf.add(i)), a0);
                    let s0 = vaddq_s16(vld1q_s16(ps1.add(i)), vld1q_s16(ps2.add(i)));
                    let a1v = vaddq_s16(vld1q_s16(pa1.add(i + 8)), vld1q_s16(pa2.add(i + 8)));
                    let v1 = vaddq_s16(vld1q_s16(pf.add(i + 8)), a1v);
                    let s1v = vaddq_s16(vld1q_s16(ps1.add(i + 8)), vld1q_s16(ps2.add(i + 8)));
                    vst1q_s16(pt.add(i), vsubq_s16(v0, s0));
                    vst1q_s16(pt.add(i + 8), vsubq_s16(v1, s1v));

                    let a2v = vaddq_s16(vld1q_s16(pa1.add(i + 16)), vld1q_s16(pa2.add(i + 16)));
                    let v2 = vaddq_s16(vld1q_s16(pf.add(i + 16)), a2v);
                    let s2v = vaddq_s16(vld1q_s16(ps1.add(i + 16)), vld1q_s16(ps2.add(i + 16)));
                    let a3 = vaddq_s16(vld1q_s16(pa1.add(i + 24)), vld1q_s16(pa2.add(i + 24)));
                    let v3 = vaddq_s16(vld1q_s16(pf.add(i + 24)), a3);
                    let s3 = vaddq_s16(vld1q_s16(ps1.add(i + 24)), vld1q_s16(ps2.add(i + 24)));
                    vst1q_s16(pt.add(i + 16), vsubq_s16(v2, s2v));
                    vst1q_s16(pt.add(i + 24), vsubq_s16(v3, s3));
                }
                i += 32;
            }
            while i + 8 <= n {
                // SAFETY: i + 8 <= n.
                unsafe {
                    let a = vaddq_s16(vld1q_s16(pa1.add(i)), vld1q_s16(pa2.add(i)));
                    let v = vaddq_s16(vld1q_s16(pf.add(i)), a);
                    let s = vaddq_s16(vld1q_s16(ps1.add(i)), vld1q_s16(ps2.add(i)));
                    vst1q_s16(pt.add(i), vsubq_s16(v, s));
                }
                i += 8;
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

        /// `to = base + Σ rows` modulo 2^16: bloki po 64 elementy (8 rejestrów), żeby każdy
        /// wiersz był czytany sekwencyjnie, a lista `rows` przechodzona rzadko.
        #[target_feature(enable = "neon")]
        pub fn sum_rows(to: &mut [i16], base: &[i16], rows: &[&[i16]]) {
            let mut n = to.len().min(base.len());
            for r in rows {
                n = n.min(r.len());
            }
            let pt = to.as_mut_ptr();
            let pb = base.as_ptr();
            let mut i = 0usize;
            while i + 64 <= n {
                // SAFETY: i + 64 <= n.
                let mut v: [int16x8_t; 8] =
                    std::array::from_fn(|k| unsafe { vld1q_s16(pb.add(i + 8 * k)) });
                for r in rows {
                    let pr = r.as_ptr();
                    for (k, vk) in v.iter_mut().enumerate() {
                        // SAFETY: i + 64 <= n <= r.len().
                        *vk = vaddq_s16(*vk, unsafe { vld1q_s16(pr.add(i + 8 * k)) });
                    }
                }
                for (k, vk) in v.iter().enumerate() {
                    // SAFETY: i + 64 <= n <= to.len().
                    unsafe { vst1q_s16(pt.add(i + 8 * k), *vk) };
                }
                i += 64;
            }
            while i + 8 <= n {
                // SAFETY: i + 8 <= n.
                unsafe {
                    let mut v = vld1q_s16(pb.add(i));
                    for r in rows {
                        v = vaddq_s16(v, vld1q_s16(r.as_ptr().add(i)));
                    }
                    vst1q_s16(pt.add(i), v);
                }
                i += 8;
            }
            for k in i..n {
                let mut v = base[k];
                for r in rows {
                    v = v.wrapping_add(r[k]);
                }
                to[k] = v;
            }
        }

        /// `acc = acc + Σ adds - Σ subs` modulo 2^16 (wersja NEON: bloki po 64 elementy).
        #[target_feature(enable = "neon")]
        pub fn add_sub_rows_inplace(acc: &mut [i16], adds: &[&[i16]], subs: &[&[i16]]) {
            let mut n = acc.len();
            for r in adds.iter().chain(subs.iter()) {
                n = n.min(r.len());
            }
            let pa = acc.as_mut_ptr();
            let mut i = 0usize;
            while i + 64 <= n {
                // SAFETY: i + 64 <= n.
                let mut v: [int16x8_t; 8] =
                    std::array::from_fn(|k| unsafe { vld1q_s16(pa.add(i + 8 * k)) });
                for r in adds {
                    let pr = r.as_ptr();
                    for (k, vk) in v.iter_mut().enumerate() {
                        // SAFETY: i + 64 <= n <= r.len().
                        *vk = vaddq_s16(*vk, unsafe { vld1q_s16(pr.add(i + 8 * k)) });
                    }
                }
                for r in subs {
                    let pr = r.as_ptr();
                    for (k, vk) in v.iter_mut().enumerate() {
                        // SAFETY: i + 64 <= n <= r.len().
                        *vk = vsubq_s16(*vk, unsafe { vld1q_s16(pr.add(i + 8 * k)) });
                    }
                }
                for (k, vk) in v.iter().enumerate() {
                    // SAFETY: i + 64 <= n <= acc.len().
                    unsafe { vst1q_s16(pa.add(i + 8 * k), *vk) };
                }
                i += 64;
            }
            while i + 8 <= n {
                // SAFETY: i + 8 <= n.
                unsafe {
                    let mut v = vld1q_s16(pa.add(i));
                    for r in adds {
                        v = vaddq_s16(v, vld1q_s16(r.as_ptr().add(i)));
                    }
                    for r in subs {
                        v = vsubq_s16(v, vld1q_s16(r.as_ptr().add(i)));
                    }
                    vst1q_s16(pa.add(i), v);
                }
                i += 8;
            }
            for k in i..n {
                let mut v = acc[k];
                for r in adds {
                    v = v.wrapping_add(r[k]);
                }
                for r in subs {
                    v = v.wrapping_sub(r[k]);
                }
                acc[k] = v;
            }
        }

        /// `dst = acc = acc + Σ adds - Σ subs` modulo 2^16 w jednym przebiegu NEON (64 el. / iteracja).
        #[target_feature(enable = "neon")]
        pub fn add_sub_rows_inplace_copy(
            acc: &mut [i16],
            dst: &mut [i16],
            adds: &[&[i16]],
            subs: &[&[i16]],
        ) {
            let mut n = acc.len().min(dst.len());
            for r in adds.iter().chain(subs.iter()) {
                n = n.min(r.len());
            }
            let pa = acc.as_mut_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 64 <= n {
                // SAFETY: i + 64 <= n.
                let mut v: [int16x8_t; 8] =
                    std::array::from_fn(|k| unsafe { vld1q_s16(pa.add(i + 8 * k)) });
                for r in adds {
                    let pr = r.as_ptr();
                    for (k, vk) in v.iter_mut().enumerate() {
                        // SAFETY: i + 64 <= n <= r.len().
                        *vk = vaddq_s16(*vk, unsafe { vld1q_s16(pr.add(i + 8 * k)) });
                    }
                }
                for r in subs {
                    let pr = r.as_ptr();
                    for (k, vk) in v.iter_mut().enumerate() {
                        // SAFETY: i + 64 <= n <= r.len().
                        *vk = vsubq_s16(*vk, unsafe { vld1q_s16(pr.add(i + 8 * k)) });
                    }
                }
                for (k, vk) in v.iter().enumerate() {
                    // SAFETY: i + 64 <= n <= acc.len(), dst.len().
                    unsafe {
                        vst1q_s16(pa.add(i + 8 * k), *vk);
                        vst1q_s16(pd.add(i + 8 * k), *vk);
                    }
                }
                i += 64;
            }
            while i + 8 <= n {
                // SAFETY: i + 8 <= n.
                unsafe {
                    let mut v = vld1q_s16(pa.add(i));
                    for r in adds {
                        v = vaddq_s16(v, vld1q_s16(r.as_ptr().add(i)));
                    }
                    for r in subs {
                        v = vsubq_s16(v, vld1q_s16(r.as_ptr().add(i)));
                    }
                    vst1q_s16(pa.add(i), v);
                    vst1q_s16(pd.add(i), v);
                }
                i += 8;
            }
            for k in i..n {
                let mut v = acc[k];
                for r in adds {
                    v = v.wrapping_add(r[k]);
                }
                for r in subs {
                    v = v.wrapping_sub(r[k]);
                }
                acc[k] = v;
                dst[k] = v;
            }
        }

        /// v3 L1 (16 wyjść) ze sztuczką z przesunięciem jak w AVX2: raz liczy
        /// `p' = clamp(a)·clamp(b) - 32768` (dokładne w i16: `p ∈ [0, 65025]`), potem dla
        /// bloku 8 wyjść `vmlal_s16(p', w)` z wierszowego `w1_rows` (i16, bez rozszerzania
        /// i8 — sieć mieści się w L1D) i na końcu korekta `w1_corr = 32768·Σw` przez
        /// [`super::v3_l1_dots_tail_off`]. Oba kierunki w tych samych akumulatorach: na tor
        /// i32 trafia `h/8 <= 512` iloczynów `|p'·w| <= 32768·127`, razem < 2^31.
        ///
        /// Wymaga `us/them >= 2*half`, `w1_rows >= L1*2*half`, `half <= MAX_HIDDEN/2`,
        /// wag w `±127`, `qa <= 255` i poprawnej `w1_corr` (sprawdza wywołujący).
        #[target_feature(enable = "neon")]
        #[allow(clippy::too_many_arguments)]
        pub fn v3_l1_dots_small_packed(
            us: &[i16],
            them: &[i16],
            half: usize,
            qa: i32,
            w1_rows: &[i16],
            w1_corr: &[i64; crate::L1],
            out: &mut [i64; crate::L1],
        ) {
            let h = 2 * half;
            assert!(
                h <= us.len()
                    && h <= them.len()
                    && crate::L1 * h <= w1_rows.len()
                    && h <= crate::MAX_HIDDEN
            );
            let vec_len = (half / 8) * 8;
            out.fill(0);
            if vec_len > 0 {
                let zero = vdupq_n_s16(0);
                let top = vdupq_n_s16(qa.clamp(0, 255) as i16);
                let sign = vdupq_n_s16(i16::MIN);
                let mut pbuf = std::mem::MaybeUninit::<[i16; crate::MAX_HIDDEN]>::uninit();
                let pp = pbuf.as_mut_ptr().cast::<i16>();
                for (persp, src) in [us, them].into_iter().enumerate() {
                    let (p1, p2) = (src.as_ptr(), src[half..].as_ptr());
                    let mut j = 0;
                    while j < vec_len {
                        // SAFETY: j + 8 <= vec_len <= half; zapis do pp w granicach
                        // 2 * vec_len <= h <= MAX_HIDDEN.
                        unsafe {
                            let c1 = clamp_s16(vld1q_s16(p1.add(j)), zero, top);
                            let c2 = clamp_s16(vld1q_s16(p2.add(j)), zero, top);
                            let p = veorq_s16(vmulq_s16(c1, c2), sign);
                            vst1q_s16(pp.add(persp * vec_len + j), p);
                        }
                        j += 8;
                    }
                }
                let pw = w1_rows.as_ptr();
                for block in 0..2 {
                    let o_base = block * 8;
                    let mut lo = [vdupq_n_s32(0); 8];
                    let mut hi = [vdupq_n_s32(0); 8];
                    for persp in 0..2 {
                        // SAFETY: wiersz (o_base + k) ma długość h; persp * half + vec_len <= h.
                        let rows: [*const i16; 8] = std::array::from_fn(|k| unsafe {
                            pw.add((o_base + k) * h + persp * half)
                        });
                        // SAFETY: pp zapisany w [0, 2 * vec_len).
                        let pbase = unsafe { pp.add(persp * vec_len) };
                        let mut j = 0;
                        while j < vec_len {
                            // SAFETY: j + 8 <= vec_len (pp i wiersze w granicach jak wyżej).
                            let pv = unsafe { vld1q_s16(pbase.add(j)) };
                            for k in 0..8 {
                                let wv = unsafe { vld1q_s16(rows[k].add(j)) };
                                (lo[k], hi[k]) = mla8(lo[k], hi[k], pv, wv);
                            }
                            j += 8;
                        }
                    }
                    for k in 0..8 {
                        out[o_base + k] = vaddlvq_s32(lo[k]) + vaddlvq_s32(hi[k]);
                    }
                }
            }
            super::v3_l1_dots_tail_off(us, them, half, qa, w1_rows, vec_len, w1_corr, out);
        }

        /// 4 doty `a1 · w2[o..o+4]` (wiersze po `L1 = 16`) w jednym wektorze i32.
        /// Na tor maks. `4·32385·1024`, suma 16 iloczynów `<= 530_595_840 < 2^31`.
        #[inline]
        #[target_feature(enable = "neon")]
        fn l2_dots4(va: [int16x8_t; 2], pw: *const i16, o: usize) -> int32x4_t {
            let s: [int32x4_t; 4] = std::array::from_fn(|k| {
                // SAFETY: wywołujący gwarantuje `w2.len() >= (o + 4) * L1`.
                let (w0, w1) = unsafe {
                    let r = pw.add((o + k) * crate::L1);
                    (vld1q_s16(r), vld1q_s16(r.add(8)))
                };
                let x = vmull_s16(vget_low_s16(va[0]), vget_low_s16(w0));
                let x = vmlal_high_s16(x, va[0], w0);
                let x = vmlal_s16(x, vget_low_s16(va[1]), vget_low_s16(w1));
                vmlal_high_s16(x, va[1], w1)
            });
            vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn load_a1(a1: &[i16; crate::L1]) -> [int16x8_t; 2] {
            // SAFETY: `a1` ma dokładnie 16 elementów.
            unsafe { [vld1q_s16(a1.as_ptr()), vld1q_s16(a1.as_ptr().add(8))] }
        }

        #[target_feature(enable = "neon")]
        pub fn v3_l2_dots_small(a1: &[i16; crate::L1], w2: &[i16], out: &mut [i64; crate::L2]) {
            assert!(w2.len() >= crate::L1 * crate::L2);
            let va = load_a1(a1);
            for o in (0..crate::L2).step_by(4) {
                let d = l2_dots4(va, w2.as_ptr(), o);
                let lo = vmovl_s32(vget_low_s32(d));
                let hi = vmovl_high_s32(d);
                // SAFETY: o + 4 <= L2 = out.len().
                unsafe {
                    vst1q_s64(out.as_mut_ptr().add(o), lo);
                    vst1q_s64(out.as_mut_ptr().add(o + 2), hi);
                }
            }
        }

        #[target_feature(enable = "neon")]
        pub fn v3_l2_dots_small_i32(a1: &[i16; crate::L1], w2: &[i16], out: &mut [i32; crate::L2]) {
            assert!(w2.len() >= crate::L1 * crate::L2);
            let va = load_a1(a1);
            for o in (0..crate::L2).step_by(4) {
                let d = l2_dots4(va, w2.as_ptr(), o);
                // SAFETY: o + 4 <= L2 = out.len().
                unsafe { vst1q_s32(out.as_mut_ptr().add(o), d) };
            }
        }

        /// `clamp(z, 0, 16320)^2 / 16320` dla 4 torów. Dzielenie dokładne bez dzielenia:
        /// `n / 16320 = (n >> 6) / 255 = ((n >> 6) · 4210753) >> 30` dla `n = y² <= 16320²`
        /// (sprawdzone wyczerpująco w teście `neon_div_s16320_is_exact`).
        #[inline]
        #[target_feature(enable = "neon")]
        fn screlu_s16320_x4(z: int32x4_t) -> uint16x4_t {
            let y = vminq_s32(vmaxq_s32(z, vdupq_n_s32(0)), vdupq_n_s32(16320));
            let n = vreinterpretq_u32_s32(vmulq_s32(y, y));
            let x = vshrq_n_u32::<6>(n);
            let m = vdupq_n_u32(4_210_753);
            let lo = vmull_u32(vget_low_u32(x), vget_low_u32(m));
            let hi = vmull_high_u32(x, m);
            let q = vcombine_u32(vshrn_n_u64::<30>(lo), vshrn_n_u64::<30>(hi));
            vmovn_u32(q)
        }

        #[target_feature(enable = "neon")]
        pub fn v3_screlu_s16320(inputs: &[i32], out: &mut [i16]) {
            let n = inputs.len().min(out.len());
            let mut i = 0;
            while i + 4 <= n {
                // SAFETY: i + 4 <= n.
                unsafe {
                    let z = vld1q_s32(inputs.as_ptr().add(i));
                    let q = vreinterpret_s16_u16(screlu_s16320_x4(z));
                    vst1_s16(out.as_mut_ptr().add(i), q);
                }
                i += 4;
            }
            if i < n {
                super::v3_screlu_s16320_impl(&inputs[i..n], &mut out[i..n]);
            }
        }

        /// L2 dla `QA = 255, QB = 64`: doty i32, `trunc(dot / 64) + b2`, SCReLU `S = 16320`.
        /// Kontrakt jak w AVX2: `dot/64 + b2` mieści się w i32 (`small_biases`).
        #[target_feature(enable = "neon")]
        pub fn v3_l2_screlu_qa255_qb64(
            a1: &[i16; crate::L1],
            w2: &[i16],
            b2: &[i32; crate::L2],
            out: &mut [i16; crate::L2],
        ) {
            assert!(w2.len() >= crate::L1 * crate::L2);
            let va = load_a1(a1);
            for o in (0..crate::L2).step_by(4) {
                let d = l2_dots4(va, w2.as_ptr(), o);
                // trunc(d / 64) = (d + ((d >> 31) & 63)) >> 6
                let q = vshrq_n_s32::<6>(vaddq_s32(
                    d,
                    vandq_s32(vshrq_n_s32::<31>(d), vdupq_n_s32(63)),
                ));
                // SAFETY: o + 4 <= L2 = b2.len() = out.len().
                unsafe {
                    let z = vaddq_s32(q, vld1q_s32(b2.as_ptr().add(o)));
                    let y = vreinterpret_s16_u16(screlu_s16320_x4(z));
                    vst1_s16(out.as_mut_ptr().add(o), y);
                }
            }
        }

        /// v3 L3: dot małych aktywacji (`0..=32385`) i wag `±1024`; bloki po 32 elementy
        /// (8 iloczynów na tor i32), redukcja bloku do i64.
        #[target_feature(enable = "neon")]
        pub fn v3_dot_i16_small(a: &[i16], w: &[i16]) -> i64 {
            let n = a.len().min(w.len());
            let (pa, pw) = (a.as_ptr(), w.as_ptr());
            let mut total = 0i64;
            let mut i = 0usize;
            while i + 8 <= n {
                let end = ((i + 32).min(n) / 8) * 8;
                let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
                while i < end {
                    // SAFETY: i + 8 <= end <= n.
                    let (va, vw) = unsafe { (vld1q_s16(pa.add(i)), vld1q_s16(pw.add(i))) };
                    (lo, hi) = mla8(lo, hi, va, vw);
                    i += 8;
                }
                total += vaddlvq_s32(lo) + vaddlvq_s32(hi);
            }
            for k in i..n {
                total += i64::from(a[k]) * i64::from(w[k]);
            }
            total
        }
    }

    /// Czy używać wersji NEON (aarch64; stała `true` w release, w testach `POTATOZERO_BEZ_SIMD=1` wyłącza).
    #[cfg(all(target_arch = "aarch64", not(test)))]
    #[inline(always)]
    pub fn neon() -> bool {
        true
    }

    #[cfg(all(target_arch = "aarch64", test))]
    #[inline]
    pub fn neon() -> bool {
        use std::sync::atomic::{AtomicU8, Ordering};
        static STAN: AtomicU8 = AtomicU8::new(0);
        match STAN.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let tak = std::env::var_os("POTATOZERO_BEZ_SIMD").is_none();
                STAN.store(if tak { 1 } else { 2 }, Ordering::Relaxed);
                tak
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    pub fn neon() -> bool {
        false
    }

    /// Czy działa jakakolwiek ścieżka SIMD (AVX2 albo NEON) — wybór szybkiej ścieżki v3.
    #[inline]
    pub fn fast() -> bool {
        avx2() || neon()
    }

    /// Czy używać wersji AVX2 (stała `true` w release z `-C target-feature=+avx2` / `native`).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(test)))]
    #[inline(always)]
    pub fn avx2() -> bool {
        true
    }

    /// Wersja runtime dla buildów bez statycznego AVX2 oraz testów (`POTATOZERO_BEZ_SIMD=1`).
    #[cfg(all(target_arch = "x86_64", any(not(target_feature = "avx2"), test)))]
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
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::screlu_dot_small(acc, w, qa) };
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
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe {
                neon::screlu_dot_small(us, w_us, qa) + neon::screlu_dot_small(them, w_them, qa)
            };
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
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe {
                neon::pairwise_dot_small_pair(us_a, us_b, w_us, them_a, them_b, w_them, qa)
            };
        }
        pairwise_dot_small_impl(us_a, us_b, w_us, qa)
            + pairwise_dot_small_impl(them_a, them_b, w_them, qa)
    }

    /// v3: iloczyny CReLU połów obu perspektyw do bufora `out` (długość ≥ 2·half).
    ///
    /// # Panics
    /// Panikuje, gdy `us`, `them` lub `out` są krótsze niż `2 * half`.
    #[inline]
    pub fn v3_pairwise_products(us: &[i16], them: &[i16], half: usize, qa: i32, out: &mut [i32]) {
        assert!(
            half <= us.len() / 2 && half <= them.len() / 2 && half <= out.len() / 2,
            "v3_pairwise_products: half={half} wymaga buforów długości co najmniej {} \
             (us={}, them={}, out={})",
            half.saturating_mul(2),
            us.len(),
            them.len(),
            out.len()
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2 (sprawdzone w `avx2()`); długości sprawdzone wyżej.
            return unsafe { avx2::v3_pairwise_products(us, them, half, qa, out) };
        }
        v3_pairwise_products_impl(us, them, half, qa, out)
    }

    /// v3: dokładny iloczyn skalarny `i32 × i16 -> i64`.
    #[inline]
    pub fn dot_i32_i16(a: &[i32], w: &[i16]) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2 (sprawdzone w `avx2()`).
            return unsafe { avx2::dot_i32_i16(a, w) };
        }
        dot_i32_i16_impl(a, w)
    }

    /// `to = from + a - s` (modulo 2^16).
    #[inline]
    pub fn add1_sub1(to: &mut [i16], from: &[i16], a: &[i16], s: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: jak wyżej.
            return unsafe { avx2::add1_sub1(to, from, a, s) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::add1_sub1(to, from, a, s) };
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
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::add1_sub2(to, from, a, s1, s2) };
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
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::add2_sub2(to, from, a1, a2, s1, s2) };
        }
        add2_sub2_impl(to, from, a1, a2, s1, s2)
    }

    /// v3: wszystkie 16 wyjść L1 w jednym przebiegu (dokładny wzór jak w `output_v3`).
    /// Wymaga wag `w1` w `-127..=127` i `qa` w `0..=255` (dla innych wynik może być
    /// niepoprawny w wersji AVX2; używane tylko po sprawdzeniu `small_weights`).
    ///
    /// # Panics
    /// Gdy `us`, `them` mają mniej niż `2 * half` albo `w1` mniej niż `L1 * 2 * half`.
    #[inline]
    pub fn v3_l1_dots_small(
        us: &[i16],
        them: &[i16],
        half: usize,
        qa: i32,
        w1: &[i16],
        out: &mut [i64; crate::L1],
    ) {
        debug_assert!((0..=255).contains(&qa));
        let h = half.saturating_mul(2);
        assert!(
            h <= us.len() && h <= them.len() && crate::L1.saturating_mul(h) <= w1.len(),
            "v3_l1_dots_small: half={half} wymaga us/them >= {h} i w1 >= {} \
             (us={}, them={}, w1={})",
            crate::L1.saturating_mul(h),
            us.len(),
            them.len(),
            w1.len()
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2, długości sprawdzone wyżej, wagi w ±127
            // wymagane kontraktem (sprawdzane przez `V3Weights::small_weights`).
            return unsafe { avx2::v3_l1_dots_small(us, them, half, qa, w1, out) };
        }
        v3_l1_dots_small_impl(us, them, half, qa, w1, out)
    }

    /// v3 L1 ze spakowanym `w1_fast` (pochodna [`v3_l1_dots_small`]); wynik bitowo równy.
    /// Gdy brak AVX2, brak pełnego chunkowania (`half < 16`) albo pusty/za krótki bufor
    /// `w1_packed`, liczy z wierszowego `w1_rows` (bez korekty `w1_corr`).
    ///
    /// # Panics
    /// Gdy `us`, `them` mają mniej niż `2 * half`, `w1_rows` mniej niż `L1 * 2 * half`
    /// albo `half > MAX_HIDDEN / 2`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn v3_l1_dots_small_packed(
        us: &[i16],
        them: &[i16],
        half: usize,
        qa: i32,
        w1_packed: &[i8],
        w1_rows: &[i16],
        w1_corr: &[i64; crate::L1],
        out: &mut [i64; crate::L1],
    ) {
        debug_assert!((0..=255).contains(&qa));
        let h = half.saturating_mul(2);
        assert!(
            h <= us.len()
                && h <= them.len()
                && crate::L1.saturating_mul(h) <= w1_rows.len()
                && half <= crate::MAX_HIDDEN / 2,
            "v3_l1_dots_small_packed: half={half} wymaga us/them >= {h}, w1 >= {} \
             i half <= {} (us={}, them={}, w1={})",
            crate::L1.saturating_mul(h),
            crate::MAX_HIDDEN / 2,
            us.len(),
            them.len(),
            w1_rows.len()
        );
        let chunks = half / 16;
        #[cfg(target_arch = "x86_64")]
        if avx2() && chunks > 0 && w1_packed.len() >= chunks.saturating_mul(512) {
            // SAFETY: procesor ma AVX2, długości sprawdzone, spakowany układ kompletny
            // dla pełnych chunków; wagi w ±127 wymagane kontraktem (i8).
            return unsafe {
                avx2::v3_l1_dots_small_packed(us, them, half, qa, w1_packed, w1_rows, w1_corr, out)
            };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() && chunks > 0 && w1_packed.len() >= chunks.saturating_mul(512) {
            // Pełny `w1_packed` = poprawna `w1_corr` (NEON czyta wiersze `w1_rows`).
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe {
                neon::v3_l1_dots_small_packed(us, them, half, qa, w1_rows, w1_corr, out)
            };
        }
        // Ścieżka bez offsetu: oryginalny wzór (korekta nie jest używana).
        v3_l1_dots_small_impl(us, them, half, qa, w1_rows, out)
    }

    /// Wariant [`v3_l1_dots_small_packed`] z pętlą bloku 8 wyjść w inline asm AVX2
    /// (eksperyment wydajnościowy; ten sam wynik co ścieżka intrinsics).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn v3_l1_dots_small_packed_asm(
        us: &[i16],
        them: &[i16],
        half: usize,
        qa: i32,
        w1_packed: &[i8],
        w1_rows: &[i16],
        w1_corr: &[i64; crate::L1],
        out: &mut [i64; crate::L1],
    ) {
        debug_assert!((0..=255).contains(&qa));
        let h = half.saturating_mul(2);
        assert!(
            h <= us.len()
                && h <= them.len()
                && crate::L1.saturating_mul(h) <= w1_rows.len()
                && half <= crate::MAX_HIDDEN / 2,
            "v3_l1_dots_small_packed_asm: half={half} poza zakresem/za krótkie bufory"
        );
        let chunks = half / 16;
        #[cfg(target_arch = "x86_64")]
        if avx2() && chunks > 0 && w1_packed.len() >= chunks.saturating_mul(512) {
            // SAFETY: procesor ma AVX2, długości sprawdzone, spakowany układ kompletny.
            return unsafe {
                avx2::v3_l1_dots_small_packed_asm(
                    us, them, half, qa, w1_packed, w1_rows, w1_corr, out,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() && chunks > 0 && w1_packed.len() >= chunks.saturating_mul(512) {
            // Pełny `w1_packed` = poprawna `w1_corr` (NEON czyta wiersze `w1_rows`).
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe {
                neon::v3_l1_dots_small_packed(us, them, half, qa, w1_rows, w1_corr, out)
            };
        }
        v3_l1_dots_small_impl(us, them, half, qa, w1_rows, out)
    }

    /// v3: dokładny iloczyn skalarny `i16 × i16 -> i64` (dowolne wartości `i16`).
    #[inline]
    pub fn dot_i16_i16(a: &[i16], w: &[i16]) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2.
            return unsafe { avx2::dot_i16_i16(a, w) };
        }
        dot_i16_i16_impl(a, w)
    }

    /// v3 L2: 32 doty `a1 · w2[o]` dla małych aktywacji (`0..=32385`) i wag `±1024`.
    #[inline]
    pub fn v3_l2_dots_small(a1: &[i16; crate::L1], w2: &[i16], out: &mut [i64; crate::L2]) {
        assert!(
            w2.len() >= crate::L1 * crate::L2,
            "v3_l2_dots_small: w2={} < {}",
            w2.len(),
            crate::L1 * crate::L2
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; zakresy wartości wymagane kontraktem
            // (ścieżka małych wag i S <= 32385).
            return unsafe { avx2::v3_l2_dots_small(a1, w2, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::v3_l2_dots_small(a1, w2, out) };
        }
        v3_l2_dots_small_impl(a1, w2, out)
    }

    /// v3 L2: 32 doty `a1 · w2[o]` do `i32` (dokładne dla ścieżki małych wag).
    #[inline]
    pub fn v3_l2_dots_small_i32(a1: &[i16; crate::L1], w2: &[i16], out: &mut [i32; crate::L2]) {
        assert!(
            w2.len() >= crate::L1 * crate::L2,
            "v3_l2_dots_small_i32: w2={} < {}",
            w2.len(),
            crate::L1 * crate::L2
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; zakresy wartości wymagane kontraktem.
            return unsafe { avx2::v3_l2_dots_small_i32(a1, w2, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::v3_l2_dots_small_i32(a1, w2, out) };
        }
        v3_l2_dots_small_i32_impl(a1, w2, out)
    }

    /// Dokładny SCReLU dla `S = 16320`: `out[i] = clamp(z,0,16320)^2 / 16320`.
    #[inline]
    pub fn v3_screlu_s16320(inputs: &[i32], out: &mut [i16]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; funkcja przycina zakresy do krótszego.
            return unsafe { avx2::v3_screlu_s16320(inputs, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::v3_screlu_s16320(inputs, out) };
        }
        v3_screlu_s16320_impl(inputs, out)
    }

    /// L2 (`L1 → L2`) dla `QA = 255, QB = 64` z dodaniem `b2` i SCReLU.
    /// Wejście `b2` musi gwarantować brak przepełnienia `i32` w `dot/64 + b2`
    /// (na ścieżce sieci jest to `V3Weights::small_biases`; fallback liczy w i64).
    #[inline]
    pub fn v3_l2_screlu_qa255_qb64(
        a1: &[i16; crate::L1],
        w2: &[i16],
        b2: &[i32; crate::L2],
        out: &mut [i16; crate::L2],
    ) {
        assert!(
            w2.len() >= crate::L1 * crate::L2,
            "v3_l2_screlu_qa255_qb64: w2={} < {}",
            w2.len(),
            crate::L1 * crate::L2
        );
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; zakresy wartości wymagane kontraktem
            // (ścieżka małych wag, małych biasów i S <= 32385).
            return unsafe { avx2::v3_l2_screlu_qa255_qb64(a1, w2, b2, out) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::v3_l2_screlu_qa255_qb64(a1, w2, b2, out) };
        }
        v3_l2_screlu_qa255_qb64_impl(a1, w2, b2, out)
    }

    /// v3: iloczyn skalarny `i16 × i16` dla małych aktywacji (`0..=32385`) i wag `±1024`.
    #[inline]
    pub fn v3_dot_i16_small(a: &[i16], w: &[i16]) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; zakresy wartości wymagane kontraktem.
            return unsafe { avx2::v3_dot_i16_small(a, w) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::v3_dot_i16_small(a, w) };
        }
        dot_i16_i16_impl(a, w)
    }

    /// `to = base + Σ rows` modulo 2^16 (długości przycinane do najkrótszej).
    #[inline]
    pub fn add1_sub1_and_pairwise_dot_one(
        to: &mut [i16],
        from: &[i16],
        a: &[i16],
        s: &[i16],
        w: &[i16],
        qa: i32,
    ) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; `AccStack::evaluate` gwarantuje `half % 32 == 0` i `<= 2048`.
            return unsafe { avx2::add1_sub1_and_pairwise_dot_one(to, from, a, s, w, qa) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64.
            return unsafe { neon::add1_sub1_and_pairwise_dot_one(to, from, a, s, w, qa) };
        }
        add1_sub1_impl(to, from, a, s);
        let h2 = to.len() / 2;
        pairwise_dot_small_impl(&to[..h2], &to[h2..], w, qa)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn add1_sub2_and_pairwise_dot_one(
        to: &mut [i16],
        from: &[i16],
        a: &[i16],
        s1: &[i16],
        s2: &[i16],
        w: &[i16],
        qa: i32,
    ) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2; `AccStack::evaluate` gwarantuje `half % 32 == 0` i `<= 2048`.
            return unsafe { avx2::add1_sub2_and_pairwise_dot_one(to, from, a, s1, s2, w, qa) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64.
            return unsafe { neon::add1_sub2_and_pairwise_dot_one(to, from, a, s1, s2, w, qa) };
        }
        add1_sub2_impl(to, from, a, s1, s2);
        let h2 = to.len() / 2;
        pairwise_dot_small_impl(&to[..h2], &to[h2..], w, qa)
    }

    /// `to = base + Σ rows` modulo 2^16 (długości przycinane do najkrótszej).
    #[inline]
    pub fn sum_rows(to: &mut [i16], base: &[i16], rows: &[&[i16]]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2.
            return unsafe { avx2::sum_rows(to, base, rows) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::sum_rows(to, base, rows) };
        }
        sum_rows_impl(to, base, rows)
    }

    /// `acc = acc + Σ adds - Σ subs` modulo 2^16 (w miejscu, przycinane do najkrótszej).
    #[inline]
    pub fn add_sub_rows_inplace(acc: &mut [i16], adds: &[&[i16]], subs: &[&[i16]]) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2.
            return unsafe { avx2::add_sub_rows_inplace(acc, adds, subs) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::add_sub_rows_inplace(acc, adds, subs) };
        }
        add_sub_rows_inplace_impl(acc, adds, subs)
    }

    /// `dst = acc = acc + Σ adds - Σ subs` modulo 2^16 w jednym przebiegu.
    #[inline]
    pub fn add_sub_rows_inplace_copy(
        acc: &mut [i16],
        dst: &mut [i16],
        adds: &[&[i16]],
        subs: &[&[i16]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: procesor ma AVX2.
            return unsafe { avx2::add_sub_rows_inplace_copy(acc, dst, adds, subs) };
        }
        #[cfg(target_arch = "aarch64")]
        if neon() {
            // SAFETY: NEON jest obowiązkowy na aarch64 (zawsze dostępny).
            return unsafe { neon::add_sub_rows_inplace_copy(acc, dst, adds, subs) };
        }
        add_sub_rows_inplace_copy_impl(acc, dst, adds, subs)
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
                    w0: vec![0; super::super::INPUTS].into(),
                    b0: vec![0],
                    w1: vec![0, 0],
                    b1,
                    v3: None,
                    v4: None,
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
            for n in [133usize, 512, 1024, 1040] {
                let (ua, ub, wu) = (data(n, 3 + n as u64), data(n, 5), data(n, 7));
                let (ta, tb, wt) = (data(n, 11), data(n, 13), data(n, 17));
                let wu: Vec<i16> = wu.into_iter().map(|v| v.clamp(-127, 127)).collect();
                let wt: Vec<i16> = wt.into_iter().map(|v| v.clamp(-127, 127)).collect();
                assert_eq!(
                    pairwise_dot_small_pair(&ua, &ub, &wu, &ta, &tb, &wt, 255),
                    pairwise_dot(&ua, &ub, &wu, 255) + pairwise_dot(&ta, &tb, &wt, 255),
                    "n={n}"
                );
            }
            // Najgorszy przypadek przepełnienia i32 na ścieżce fuzowanej (H=1024 i H=2048).
            for n in [512usize, 1024] {
                let acc = vec![255i16; n];
                for wval in [127i16, -127] {
                    let w = vec![wval; n];
                    let want = 2 * pairwise_dot(&acc, &acc, &w, 255);
                    assert_eq!(
                        pairwise_dot_small_pair(&acc, &acc, &w, &acc, &acc, &w, 255),
                        want,
                        "extreme n={n} w={wval}"
                    );
                }
            }
        }

        #[test]
        fn fused_add_sub_and_pairwise_matches_reference() {
            for h in [64usize, 256, 1024, 2048] {
                let half = h / 2;
                let from = data(h, 11 + h as u64);
                let a = data(h, 23 + h as u64);
                let s1 = data(h, 37 + h as u64);
                let s2 = data(h, 53 + h as u64);
                let w = small_w(half, 71 + h as u64);
                for qa in [0, 1, 181, 255] {
                    let mut want_buf = vec![0i16; h];
                    add1_sub1_impl(&mut want_buf, &from, &a, &s1);
                    let want =
                        pairwise_dot_small_impl(&want_buf[..half], &want_buf[half..], &w, qa);
                    let mut got_buf = vec![0i16; h];
                    let got = add1_sub1_and_pairwise_dot_one(&mut got_buf, &from, &a, &s1, &w, qa);
                    assert_eq!(got_buf, want_buf, "fused1 buf H={h}");
                    assert_eq!(got, want, "fused1 dot H={h} qa={qa}");

                    add1_sub2_impl(&mut want_buf, &from, &a, &s1, &s2);
                    let want2 =
                        pairwise_dot_small_impl(&want_buf[..half], &want_buf[half..], &w, qa);
                    let got2 =
                        add1_sub2_and_pairwise_dot_one(&mut got_buf, &from, &a, &s1, &s2, &w, qa);
                    assert_eq!(got_buf, want_buf, "fused2 buf H={h}");
                    assert_eq!(got2, want2, "fused2 dot H={h} qa={qa}");
                }
            }
            // Skrajne wartości bez przepełnienia i32 dla H = 1024 i 4096.
            for h in [1024usize, 4096] {
                let half = h / 2;
                let from = vec![255i16; h];
                let zero = vec![0i16; h];
                let w_pos = vec![127i16; half];
                let w_neg = vec![-127i16; half];
                for w in [&w_pos, &w_neg] {
                    let mut want_buf = vec![0i16; h];
                    add1_sub1_impl(&mut want_buf, &from, &zero, &zero);
                    let want =
                        pairwise_dot_small_impl(&want_buf[..half], &want_buf[half..], w, 255);
                    let mut got_buf = vec![0i16; h];
                    let got =
                        add1_sub1_and_pairwise_dot_one(&mut got_buf, &from, &zero, &zero, w, 255);
                    assert_eq!(got_buf, want_buf, "fused1 extreme H={h}");
                    assert_eq!(got, want, "fused1 extreme dot H={h}");
                    let got2 = add1_sub2_and_pairwise_dot_one(
                        &mut got_buf,
                        &from,
                        &zero,
                        &zero,
                        &zero,
                        w,
                        255,
                    );
                    assert_eq!(got2, want, "fused2 extreme dot H={h}");
                }
            }
        }

        #[test]
        fn v3_kernels_match_scalar_path() {
            for half in [1, 7, 8, 15, 16, 17, 31, 32, 64, 128, 512] {
                let us = data(2 * half, 3 + half as u64);
                let them = data(2 * half, 19 + half as u64);
                for qa in [0, 1, 181, 255, 1000] {
                    let mut want = vec![0i32; 2 * half];
                    v3_pairwise_products_impl(&us, &them, half, qa, &mut want);
                    let mut got = vec![0i32; 2 * half];
                    v3_pairwise_products(&us, &them, half, qa, &mut got);
                    assert_eq!(got, want, "pairwise half={half} qa={qa}");
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut direct = vec![0i32; 2 * half];
                        // SAFETY: AVX2 sprawdzone powyżej.
                        unsafe {
                            avx2::v3_pairwise_products(&us, &them, half, qa, &mut direct);
                        }
                        assert_eq!(direct, want, "avx2 pairwise half={half} qa={qa}");
                    }
                }
            }
            for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 512, 1024] {
                let a: Vec<i32> = (0..n)
                    .map(|i| match i % 5 {
                        0 => 0,
                        1 => -1,
                        2 => i32::MAX,
                        3 => i32::MIN,
                        _ => (i as i32) * 37 - 1000,
                    })
                    .collect();
                let w = data(n, 77 + n as u64);
                let want = dot_i32_i16_impl(&a, &w);
                assert_eq!(dot_i32_i16(&a, &w), want, "dot n={n}");
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 sprawdzone powyżej.
                    let direct = unsafe { avx2::dot_i32_i16(&a, &w) };
                    assert_eq!(direct, want, "avx2 dot n={n}");
                }
            }
        }

        fn small_w(n: usize, seed: u64) -> Vec<i16> {
            data(n, seed)
                .iter()
                .enumerate()
                .map(|(i, &x)| match i % 5 {
                    0 => 127,
                    1 => -127,
                    _ => x % 128,
                })
                .collect()
        }

        #[test]
        fn v3_l1_dots_small_matches_scalar_and_avx2() {
            for half in [1usize, 7, 15, 16, 17, 31, 32, 64, 128, 512, 2048] {
                let h = 2 * half;
                let us = data(h, 101 + half as u64);
                let them = data(h, 211 + half as u64 * 3);
                let w1 = small_w(crate::L1 * h, 307 + half as u64 * 7);
                let w1_fast = crate::pack_v3_w1(&w1, h);
                let w1_corr = crate::v3_w1_corr(&w1, h);
                let mut us_ext = us.clone();
                let mut them_ext = them.clone();
                for i in 0..h {
                    us_ext[i] = match i % 4 {
                        0 => i16::MAX,
                        1 => i16::MIN,
                        2 => 255,
                        _ => 0,
                    };
                    them_ext[i] = match i % 4 {
                        0 => 0,
                        1 => 255,
                        2 => i16::MIN,
                        _ => i16::MAX,
                    };
                }
                for (label, (u, t)) in [("rand", (&us, &them)), ("ext", (&us_ext, &them_ext))] {
                    for qa in [0i32, 1, 181, 255] {
                        let mut want = [0i64; crate::L1];
                        v3_l1_dots_small_impl(u, t, half, qa, &w1, &mut want);
                        let mut got = [0i64; crate::L1];
                        v3_l1_dots_small(u, t, half, qa, &w1, &mut got);
                        assert_eq!(got, want, "{label} half={half} qa={qa}");
                        let mut got_packed = [0i64; crate::L1];
                        v3_l1_dots_small_packed(
                            u,
                            t,
                            half,
                            qa,
                            &w1_fast,
                            &w1,
                            &w1_corr,
                            &mut got_packed,
                        );
                        assert_eq!(got_packed, want, "packed {label} half={half} qa={qa}");
                        #[cfg(target_arch = "x86_64")]
                        if std::is_x86_feature_detected!("avx2") {
                            let mut direct = [0i64; crate::L1];
                            // SAFETY: AVX2 sprawdzone powyżej; długości i wagi jak w teście.
                            unsafe {
                                avx2::v3_l1_dots_small(u, t, half, qa, &w1, &mut direct);
                            }
                            assert_eq!(direct, want, "avx2 {label} half={half} qa={qa}");
                            let mut direct_packed = [0i64; crate::L1];
                            // SAFETY: AVX2 sprawdzone; kompletny układ spakowany.
                            unsafe {
                                avx2::v3_l1_dots_small_packed(
                                    u,
                                    t,
                                    half,
                                    qa,
                                    &w1_fast,
                                    &w1,
                                    &w1_corr,
                                    &mut direct_packed,
                                );
                            }
                            assert_eq!(
                                direct_packed, want,
                                "avx2 packed {label} half={half} qa={qa}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn v3_l1_dots_small_packed_falls_back_to_rows_without_complete_packed_buffer() {
            // Pusty `w1_packed` i wyzerowana `w1_corr`: ścieżka AVX2 z offsetem dałaby
            // błędny wynik, więc test wymusza fallback na `w1_rows` (także dla half < 16).
            let zero_corr = [0i64; crate::L1];
            for (half, packed_len) in [(1usize, 0usize), (4, 0), (8, 0), (16, 0), (32, 511)] {
                let h = 2 * half;
                let us = data(h, 401 + half as u64);
                let them = data(h, 503 + half as u64 * 5);
                let w1 = small_w(crate::L1 * h, 601 + half as u64 * 11);
                let w1_packed = vec![0i8; packed_len];
                for qa in [0i32, 181, 255] {
                    let mut want = [0i64; crate::L1];
                    v3_l1_dots_small_impl(&us, &them, half, qa, &w1, &mut want);
                    let mut got = [0i64; crate::L1];
                    v3_l1_dots_small_packed(
                        &us, &them, half, qa, &w1_packed, &w1, &zero_corr, &mut got,
                    );
                    assert_eq!(
                        got, want,
                        "fallback half={half} packed_len={packed_len} qa={qa}"
                    );
                }
            }
        }

        #[test]
        fn v3_l1_dots_small_packed_asm_matches_scalar_and_intrinsics() {
            for half in [1usize, 7, 15, 16, 17, 31, 32, 64, 128, 512] {
                let h = 2 * half;
                let us = data(h, 101 + half as u64);
                let them = data(h, 211 + half as u64 * 3);
                let w1 = small_w(crate::L1 * h, 307 + half as u64 * 7);
                let w1_fast = crate::pack_v3_w1(&w1, h);
                let w1_corr = crate::v3_w1_corr(&w1, h);
                for qa in [0i32, 1, 181, 255] {
                    let mut want = [0i64; crate::L1];
                    v3_l1_dots_small_impl(&us, &them, half, qa, &w1, &mut want);
                    let mut got_intr = [0i64; crate::L1];
                    v3_l1_dots_small_packed(
                        &us,
                        &them,
                        half,
                        qa,
                        &w1_fast,
                        &w1,
                        &w1_corr,
                        &mut got_intr,
                    );
                    assert_eq!(got_intr, want, "intrinsics half={half} qa={qa}");
                    let mut got_asm = [0i64; crate::L1];
                    v3_l1_dots_small_packed_asm(
                        &us,
                        &them,
                        half,
                        qa,
                        &w1_fast,
                        &w1,
                        &w1_corr,
                        &mut got_asm,
                    );
                    assert_eq!(got_asm, want, "asm dispatcher half={half} qa={qa}");
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") && half >= 16 {
                        let mut direct = [0i64; crate::L1];
                        // SAFETY: AVX2 sprawdzone; kompletny układ spakowany.
                        unsafe {
                            avx2::v3_l1_dots_small_packed_asm(
                                &us,
                                &them,
                                half,
                                qa,
                                &w1_fast,
                                &w1,
                                &w1_corr,
                                &mut direct,
                            );
                        }
                        assert_eq!(direct, want, "asm direct half={half} qa={qa}");
                    }
                }
            }
            // Granice i32 dla połączonych perspektyw przy H=4096 (half=2048).
            let half = 2048usize;
            let h = 2 * half;
            let zeros = vec![0i16; h];
            let maxs = vec![i16::MAX; h];
            for (label, us, them) in [("zero", &zeros, &zeros), ("max", &maxs, &maxs)] {
                for w in [127i16, -127] {
                    let w1 = vec![w; crate::L1 * h];
                    let w1_fast = crate::pack_v3_w1(&w1, h);
                    let w1_corr = crate::v3_w1_corr(&w1, h);
                    let mut want = [0i64; crate::L1];
                    v3_l1_dots_small_impl(us, them, half, 255, &w1, &mut want);
                    let mut got = [0i64; crate::L1];
                    v3_l1_dots_small_packed_asm(
                        us, them, half, 255, &w1_fast, &w1, &w1_corr, &mut got,
                    );
                    assert_eq!(got, want, "asm max {label} w={w}");
                }
            }
        }

        #[test]
        fn v3_l1_dots_small_max_values_do_not_overflow_i32_lanes() {
            let half = 2048usize;
            let h = 2 * half;
            let us = vec![i16::MAX; h];
            let them = vec![i16::MAX; h];
            for w in [127i16, -127] {
                let w1 = vec![w; crate::L1 * h];
                let w1_fast = crate::pack_v3_w1(&w1, h);
                let w1_corr = crate::v3_w1_corr(&w1, h);
                let expected = 2 * (half as i64) * 255 * 255 * i64::from(w);
                let mut want = [0i64; crate::L1];
                v3_l1_dots_small_impl(&us, &them, half, 255, &w1, &mut want);
                assert!(
                    want.iter().all(|&x| x == expected),
                    "scalar w={w}: {:?} != {expected}",
                    want[0]
                );
                let mut got = [0i64; crate::L1];
                v3_l1_dots_small(&us, &them, half, 255, &w1, &mut got);
                assert_eq!(got, want, "dispatcher w={w}");
                let mut got_packed = [0i64; crate::L1];
                v3_l1_dots_small_packed(
                    &us,
                    &them,
                    half,
                    255,
                    &w1_fast,
                    &w1,
                    &w1_corr,
                    &mut got_packed,
                );
                assert_eq!(got_packed, want, "packed dispatcher w={w}");
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    let mut direct = [0i64; crate::L1];
                    // SAFETY: AVX2 sprawdzone powyżej; długości i wagi jak w teście.
                    unsafe {
                        avx2::v3_l1_dots_small(&us, &them, half, 255, &w1, &mut direct);
                    }
                    assert_eq!(direct, want, "avx2 w={w}");
                    let mut direct_packed = [0i64; crate::L1];
                    // SAFETY: AVX2 sprawdzone; kompletny układ spakowany.
                    unsafe {
                        avx2::v3_l1_dots_small_packed(
                            &us,
                            &them,
                            half,
                            255,
                            &w1_fast,
                            &w1,
                            &w1_corr,
                            &mut direct_packed,
                        );
                    }
                    assert_eq!(direct_packed, want, "avx2 packed w={w}");
                }
            }
            // Najgorszy dodatni tor i32: p' = -32768 (p = 0) * w = -127; korekta
            // `w1_corr` musi dokładnie skasować wynik do 0.
            let zeros = vec![0i16; h];
            for w in [127i16, -127] {
                let w1 = vec![w; crate::L1 * h];
                let w1_fast = crate::pack_v3_w1(&w1, h);
                let w1_corr = crate::v3_w1_corr(&w1, h);
                let mut want = [0i64; crate::L1];
                v3_l1_dots_small_impl(&zeros, &zeros, half, 255, &w1, &mut want);
                assert!(want.iter().all(|&x| x == 0), "zero scalar w={w}");
                let mut got = [0i64; crate::L1];
                v3_l1_dots_small_packed(
                    &zeros, &zeros, half, 255, &w1_fast, &w1, &w1_corr, &mut got,
                );
                assert_eq!(got, want, "zero packed w={w}");
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    let mut direct = [0i64; crate::L1];
                    // SAFETY: AVX2 sprawdzone; kompletny układ spakowany.
                    unsafe {
                        avx2::v3_l1_dots_small_packed(
                            &zeros,
                            &zeros,
                            half,
                            255,
                            &w1_fast,
                            &w1,
                            &w1_corr,
                            &mut direct,
                        );
                    }
                    assert_eq!(direct, want, "zero avx2 packed w={w}");
                }
            }
        }

        #[test]
        fn dot_i16_i16_matches_scalar_for_extreme_values() {
            for n in 1..=33usize {
                let a: Vec<i16> = data(n, 17 + n as u64)
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| match i % 5 {
                        0 => i16::MIN,
                        1 => i16::MAX,
                        _ => x,
                    })
                    .collect();
                let w: Vec<i16> = data(n, 53 + n as u64 * 3)
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| match i % 4 {
                        0 => i16::MAX,
                        1 => i16::MIN,
                        2 => -1,
                        _ => x,
                    })
                    .collect();
                let want: i64 = a
                    .iter()
                    .zip(&w)
                    .map(|(&x, &y)| i64::from(x) * i64::from(y))
                    .sum();
                assert_eq!(dot_i16_i16(&a, &w), want, "n={n}");
                assert_eq!(dot_i16_i16_impl(&a, &w), want, "scalar n={n}");
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 sprawdzone powyżej.
                    let direct = unsafe { avx2::dot_i16_i16(&a, &w) };
                    assert_eq!(direct, want, "avx2 n={n}");
                }
                if n >= 2 {
                    let lo = vec![i16::MIN; n];
                    let hi = vec![i16::MAX; n];
                    assert_eq!(
                        dot_i16_i16(&lo, &lo),
                        (n as i64) * 32768 * 32768,
                        "min*min n={n}"
                    );
                    assert_eq!(
                        dot_i16_i16(&lo, &hi),
                        -(n as i64) * 32768 * 32767,
                        "min*max n={n}"
                    );
                }
            }
        }

        #[test]
        fn v3_screlu_s16320_matches_scalar_and_avx2() {
            // Wszystkie y 0..=16320 plus wartości skrajne/ujemne; ogon niepodzielny przez 16.
            let mut inputs: Vec<i32> = (0..=16320).collect();
            inputs.extend_from_slice(&[i32::MIN, -1, 16321, i32::MAX, 0, 16320, -16320]);
            let mut want = vec![0i16; inputs.len()];
            v3_screlu_s16320_impl(&inputs, &mut want);
            for (i, &z) in inputs.iter().enumerate() {
                let y = z.clamp(0, 16320) as u32;
                assert_eq!(want[i], ((y * y) / 16320) as i16, "scalar i={i} z={z}");
            }
            let mut got = vec![0i16; inputs.len()];
            v3_screlu_s16320(&inputs, &mut got);
            assert_eq!(got, want, "dispatcher");
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let mut direct = vec![0i16; inputs.len()];
                // SAFETY: AVX2 sprawdzone; długości przycinane w funkcji.
                unsafe { avx2::v3_screlu_s16320(&inputs, &mut direct) };
                assert_eq!(direct, want, "avx2");
            }
            for n in [0usize, 1, 7, 15, 16, 17, 31, 32, 33] {
                let inp: Vec<i32> = (0..n).map(|i| i as i32 * 997 - 1000).collect();
                let mut w = vec![0i16; n];
                v3_screlu_s16320_impl(&inp, &mut w);
                let mut g = vec![0i16; n];
                v3_screlu_s16320(&inp, &mut g);
                assert_eq!(g, w, "n={n}");
            }
        }

        #[test]
        fn v3_l2_screlu_qa255_qb64_matches_scalar_and_avx2() {
            let a1: [i16; crate::L1] = std::array::from_fn(|i| match i % 5 {
                0 => 0,
                1 => 16320,
                2 => 32385,
                3 => 1,
                _ => (i as i16 * 1231) % 32386,
            });
            let w2: Vec<i16> = (0..crate::L1 * crate::L2)
                .map(|i| match i % 5 {
                    0 => 127,
                    1 => -127,
                    _ => ((i * 53) % 255) as i16 - 127,
                })
                .collect();
            let bases: [[i32; crate::L2]; 3] = [
                std::array::from_fn(|o| match o % 4 {
                    0 => -1_000_000_000,
                    1 => 1_000_000_000,
                    2 => 0,
                    _ => (o as i32 * 47_711) % 200_001 - 100_000,
                }),
                std::array::from_fn(|o| (o as i32 * 131_071) % 400_001 - 200_000),
                std::array::from_fn(|o| match o % 3 {
                    0 => -1_000_000_000,
                    1 => 1_000_000_000,
                    _ => (o as i32 * 19_999) % 40_001 - 20_000,
                }),
            ];
            for (idx, b2) in bases.iter().enumerate() {
                let mut want = [0i16; crate::L2];
                v3_l2_screlu_qa255_qb64_impl(&a1, &w2, b2, &mut want);
                let mut got = [0i16; crate::L2];
                v3_l2_screlu_qa255_qb64(&a1, &w2, b2, &mut got);
                assert_eq!(got, want, "dispatcher case={idx}");
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    let mut direct = [0i16; crate::L2];
                    // SAFETY: AVX2 sprawdzone; wartości w zakresach kontraktu.
                    unsafe {
                        avx2::v3_l2_screlu_qa255_qb64(&a1, &w2, b2, &mut direct);
                    }
                    assert_eq!(direct, want, "avx2 case={idx}");
                }
            }
        }

        #[test]
        fn v3_l2_and_l3_dot_small_match_scalar() {
            let s_max = 32385i16;
            let vals: Vec<i16> = (0..128)
                .map(|i| match i % 6 {
                    0 => 0,
                    1 => s_max,
                    2 => 1,
                    3 => s_max - 1,
                    4 => 181,
                    _ => (i as i16 * 257) % (s_max + 1),
                })
                .collect();
            let weights: Vec<i16> = (0..crate::L1 * crate::L2)
                .map(|i| match i % 5 {
                    0 => 127,
                    1 => -127,
                    _ => ((i * 37) % 255) as i16 - 127,
                })
                .collect();
            // L2: 32 wiersze po 16.
            let a1: [i16; crate::L1] = std::array::from_fn(|i| vals[i]);
            let mut want_l2 = [0i64; crate::L2];
            v3_l2_dots_small_impl(&a1, &weights, &mut want_l2);
            for o in 0..crate::L2 {
                let row = &weights[o * crate::L1..(o + 1) * crate::L1];
                let naive: i64 = a1
                    .iter()
                    .zip(row)
                    .map(|(&x, &y)| i64::from(x) * i64::from(y))
                    .sum();
                assert_eq!(want_l2[o], naive, "scalar l2 o={o}");
            }
            let mut got_l2 = [0i64; crate::L2];
            v3_l2_dots_small(&a1, &weights, &mut got_l2);
            assert_eq!(got_l2, want_l2, "dispatcher l2");
            let mut got_l2_32 = [0i32; crate::L2];
            v3_l2_dots_small_i32(&a1, &weights, &mut got_l2_32);
            for o in 0..crate::L2 {
                assert_eq!(i64::from(got_l2_32[o]), want_l2[o], "i32 l2 o={o}");
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let mut direct = [0i64; crate::L2];
                // SAFETY: AVX2 sprawdzone; wartości w zakresach kontraktu.
                unsafe { avx2::v3_l2_dots_small(&a1, &weights, &mut direct) };
                assert_eq!(direct, want_l2, "avx2 l2");
                let mut direct32 = [0i32; crate::L2];
                // SAFETY: AVX2 sprawdzone; wartości w zakresach kontraktu.
                unsafe { avx2::v3_l2_dots_small_i32(&a1, &weights, &mut direct32) };
                for o in 0..crate::L2 {
                    assert_eq!(i64::from(direct32[o]), want_l2[o], "avx2 i32 l2 o={o}");
                }
            }
            // Maksymalne wartości L2 i L3 (granica braku przepełnienia redukcji i32).
            let a1_max = [s_max; crate::L1];
            let w_max = vec![127i16; crate::L1 * crate::L2];
            let mut out_max = [0i64; crate::L2];
            v3_l2_dots_small(&a1_max, &w_max, &mut out_max);
            let want_max = i64::from(s_max) * 127 * crate::L1 as i64;
            assert!(out_max.iter().all(|&x| x == want_max), "l2 max");

            // L3 / ogólne małe doty: długości 1..=33 i większe.
            for n in [1usize, 7, 15, 16, 17, 31, 32, 33, 48, 64] {
                let a: Vec<i16> = (0..n).map(|i| vals[i % vals.len()]).collect();
                let w: Vec<i16> = (0..n)
                    .map(|i| match i % 5 {
                        0 => 127,
                        1 => -127,
                        _ => ((i * 53) % 255) as i16 - 127,
                    })
                    .collect();
                let want: i64 = a
                    .iter()
                    .zip(&w)
                    .map(|(&x, &y)| i64::from(x) * i64::from(y))
                    .sum();
                assert_eq!(dot_i16_i16_impl(&a, &w), want, "scalar small n={n}");
                assert_eq!(v3_dot_i16_small(&a, &w), want, "dispatcher small n={n}");
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 sprawdzone; wartości w zakresach kontraktu.
                    let direct = unsafe { avx2::v3_dot_i16_small(&a, &w) };
                    assert_eq!(direct, want, "avx2 small n={n}");
                }
            }
            let a_max = vec![s_max; 32];
            let w_max = vec![127i16; 32];
            assert_eq!(
                v3_dot_i16_small(&a_max, &w_max),
                i64::from(s_max) * 127 * 32,
                "l3 max"
            );
        }

        #[test]
        fn sum_rows_matches_scalar_with_wrapping() {
            for n in [
                0usize, 1, 7, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 1024,
            ] {
                let base = data(n, 3 + n as u64);
                let row_data: Vec<Vec<i16>> = (0..5)
                    .map(|k| data(n, 31 + k as u64 * 17 + n as u64))
                    .collect();
                let all_rows: Vec<&[i16]> = row_data.iter().map(|r| r.as_slice()).collect();
                for take in [0usize, 1, 2, 5] {
                    let rows = &all_rows[..take];
                    let mut want = vec![0i16; n];
                    sum_rows_impl(&mut want, &base, rows);
                    let mut got = vec![0i16; n];
                    sum_rows(&mut got, &base, rows);
                    assert_eq!(got, want, "n={n} rows={take}");
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut direct = vec![0i16; n];
                        // SAFETY: AVX2 sprawdzone powyżej.
                        unsafe { avx2::sum_rows(&mut direct, &base, rows) };
                        assert_eq!(direct, want, "avx2 n={n} rows={take}");
                    }
                }
                if n > 0 {
                    let base_max = vec![i16::MAX; n];
                    let row_min = vec![i16::MIN; n];
                    let row_neg = vec![-1i16; n];
                    let mut got = vec![0i16; n];
                    sum_rows(&mut got, &base_max, &[&row_min, &row_neg]);
                    assert!(got.iter().all(|&x| x == -2), "wrapping n={n}");
                }
            }
        }

        /// NEON wprost (z pominięciem `neon()`) kontra ścieżka skalarna, bit w bit.
        #[cfg(target_arch = "aarch64")]
        mod neon_vs_scalar {
            use super::super::*;
            use super::{data, small_w};

            const NS: [usize; 21] = [
                0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 256, 512, 520, 1024, 2048,
                2056,
            ];

            #[test]
            fn neon_div_s16320_is_exact() {
                let z: Vec<i32> = (-100..=16500).chain([i32::MIN, i32::MAX, -1, 0]).collect();
                let mut want = vec![0i16; z.len()];
                v3_screlu_s16320_impl(&z, &mut want);
                let mut got = vec![0i16; z.len()];
                // SAFETY: NEON jest obowiązkowy na aarch64.
                unsafe { neon::v3_screlu_s16320(&z, &mut got) };
                assert_eq!(got, want);
            }

            #[test]
            fn neon_v2_dots_and_accumulator_match_scalar() {
                for n in NS {
                    let v: Vec<Vec<i16>> = (0..6)
                        .map(|k| data(n, 5 + k as u64 * 13 + n as u64))
                        .collect();
                    let w = small_w(n, 99 + n as u64);
                    for qa in [0, 1, 181, 255] {
                        // SAFETY: NEON jest obowiązkowy na aarch64.
                        let (a, b) = unsafe {
                            (
                                neon::screlu_dot_small(&v[0], &w, qa),
                                neon::pairwise_dot_small(&v[0], &v[1], &w, qa),
                            )
                        };
                        assert_eq!(a, screlu_dot_small_impl(&v[0], &w, qa), "screlu n={n}");
                        assert_eq!(b, pairwise_dot_small_impl(&v[0], &v[1], &w, qa), "pw n={n}");
                        let w2 = small_w(n, 177 + n as u64);
                        // SAFETY: NEON jest obowiązkowy na aarch64.
                        let p = unsafe {
                            neon::pairwise_dot_small_pair(&v[0], &v[1], &w, &v[2], &v[3], &w2, qa)
                        };
                        let want_p = pairwise_dot_small_impl(&v[0], &v[1], &w, qa)
                            + pairwise_dot_small_impl(&v[2], &v[3], &w2, qa);
                        assert_eq!(p, want_p, "pw_pair n={n} qa={qa}");
                    }
                    let (mut x, mut y) = (vec![0; n], vec![0; n]);
                    // SAFETY: NEON jest obowiązkowy na aarch64.
                    unsafe { neon::add1_sub1(&mut x, &v[0], &v[1], &v[2]) };
                    add1_sub1_impl(&mut y, &v[0], &v[1], &v[2]);
                    assert_eq!(x, y, "add1_sub1 n={n}");
                    unsafe { neon::add1_sub2(&mut x, &v[0], &v[1], &v[2], &v[3]) };
                    add1_sub2_impl(&mut y, &v[0], &v[1], &v[2], &v[3]);
                    assert_eq!(x, y, "add1_sub2 n={n}");
                    unsafe { neon::add2_sub2(&mut x, &v[0], &v[1], &v[2], &v[3], &v[4]) };
                    add2_sub2_impl(&mut y, &v[0], &v[1], &v[2], &v[3], &v[4]);
                    assert_eq!(x, y, "add2_sub2 n={n}");
                    let rows_data: Vec<Vec<i16>> = (0..33)
                        .map(|k| data(n, 700 + k as u64 * 7 + n as u64))
                        .collect();
                    let rows: Vec<&[i16]> = rows_data.iter().map(|r| r.as_slice()).collect();
                    for take in [0usize, 1, 2, 3, 16, 32, 33] {
                        let (mut x, mut y) = (vec![0; n], vec![0; n]);
                        unsafe { neon::sum_rows(&mut x, &v[5], &rows[..take]) };
                        sum_rows_impl(&mut y, &v[5], &rows[..take]);
                        assert_eq!(x, y, "sum_rows n={n} rows={take}");
                    }
                }
                // Skrajne wartości dla ścieżki fuzji (wektory = 64 i 256: brak przepełnienia i32).
                for n in [512usize, 2048] {
                    let a_hi = vec![255i16; n];
                    let b_hi = vec![255i16; n];
                    let w_pos = vec![127i16; n];
                    let w_neg = vec![-127i16; n];
                    let a_ext: Vec<i16> = (0..n)
                        .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
                        .collect();
                    for (ua, ub, wu, ta, tb, wt) in [
                        (&a_hi, &b_hi, &w_pos, &a_hi, &b_hi, &w_pos),
                        (&a_hi, &b_hi, &w_neg, &a_hi, &b_hi, &w_neg),
                        (&a_ext, &a_ext, &w_pos, &a_ext, &a_hi, &w_neg),
                    ] {
                        // SAFETY: NEON jest obowiązkowy na aarch64.
                        let got =
                            unsafe { neon::pairwise_dot_small_pair(ua, ub, wu, ta, tb, wt, 255) };
                        let want = pairwise_dot_small_impl(ua, ub, wu, 255)
                            + pairwise_dot_small_impl(ta, tb, wt, 255);
                        assert_eq!(got, want, "pw_pair extreme n={n}");
                    }
                }
                // Bezpośrednie testy inline ASM fuzji add/sub + pairwise_dot na aarch64.
                for h in [64usize, 256, 1024, 2048, 4096] {
                    let half = h / 2;
                    let from = data(h, 11 + h as u64);
                    let a = data(h, 23 + h as u64);
                    let s1 = data(h, 37 + h as u64);
                    let s2 = data(h, 53 + h as u64);
                    let w = small_w(half, 71 + h as u64);
                    for qa in [0, 1, 181, 255] {
                        let mut want_buf = vec![0i16; h];
                        add1_sub1_impl(&mut want_buf, &from, &a, &s1);
                        let want =
                            pairwise_dot_small_impl(&want_buf[..half], &want_buf[half..], &w, qa);
                        let mut got_buf = vec![0i16; h];
                        // SAFETY: NEON jest obowiązkowy na aarch64.
                        let got = unsafe {
                            neon::add1_sub1_and_pairwise_dot_one(
                                &mut got_buf,
                                &from,
                                &a,
                                &s1,
                                &w,
                                qa,
                            )
                        };
                        assert_eq!(got_buf, want_buf, "neon fused1 buf H={h}");
                        assert_eq!(got, want, "neon fused1 dot H={h} qa={qa}");

                        add1_sub2_impl(&mut want_buf, &from, &a, &s1, &s2);
                        let want2 =
                            pairwise_dot_small_impl(&want_buf[..half], &want_buf[half..], &w, qa);
                        // SAFETY: NEON jest obowiązkowy na aarch64.
                        let got2 = unsafe {
                            neon::add1_sub2_and_pairwise_dot_one(
                                &mut got_buf,
                                &from,
                                &a,
                                &s1,
                                &s2,
                                &w,
                                qa,
                            )
                        };
                        assert_eq!(got_buf, want_buf, "neon fused2 buf H={h}");
                        assert_eq!(got2, want2, "neon fused2 dot H={h} qa={qa}");
                    }
                }
                for h in [1024usize, 4096] {
                    let half = h / 2;
                    let from = vec![255i16; h];
                    let zero = vec![0i16; h];
                    for wval in [127i16, -127] {
                        let w = vec![wval; half];
                        let want = pairwise_dot_small_impl(&from[..half], &from[half..], &w, 255);
                        let mut got_buf = vec![0i16; h];
                        // SAFETY: NEON jest obowiązkowy na aarch64.
                        let got = unsafe {
                            neon::add1_sub1_and_pairwise_dot_one(
                                &mut got_buf,
                                &from,
                                &zero,
                                &zero,
                                &w,
                                255,
                            )
                        };
                        assert_eq!(got, want, "neon fused1 extreme H={h} w={wval}");
                    }
                }
            }

            #[test]
            fn neon_v3_l1_matches_scalar() {
                for half in [8usize, 16, 24, 32, 40, 64, 128, 256, 512, 2048] {
                    let h = 2 * half;
                    let w1 = small_w(crate::L1 * h, 31 + half as u64);
                    let w1_corr = crate::v3_w1_corr(&w1, h);
                    let ext = |s: usize| -> Vec<i16> {
                        (0..h)
                            .map(|i| match (i + s) % 5 {
                                0 => i16::MAX,
                                1 => i16::MIN,
                                2 => 255,
                                3 => 254,
                                _ => 0,
                            })
                            .collect()
                    };
                    let cases = [
                        (data(h, 1 + half as u64), data(h, 2 + half as u64)),
                        (ext(0), ext(2)),
                        (vec![255; h], vec![255; h]),
                    ];
                    for (u, t) in &cases {
                        for qa in [0i32, 1, 181, 255] {
                            let mut want = [0i64; crate::L1];
                            v3_l1_dots_small_impl(u, t, half, qa, &w1, &mut want);
                            let mut got = [0i64; crate::L1];
                            // SAFETY: NEON jest obowiązkowy na aarch64; długości jak wyżej.
                            unsafe {
                                neon::v3_l1_dots_small_packed(
                                    u, t, half, qa, &w1, &w1_corr, &mut got,
                                )
                            };
                            assert_eq!(got, want, "half={half} qa={qa}");
                        }
                    }
                }
                // Skrajne wagi ±127 przy p = 255² na wszystkich wejściach (H = 4096).
                let half = crate::MAX_HIDDEN / 2;
                let h = 2 * half;
                for wv in [127i16, -127] {
                    let w1 = vec![wv; crate::L1 * h];
                    let w1_corr = crate::v3_w1_corr(&w1, h);
                    let acc = vec![255i16; h];
                    let mut want = [0i64; crate::L1];
                    v3_l1_dots_small_impl(&acc, &acc, half, 255, &w1, &mut want);
                    let mut got = [0i64; crate::L1];
                    unsafe {
                        neon::v3_l1_dots_small_packed(
                            &acc, &acc, half, 255, &w1, &w1_corr, &mut got,
                        )
                    };
                    assert_eq!(got, want, "max w={wv}");
                }
            }

            #[test]
            fn neon_v3_l2_l3_match_scalar() {
                for seed in 0..20u64 {
                    let a1: [i16; crate::L1] =
                        std::array::from_fn(|i| match (i as u64 + seed) % 4 {
                            0 => 32385,
                            1 => 0,
                            _ => (data(1, seed * 31 + i as u64)[0] as u16 % 32386) as i16,
                        });
                    let w2: Vec<i16> = (0..crate::L1 * crate::L2)
                        .map(|i| match (i as u64 + seed) % 5 {
                            0 => 1024,
                            1 => -1024,
                            _ => data(1, seed * 977 + i as u64)[0] % 1025,
                        })
                        .collect();
                    let b2: [i32; crate::L2] =
                        std::array::from_fn(|i| (i as i32 - 16) * 1000 * (seed as i32 - 10));
                    let mut want = [0i64; crate::L2];
                    v3_l2_dots_small_impl(&a1, &w2, &mut want);
                    let mut got = [0i64; crate::L2];
                    unsafe { neon::v3_l2_dots_small(&a1, &w2, &mut got) };
                    assert_eq!(got, want, "l2 seed={seed}");
                    let mut want32 = [0i32; crate::L2];
                    v3_l2_dots_small_i32_impl(&a1, &w2, &mut want32);
                    let mut got32 = [0i32; crate::L2];
                    unsafe { neon::v3_l2_dots_small_i32(&a1, &w2, &mut got32) };
                    assert_eq!(got32, want32, "l2 i32 seed={seed}");
                    let mut wa = [0i16; crate::L2];
                    v3_l2_screlu_qa255_qb64_impl(&a1, &w2, &b2, &mut wa);
                    let mut ga = [0i16; crate::L2];
                    unsafe { neon::v3_l2_screlu_qa255_qb64(&a1, &w2, &b2, &mut ga) };
                    assert_eq!(ga, wa, "l2 screlu seed={seed}");
                }
                for n in NS {
                    let a: Vec<i16> = (0..n)
                        .map(|i| {
                            if i % 3 == 0 {
                                32385
                            } else {
                                (i * 97 % 32386) as i16
                            }
                        })
                        .collect();
                    let w: Vec<i16> = (0..n)
                        .map(|i| match i % 4 {
                            0 => 1024,
                            1 => -1024,
                            _ => (i as i16).wrapping_mul(37) % 1025,
                        })
                        .collect();
                    let got = unsafe { neon::v3_dot_i16_small(&a, &w) };
                    assert_eq!(got, dot_i16_i16_impl(&a, &w), "l3 n={n}");
                }
            }

            #[test]
            fn neon_fast_output_matches_exact_for_h256() {
                for seed in 0..4u64 {
                    let net = crate::random_network_v3(256, 0xABCD ^ seed);
                    let v = net.v3.as_ref().unwrap();
                    for k in 0..8u64 {
                        let us = data(256, seed * 100 + k);
                        let them = data(256, seed * 100 + k + 50);
                        for bucket in 0..crate::OUTPUT_BUCKETS {
                            assert_eq!(
                                net.output_v3_small(&us, &them, bucket, v),
                                net.output_v3_exact(&us, &them, bucket, v),
                                "seed={seed} k={k} bucket={bucket}"
                            );
                        }
                    }
                }
            }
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
        w0: AlignedI16::from_slice(&(0..INPUTS * hidden).map(|_| next(60)).collect::<Vec<_>>()),
        b0: (0..hidden).map(|_| next(60)).collect(),
        w1: (0..2 * hidden).map(|_| next(100)).collect(),
        b1: i32::from(next(1000)),
        v3: None,
        v4: None,
    }
}

/// Deterministyczna sieć v4 (kubełki króla + pairwise + 8 kubełków wyjściowych) do testów.
pub fn random_network_v4(hidden: usize, seed: u64) -> Network {
    let hidden = hidden - (hidden & 1);
    assert!(hidden > 0 && hidden <= MAX_HIDDEN, "złe H dla v4");
    let mut s = seed | 1;
    let mut next = |range: i16| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % (2 * range as u64 + 1)) as i16 - range
    };
    Network {
        hidden,
        pairwise: true,
        scale: 400,
        qa: 255,
        qb: 64,
        w0: AlignedI16::from_slice(
            &(0..INPUT_BUCKETS * INPUTS * hidden)
                .map(|_| next(60))
                .collect::<Vec<_>>(),
        ),
        b0: (0..hidden).map(|_| next(60)).collect(),
        w1: Vec::new(),
        b1: 0,
        v3: None,
        v4: Some(Box::new(V4Weights {
            w1: (0..OUTPUT_BUCKETS * hidden).map(|_| next(100)).collect(),
            b1: std::array::from_fn(|_| i32::from(next(1000))),
        })),
    }
}

/// Deterministyczna sieć v3 (kubełki króla + pairwise + 16 → 32 → 8) do testów.
pub fn random_network_v3(hidden: usize, seed: u64) -> Network {
    let hidden = hidden - (hidden & 1);
    assert!(hidden > 0 && hidden <= MAX_HIDDEN, "złe H dla v3");
    let mut s = seed | 1;
    let mut next = |range: i16| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % (2 * range as u64 + 1)) as i16 - range
    };
    let w0: Vec<i16> = (0..INPUT_BUCKETS * INPUTS * hidden)
        .map(|_| next(60))
        .collect();
    let b0: Vec<i16> = (0..hidden).map(|_| next(60)).collect();
    let w1: Vec<i16> = (0..L1 * hidden).map(|_| next(100)).collect();
    let b1: [i32; L1] = std::array::from_fn(|_| i32::from(next(1000)));
    let w2: Vec<i16> = (0..L2 * L1).map(|_| next(100)).collect();
    let b2: [i32; L2] = std::array::from_fn(|_| i32::from(next(1000)));
    let w3: Vec<i16> = (0..OUTPUT_BUCKETS * L2).map(|_| next(100)).collect();
    let b3: [i32; OUTPUT_BUCKETS] = std::array::from_fn(|_| i32::from(next(1000)));
    let w1_fast = pack_v3_w1(&w1, hidden);
    let w1_corr = v3_w1_corr(&w1, hidden);
    Network {
        hidden,
        pairwise: true,
        scale: 400,
        qa: 255,
        qb: 64,
        w0: w0.into(),
        b0,
        w1: Vec::new(),
        b1: 0,
        v3: Some(Box::new(V3Weights {
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w1_fast,
            w1_corr,
            small_biases: true,
            small_weights: true,
        })),
        v4: None,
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
    fn aligned_i16_is_aligned_and_roundtrips() {
        let empty = AlignedI16::default();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!(empty.as_slice().is_empty());

        let src: Vec<i16> = (0..37).map(|i| (i * 13 - 200) as i16).collect();
        let a = AlignedI16::from_slice(&src);
        assert_eq!(a.len(), 37);
        assert!(!a.is_empty());
        assert_eq!(a.as_slice(), src.as_slice());
        assert_eq!(&*a, src.as_slice());
        assert_eq!(a.as_ptr() as usize % 64, 0);
        assert_eq!(a[5], src[5]);
        assert_eq!(&a[2..5], &src[2..5]);
        assert_eq!(&a[..4], &src[..4]);
        assert_eq!(&a[10..], &src[10..]);

        let b = a.clone();
        assert_eq!(a, b);
        assert_eq!(b.as_slice(), src.as_slice());
        assert_ne!(a.as_ptr(), b.as_ptr());
        drop(a);
        drop(b);

        let c: AlignedI16 = src.clone().into();
        assert_eq!(c.as_slice(), src.as_slice());
        assert_eq!(c.as_ptr() as usize % 64, 0);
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

    #[test]
    fn v3_file_round_trip_and_validation() {
        let net = random_network_v3(16, 7);
        assert!(net.to_bytes().len() > 28);
        let bytes = net.to_bytes();
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
        assert_eq!(
            28 + Network::v3_payload_len(16),
            bytes.len(),
            "nagłówek 28 B + payload"
        );
        assert_eq!(Network::from_bytes(&bytes).unwrap(), net);

        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(Network::from_bytes(&bad).unwrap_err().contains("suma"));
        assert!(Network::from_bytes(&bytes[..bytes.len() - 2]).is_err());
        assert!(Network::from_bytes(b"XXXX").is_err());
        let mut zla_wersja = bytes.clone();
        zla_wersja[4] = 9;
        assert!(
            Network::from_bytes(&zla_wersja)
                .unwrap_err()
                .contains("wersja")
        );

        // Złe H (nieparzyste / zero) i złe stałe kwantyzacji w konstruktorze.
        let h = 16;
        let w0 = vec![0i16; INPUT_BUCKETS * INPUTS * h];
        let b0 = vec![0i16; h];
        let w1 = vec![0i16; h * L1];
        let b1 = vec![0i32; L1];
        let w2 = vec![0i16; L1 * L2];
        let b2 = vec![0i32; L2];
        let w3 = vec![0i16; L2 * OUTPUT_BUCKETS];
        let b3 = vec![0i32; OUTPUT_BUCKETS];
        assert!(Network::v3(15, &w0, &b0, &w1, &b1, &w2, &b2, &w3, &b3).is_err());
        assert!(Network::v3(0, &w0, &b0, &w1, &b1, &w2, &b2, &w3, &b3).is_err());
        assert!(
            Network::from_v3_weights(16, 0, 255, 64, &w0, &b0, &w1, &b1, &w2, &b2, &w3, &b3)
                .is_err()
        );
        assert!(
            Network::from_v3_weights(16, 400, 0, 64, &w0, &b0, &w1, &b1, &w2, &b2, &w3, &b3)
                .is_err()
        );
        assert!(
            Network::from_v3_weights(16, 400, 255, -1, &w0, &b0, &w1, &b1, &w2, &b2, &w3, &b3)
                .is_err()
        );
        assert!(
            Network::from_v3_weights(
                16,
                400,
                MAX_Q_V3 + 1,
                64,
                &w0,
                &b0,
                &w1,
                &b1,
                &w2,
                &b2,
                &w3,
                &b3
            )
            .is_err()
        );
        assert!(Network::v3(16, &w0[..w0.len() - 1], &b0, &w1, &b1, &w2, &b2, &w3, &b3).is_err());
        // Dobra konstrukcja z plastrów i roundtrip bajtów.
        let good =
            Network::from_v3_weights(16, 400, 255, 64, &w0, &b0, &w1, &b1, &w2, &b2, &w3, &b3)
                .unwrap();
        assert!(good.v3.is_some());
        assert_eq!(Network::from_bytes(&good.to_bytes()).unwrap(), good);
        let header = good.to_bytes();
        let mut zle_stale = header.clone();
        zle_stale[16] = 0; // QA = 0
        let data = zle_stale[28..].to_vec();
        let crc = crc32(&data).to_le_bytes();
        zle_stale[24..28].copy_from_slice(&crc);
        assert!(Network::from_bytes(&zle_stale).is_err());
    }

    #[test]
    fn v3_features_and_buckets_match_bullet() {
        #[inline]
        fn rel_sq(persp: Color, sq: Square) -> usize {
            if persp == Color::White {
                sq.idx()
            } else {
                sq.idx() ^ 56
            }
        }
        // Dokładnie ChessBucketsMirrored::new(layout) z bulleta.
        let mut expanded = [0usize; 64];
        let mirror = [0usize, 1, 2, 3, 3, 2, 1, 0];
        for (idx, e) in expanded.iter_mut().enumerate() {
            *e = BUCKET_LAYOUT[(idx / 8) * 4 + mirror[idx % 8]];
        }
        assert_eq!(expanded.iter().copied().max(), Some(7));
        assert_eq!(expanded.iter().copied().min(), Some(0));
        for persp in Color::ALL {
            for color in Color::ALL {
                for kind in PieceType::ALL {
                    let p = Piece::new(color, kind);
                    for sqi in 0..64u8 {
                        let sq = Square(sqi);
                        for ksi in 0..64u8 {
                            let ksq = Square(ksi);
                            let rel = rel_sq(persp, sq);
                            let rel_k = rel_sq(persp, ksq);
                            let bucket = expanded[rel_k];
                            let flip = if rel_k % 8 > 3 { 7 } else { 0 };
                            let base =
                                (if p.color == persp { 0 } else { 384 }) + 64 * p.kind.idx() + rel;
                            let want = bucket * INPUTS + (base ^ flip);
                            assert_eq!(feature_v3(persp, p, sq, ksq), want);
                            assert_eq!(king_bucket(persp, ksq), bucket);
                        }
                    }
                }
            }
        }
        // MaterialCount::<8> w bullet: divisor = 32.div_ceil(8) = 4.
        let divisor = 32usize.div_ceil(OUTPUT_BUCKETS);
        for n in 2..=32usize {
            let want = ((n as u8 - 2) / divisor as u8) as usize;
            assert_eq!(output_bucket(n), want, "n={n}");
        }
        assert_eq!(output_bucket(0), 0);
        assert_eq!(output_bucket(1), 0);
    }

    #[test]
    fn v3_incremental_matches_refresh_in_random_games() {
        let net = random_network_v3(32, 23);
        let mut rng = 0x243F_6A88_85A3_08D3u64;
        let fens = [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ];
        let mut checked = 0;
        let mut zone_changes = 0;
        for fen in fens {
            for _ in 0..25 {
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
                    let old_zones = [
                        king_zone(Color::White, pos.king_sq(Color::White)),
                        king_zone(Color::Black, pos.king_sq(Color::Black)),
                    ];
                    acc.apply(ply, &d, &net);
                    assert_eq!(
                        acc.meta[ply + 1].computed,
                        [false, false],
                        "apply nie może liczyć akumulatora"
                    );
                    pos.do_move(m);
                    let new_zones = [
                        king_zone(Color::White, pos.king_sq(Color::White)),
                        king_zone(Color::Black, pos.king_sq(Color::Black)),
                    ];
                    if old_zones != new_zones {
                        zone_changes += 1;
                    }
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
        assert!(checked > 1_000, "za mało sprawdzonych ruchów: {checked}");
        assert!(
            zone_changes > 0,
            "brak zmian kubełka/lustra króla w testach"
        );
    }

    #[test]
    fn v3_stack_reuse_and_copy_up() {
        let net = random_network_v3(32, 5);
        let base_fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ];
        for fen in base_fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut acc = AccStack::new(net.hidden, 8);
            let mut fresh = AccStack::new(net.hidden, 1);
            acc.refresh(0, &pos, &net);
            let root_eval = acc.evaluate(0, pos.side_to_move(), &net);
            // Ruch zerowy: copy_up i ocena na ply 1.
            acc.copy_up(0);
            assert_eq!(acc.meta[1].computed, [false, false]);
            fresh.refresh(0, &pos, &net);
            assert_eq!(
                acc.evaluate(1, pos.side_to_move(), &net),
                fresh.evaluate(0, pos.side_to_move(), &net)
            );
            assert_eq!(acc.evaluate(0, pos.side_to_move(), &net), root_eval);

            // Ponowne użycie stosu na różnych liniach dwuplytowych.
            let moves = chess::generate_legal(&pos);
            for &m1 in moves.as_slice().iter().take(12) {
                let d1 = move_delta(&pos, m1);
                acc.apply(0, &d1, &net);
                pos.do_move(m1);
                let moves2 = chess::generate_legal(&pos);
                if moves2.is_empty() {
                    fresh.refresh(0, &pos, &net);
                    assert_eq!(
                        acc.evaluate(1, pos.side_to_move(), &net),
                        fresh.evaluate(0, pos.side_to_move(), &net)
                    );
                }
                for &m2 in moves2.as_slice().iter().take(4) {
                    let d2 = move_delta(&pos, m2);
                    acc.apply(1, &d2, &net);
                    let mut pos2 = pos.clone();
                    pos2.do_move(m2);
                    fresh.refresh(0, &pos2, &net);
                    assert_eq!(
                        acc.evaluate(2, pos2.side_to_move(), &net),
                        fresh.evaluate(0, pos2.side_to_move(), &net),
                        "{}",
                        pos2.to_fen()
                    );
                    for c in Color::ALL {
                        assert_eq!(acc.get(2, c), fresh.get(0, c));
                    }
                }
                pos.undo_move(m1);
            }
        }
    }

    #[test]
    fn v3_evaluation_is_colour_symmetric() {
        let net = random_network_v3(32, 3);
        for fen in [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
            "r4k2/8/8/8/8/8/8/4K2R w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let flipped = pos.flipped();
            let mut a = AccStack::new(net.hidden, 1);
            let mut b = AccStack::new(net.hidden, 1);
            a.refresh(0, &pos, &net);
            b.refresh(0, &flipped, &net);
            assert_eq!(
                a.evaluate(0, pos.side_to_move(), &net),
                b.evaluate(0, flipped.side_to_move(), &net),
                "{fen}"
            );
        }
    }

    #[test]
    fn v3_screlu_small_matches_exact_v3_screlu() {
        for s in [1i64, 2, 16320, 32385] {
            for z in [
                i64::MIN,
                -32768,
                -2,
                -1,
                0,
                1,
                s - 1,
                s,
                s + 1,
                32767,
                i64::MAX,
            ] {
                assert_eq!(
                    i64::from(v3_clamp_units(z, s)),
                    z.clamp(0, s),
                    "clamp s={s} z={z}"
                );
            }
        }
        for s in 1..=i32::from(i16::MAX) {
            let inv = 1.0 / f64::from(s);
            let ys = [
                0,
                1,
                s / 2,
                s - 1,
                s,
                ((u64::from(s as u32) * 7) % (u64::from(s as u32) + 1)) as i32,
            ];
            for y in ys {
                for z in [
                    i64::from(y) - 1,
                    i64::from(y),
                    i64::from(y) + 1,
                    i64::MIN,
                    i64::MAX,
                ] {
                    assert_eq!(
                        v3_screlu_small(z, s, inv),
                        v3_screlu(z, i64::from(s)),
                        "s={s} z={z}"
                    );
                }
            }
        }
        for s in [1i32, 3, 64, 255, 16320, 32385] {
            let inv = 1.0 / f64::from(s);
            for y in 0..=s {
                assert_eq!(
                    v3_screlu_small(i64::from(y), s, inv),
                    (y * y) / s,
                    "exhaustive s={s} y={y}"
                );
            }
        }
    }

    /// Niezależny, skalarny wzorzec v3 w i64 (do porównań z `output_v3`).
    fn v3_reference_i64(net: &Network, us: &[i16], them: &[i16], bucket: usize) -> i32 {
        let v = net.v3.as_ref().expect("sieć v3");
        let h = net.hidden;
        let half = h / 2;
        let qa = i64::from(net.qa);
        let qb = i64::from(net.qb);
        let s = qa * qb;
        let clamp_qa = |x: i16| i64::from(x).clamp(0, qa);
        let mut p = vec![0i64; h];
        for j in 0..half {
            p[j] = clamp_qa(us[j]) * clamp_qa(us[j + half]);
            p[half + j] = clamp_qa(them[j]) * clamp_qa(them[j + half]);
        }
        let screlu = |z: i64| {
            let y = z.clamp(0, s);
            (y * y) / s
        };
        let mut a1 = [0i64; L1];
        for o in 0..L1 {
            let dot: i64 = (0..h).map(|i| p[i] * i64::from(v.w1[o * h + i])).sum();
            a1[o] = screlu(dot / qa + i64::from(v.b1[o]));
        }
        let mut a2 = [0i64; L2];
        for o in 0..L2 {
            let dot: i64 = (0..L1).map(|i| a1[i] * i64::from(v.w2[o * L1 + i])).sum();
            a2[o] = screlu(dot / qb + i64::from(v.b2[o]));
        }
        let k = bucket.min(OUTPUT_BUCKETS - 1);
        let dot: i64 = (0..L2).map(|i| a2[i] * i64::from(v.w3[k * L2 + i])).sum();
        let z = dot / qb + i64::from(v.b3[k]);
        let scaled =
            (i128::from(z) * i128::from(net.scale)) / (i128::from(net.qa) * i128::from(net.qb));
        scaled.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    }

    #[test]
    fn v3_fast_output_matches_fallback_and_reference() {
        let mut rng = 0x51ED_270B_27B0_9E37u64;
        for h in [2usize, 4, 16, 32, 128, 1024] {
            let net = random_network_v3(h, 0x9E37_79B9_7F4A_7C15 ^ h as u64);
            let v = net.v3.as_ref().unwrap();
            assert!(v.small_weights, "H={h}");
            assert!(net.small_output_weights(), "H={h}");
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (rng >> 33) as i16
            };
            let rand_us: Vec<i16> = (0..h).map(|_| next()).collect();
            let rand_them: Vec<i16> = (0..h).map(|_| next()).collect();
            let pattern = |start: usize, step: i16| -> Vec<i16> {
                (0..h)
                    .map(|i| match (i + start) % 6 {
                        0 => i16::MIN,
                        1 => i16::MAX,
                        2 => 0,
                        3 => 255,
                        4 => 300,
                        _ => step,
                    })
                    .collect()
            };
            let cases = [
                ("rand", rand_us, rand_them),
                ("ext", pattern(0, -1), pattern(3, 127)),
                ("max", vec![i16::MAX; h], vec![i16::MAX; h]),
                ("min", vec![i16::MIN; h], vec![i16::MIN; h]),
            ];
            for (label, us, them) in &cases {
                for bucket in 0..OUTPUT_BUCKETS {
                    let want = v3_reference_i64(&net, us, them, bucket);
                    assert_eq!(
                        net.output_v3_exact(us, them, bucket, v),
                        want,
                        "fallback {label} H={h} bucket={bucket}"
                    );
                    assert_eq!(
                        net.output_with_bucket(us, them, bucket),
                        want,
                        "full {label} H={h} bucket={bucket}"
                    );
                    assert_eq!(
                        net.output_small_with_bucket(us, them, bucket),
                        want,
                        "small {label} H={h} bucket={bucket}"
                    );
                }
            }
        }
    }

    #[test]
    fn v3_non_small_weights_and_large_qa_match_reference() {
        let h = 16;
        let base = random_network_v3(h, 77);
        let bv = base.v3.as_ref().unwrap();
        let mut w1p = vec![0i16; h * L1];
        for i in 0..h {
            for o in 0..L1 {
                w1p[i * L1 + o] = bv.w1[o * h + i];
            }
        }
        let mut w2p = vec![0i16; L1 * L2];
        for i in 0..L1 {
            for o in 0..L2 {
                w2p[i * L2 + o] = bv.w2[o * L1 + i];
            }
        }
        let mut w3p = vec![0i16; L2 * OUTPUT_BUCKETS];
        for i in 0..L2 {
            for k in 0..OUTPUT_BUCKETS {
                w3p[i * OUTPUT_BUCKETS + k] = bv.w3[k * L2 + i];
            }
        }
        let us: Vec<i16> = (0..h).map(|i| ((i as i16 * 211) % 601) - 300).collect();
        let them: Vec<i16> = (0..h).map(|i| ((i as i16 * 173) % 601) - 300).collect();
        for (qa, large) in [(255i32, false), (255, true), (256, false), (256, true)] {
            let mut w1 = w1p.clone();
            if large {
                w1[0] = 200;
            }
            let net = Network::from_v3_weights(
                h, 400, qa, 64, &base.w0, &base.b0, &w1, &bv.b1, &w2p, &bv.b2, &w3p, &bv.b3,
            )
            .unwrap();
            let v = net.v3.as_ref().unwrap();
            assert_eq!(v.small_weights, !large, "qa={qa} large={large}");
            assert_eq!(
                net.small_output_weights(),
                qa <= 255 && !large,
                "qa={qa} large={large}"
            );
            for bucket in 0..OUTPUT_BUCKETS {
                let want = v3_reference_i64(&net, &us, &them, bucket);
                assert_eq!(
                    net.output_v3_exact(&us, &them, bucket, v),
                    want,
                    "exact qa={qa} large={large} bucket={bucket}"
                );
                assert_eq!(
                    net.output_with_bucket(&us, &them, bucket),
                    want,
                    "with qa={qa} large={large} bucket={bucket}"
                );
                assert_eq!(
                    net.output_small_with_bucket(&us, &them, bucket),
                    want,
                    "small qa={qa} large={large} bucket={bucket}"
                );
            }
        }
    }

    #[test]
    fn v3_fast_path_accepts_w23_up_to_limit_without_overflow() {
        let h = 32;
        let base = random_network_v3(h, 91);
        let us = vec![i16::MAX; h];
        let them = vec![i16::MAX; h];
        let w1 = vec![127i16; h * L1];
        for (qa, qb) in [(255i32, 64i32), (255, 127)] {
            let s = qa * qb;
            // Biasy na granicy S: aktywacje SCReLU nasycone, największe możliwe doty.
            let b1 = vec![s; L1];
            let b2 = vec![s; L2];
            let b3 = vec![s; OUTPUT_BUCKETS];
            for (label, w, small) in [
                ("max+", V3_MAX_W23, true),
                ("max-", -V3_MAX_W23, true),
                ("over", V3_MAX_W23 + 1, false),
            ] {
                let w2 = vec![w; L1 * L2];
                let w3: Vec<i16> = (0..L2 * OUTPUT_BUCKETS)
                    .map(|i| if i % 9 == 0 { -w } else { w })
                    .collect();
                let net = Network::from_v3_weights(
                    h, 400, qa, qb, &base.w0, &base.b0, &w1, &b1, &w2, &b2, &w3, &b3,
                )
                .unwrap();
                let v = net.v3.as_ref().unwrap();
                assert_eq!(v.small_weights, small, "{label} qb={qb}");
                for bucket in 0..OUTPUT_BUCKETS {
                    let want = v3_reference_i64(&net, &us, &them, bucket);
                    assert_eq!(
                        net.output_with_bucket(&us, &them, bucket),
                        want,
                        "with {label} qb={qb} bucket={bucket}"
                    );
                    assert_eq!(
                        net.output_small_with_bucket(&us, &them, bucket),
                        want,
                        "small {label} qb={qb} bucket={bucket}"
                    );
                }
            }
        }
    }

    #[test]
    fn v3_fast_path_with_large_biases_falls_back_and_matches_reference() {
        let h = 16;
        let base = random_network_v3(h, 77);
        let bv = base.v3.as_ref().unwrap();
        let mut w1p = vec![0i16; h * L1];
        for i in 0..h {
            for o in 0..L1 {
                w1p[i * L1 + o] = bv.w1[o * h + i];
            }
        }
        let mut w2p = vec![0i16; L1 * L2];
        for i in 0..L1 {
            for o in 0..L2 {
                w2p[i * L2 + o] = bv.w2[o * L1 + i];
            }
        }
        let mut w3p = vec![0i16; L2 * OUTPUT_BUCKETS];
        for i in 0..L2 {
            for k in 0..OUTPUT_BUCKETS {
                w3p[i * OUTPUT_BUCKETS + k] = bv.w3[k * L2 + i];
            }
        }
        let us: Vec<i16> = (0..h).map(|i| ((i as i16 * 211) % 601) - 300).collect();
        let them: Vec<i16> = (0..h).map(|i| ((i as i16 * 173) % 601) - 300).collect();
        for big in [i32::MAX, i32::MIN, 1_000_000_001, -1_000_000_001] {
            let mut b1 = bv.b1;
            let mut b2 = bv.b2;
            b1[0] = big;
            b2[1] = big;
            let net = Network::from_v3_weights(
                h, 400, 255, 64, &base.w0, &base.b0, &w1p, &b1, &w2p, &b2, &w3p, &bv.b3,
            )
            .unwrap();
            let v = net.v3.as_ref().unwrap();
            assert!(v.small_weights, "big={big}");
            assert!(!v.small_biases, "big={big}");
            assert!(net.small_output_weights(), "big={big}");
            for bucket in 0..OUTPUT_BUCKETS {
                let want = v3_reference_i64(&net, &us, &them, bucket);
                assert_eq!(
                    net.output_with_bucket(&us, &them, bucket),
                    want,
                    "big={big} bucket={bucket}"
                );
                assert_eq!(
                    net.output_small_with_bucket(&us, &them, bucket),
                    want,
                    "small big={big} bucket={bucket}"
                );
            }
        }
    }

    #[test]
    fn v3_generic_fast_quantization_matches_reference() {
        let h = 16;
        let base = random_network_v3(h, 123);
        let bv = base.v3.as_ref().unwrap();
        let mut w1p = vec![0i16; h * L1];
        for i in 0..h {
            for o in 0..L1 {
                w1p[i * L1 + o] = bv.w1[o * h + i];
            }
        }
        let mut w2p = vec![0i16; L1 * L2];
        for i in 0..L1 {
            for o in 0..L2 {
                w2p[i * L2 + o] = bv.w2[o * L1 + i];
            }
        }
        let mut w3p = vec![0i16; L2 * OUTPUT_BUCKETS];
        for i in 0..L2 {
            for k in 0..OUTPUT_BUCKETS {
                w3p[i * OUTPUT_BUCKETS + k] = bv.w3[k * L2 + i];
            }
        }
        let us: Vec<i16> = (0..h).map(|i| ((i as i16 * 197) % 500) - 250).collect();
        let them: Vec<i16> = (0..h).map(|i| ((i as i16 * 211) % 500) - 250).collect();
        for (qa, qb) in [
            (255i32, 64i32),
            (181, 64),
            (255, 127),
            (181, 127),
            (1, 1),
            (255, 1),
        ] {
            let net = Network::from_v3_weights(
                h, 400, qa, qb, &base.w0, &base.b0, &w1p, &bv.b1, &w2p, &bv.b2, &w3p, &bv.b3,
            )
            .unwrap();
            let v = net.v3.as_ref().unwrap();
            assert!(
                v.small_weights && net.small_output_weights(),
                "qa={qa} qb={qb}"
            );
            for bucket in 0..OUTPUT_BUCKETS {
                let want = v3_reference_i64(&net, &us, &them, bucket);
                assert_eq!(
                    net.output_with_bucket(&us, &them, bucket),
                    want,
                    "with qa={qa} qb={qb} bucket={bucket}"
                );
                assert_eq!(
                    net.output_small_with_bucket(&us, &them, bucket),
                    want,
                    "small qa={qa} qb={qb} bucket={bucket}"
                );
            }
        }
    }

    fn v3_f64_reference(net: &Network, us: &[i16], them: &[i16], bucket: usize) -> f64 {
        let v = net.v3.as_ref().unwrap();
        let h = net.hidden;
        let qa = f64::from(net.qa);
        let qb = f64::from(net.qb);
        let s = qa * qb;
        let crelu = |x: i16| (f64::from(x) / qa).clamp(0.0, 1.0);
        let half = h / 2;
        let mut p = vec![0.0f64; h];
        for j in 0..half {
            p[j] = crelu(us[j]) * crelu(us[j + half]);
            p[half + j] = crelu(them[j]) * crelu(them[j + half]);
        }
        let mut a1 = [0.0f64; L1];
        for o in 0..L1 {
            let dot: f64 = (0..h).map(|i| p[i] * f64::from(v.w1[o * h + i]) / qb).sum();
            let z = dot + f64::from(v.b1[o]) / s;
            a1[o] = z.clamp(0.0, 1.0).powi(2);
        }
        let mut a2 = [0.0f64; L2];
        for o in 0..L2 {
            let dot: f64 = (0..L1)
                .map(|i| a1[i] * f64::from(v.w2[o * L1 + i]) / qb)
                .sum();
            let z = dot + f64::from(v.b2[o]) / s;
            a2[o] = z.clamp(0.0, 1.0).powi(2);
        }
        let k = bucket.min(OUTPUT_BUCKETS - 1);
        let dot: f64 = (0..L2)
            .map(|i| a2[i] * f64::from(v.w3[k * L2 + i]) / qb)
            .sum();
        let z3 = dot + f64::from(v.b3[k]) / s;
        z3 * f64::from(net.scale)
    }

    #[test]
    fn v3_matches_f64_reference() {
        let net = random_network_v3(32, 17);
        let fens = [
            chess::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ];
        let mut acc = AccStack::new(net.hidden, 1);
        let mut max_diff = 0.0f64;
        let mut buckets = [false; OUTPUT_BUCKETS];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            acc.refresh(0, &pos, &net);
            let us = acc.get(0, pos.side_to_move());
            let them = acc.get(0, !pos.side_to_move());
            let bucket = output_bucket(pos.occupied().count_ones() as usize);
            buckets[bucket] = true;
            let got = net.output_with_bucket(us, them, bucket);
            let want = v3_f64_reference(&net, us, them, bucket);
            let diff = (f64::from(got) - want).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 3.0,
                "{fen}: int {got}, f64 {want:.3}, diff {diff:.3}"
            );
        }
        assert!(buckets.iter().filter(|&&x| x).count() >= 2);
        assert!(max_diff < 3.0);
    }

    #[test]
    fn v3_finish_units_uses_i128_fallback_on_checked_mul_overflow() {
        let h = 2;
        let w0 = vec![0i16; INPUT_BUCKETS * INPUTS * h];
        let b0 = vec![0i16; h];
        let w1 = vec![0i16; h * L1];
        let b1 = vec![0i32; L1];
        let w2 = vec![0i16; L1 * L2];
        let b2 = vec![0i32; L2];
        let w3 = vec![0i16; L2 * OUTPUT_BUCKETS];
        let b3 = vec![0i32; OUTPUT_BUCKETS];

        for (qa, qb) in [(255i32, 64i32), (4096, 4096)] {
            let net = Network::from_v3_weights(
                h,
                i32::MAX,
                qa,
                qb,
                &w0,
                &b0,
                &w1,
                &b1,
                &w2,
                &b2,
                &w3,
                &b3,
            )
            .unwrap();
            let units = if qa == 255 {
                4_294_967_299i64
            } else {
                6_442_319_871i64
            };
            assert!(
                units.checked_mul(i64::from(i32::MAX)).is_none(),
                "jednostki muszą wymusić i128: qa={qa} qb={qb}"
            );
            let want = (i128::from(units) * i128::from(i32::MAX)
                / (i128::from(qa) * i128::from(qb)))
            .clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32;
            assert_eq!(want, i32::MAX);
            assert_eq!(net.finish_units(units), want, "qa={qa} qb={qb}");
            assert_eq!(
                net.finish_units(units),
                net.finish_units_i128(units),
                "qa={qa} qb={qb}"
            );

            let neg = -units;
            let want_neg = (i128::from(neg) * i128::from(i32::MAX)
                / (i128::from(qa) * i128::from(qb)))
            .clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32;
            assert_eq!(want_neg, i32::MIN);
            assert_eq!(net.finish_units(neg), want_neg, "qa={qa} qb={qb}");
            assert_eq!(
                net.finish_units(neg),
                net.finish_units_i128(neg),
                "qa={qa} qb={qb}"
            );
        }
    }

    #[test]
    fn v3_finny_cache_hit_on_return_to_cached_king_zone() {
        let net = random_network_v3(16, 31);
        let start = Position::from_fen("4k2r/8/8/8/8/8/8/3K1N2 w - - 0 1").unwrap();
        let mut pos = start.clone();
        let mut acc = AccStack::new(16, 8);
        let mut fresh = AccStack::new(16, 1);
        acc.refresh(0, &pos, &net);
        fresh.refresh(0, &pos, &net);
        let zone_d1 = king_zone(Color::White, Square::new(3, 0));
        let zone_e1 = king_zone(Color::White, Square::new(4, 0));
        assert_ne!(zone_d1, zone_e1);
        let board0 = acc.v3.as_ref().unwrap().boards[0];
        let acc_d1 = acc.get(0, Color::White).to_vec();
        assert_eq!(
            acc.v3.as_ref().unwrap().finny.get(0, zone_d1, &board0, 16),
            Some(acc_d1.as_slice()),
            "świeży refresh wypełnia tabelę Finny'ego"
        );
        // Wyrównanie 64 B każdego slotu akumulatora.
        assert_eq!(acc.data.as_ptr() as usize % 64, 0);
        assert_eq!(acc.get(0, Color::White).as_ptr() as usize % 64, 0);
        assert_eq!(acc.get(0, Color::Black).as_ptr() as usize % 64, 0);

        // Król biały wychodzi ze strefy d1; czarna wieża i biały skoczek wykonują
        // ruch wahadłowy, wracając do dokładnie tej samej planszy poza królem.
        let ruchy = ["d1e1", "h8h7", "f1g3", "h7h6", "g3f1", "h6h8"];
        for (ply, uci) in ruchy.iter().enumerate() {
            let m = pos.parse_uci_move(uci).unwrap();
            let d = move_delta(&pos, m);
            acc.apply(ply, &d, &net);
            pos.do_move(m);
            fresh.refresh(0, &pos, &net);
            acc.update(ply + 1, &net);
            for c in Color::ALL {
                assert_eq!(
                    acc.get(ply + 1, c),
                    fresh.get(0, c),
                    "ply={} ruch={uci}",
                    ply + 1
                );
            }
            assert_eq!(
                acc.evaluate(ply + 1, pos.side_to_move(), &net),
                fresh.evaluate(0, pos.side_to_move(), &net),
                "ocena ply={} ruch={uci}",
                ply + 1
            );
        }

        // Biały król wraca e1->d1 na planszę board0; wpis strefy d1 jest w cache.
        assert_eq!(pos.king_sq(Color::White), Square::new(4, 0));
        let old_zone = king_zone(Color::White, pos.king_sq(Color::White));
        assert_ne!(old_zone, zone_d1);
        let st = acc.v3.as_ref().unwrap();
        assert_eq!(
            st.finny.get(0, zone_d1, &board0, 16),
            Some(acc_d1.as_slice()),
            "wpis strefy d1 musi przetrwać nieobecność króla"
        );
        assert_ne!(acc.board_at(6), board0);

        let m = pos.parse_uci_move("e1d1").unwrap();
        let d = move_delta(&pos, m);
        acc.apply(6, &d, &net);
        pos.do_move(m);
        acc.update(7, &net);
        assert_eq!(
            acc.v3.as_ref().unwrap().boards[7],
            board0,
            "powrót króla odtwarza bitboardy ścieżki Finny'ego"
        );
        fresh.refresh(0, &pos, &net);
        for c in Color::ALL {
            assert_eq!(acc.get(7, c), fresh.get(0, c), "powrót do strefy d1");
        }
        assert_eq!(
            acc.evaluate(7, pos.side_to_move(), &net),
            fresh.evaluate(0, pos.side_to_move(), &net)
        );

        // Różnicowe trafienie Finny'ego: powrót do strefy e1 po ruchu figury niebędącej królem.
        let mut pos2 = start.clone();
        let mut acc2 = AccStack::new(16, 8);
        let mut fresh2 = AccStack::new(16, 1);
        acc2.refresh(0, &pos2, &net);
        for (ply, uci) in ["d1e1", "h8h7", "e1d1", "h7h6", "d1e1"].iter().enumerate() {
            let m = pos2.parse_uci_move(uci).unwrap();
            let d = move_delta(&pos2, m);
            acc2.apply(ply, &d, &net);
            pos2.do_move(m);
            fresh2.refresh(0, &pos2, &net);
            acc2.update(ply + 1, &net);
            for c in Color::ALL {
                assert_eq!(
                    acc2.get(ply + 1, c),
                    fresh2.get(0, c),
                    "finny diff ply={} ruch={uci}",
                    ply + 1
                );
            }
        }
        // Bezpośrednia weryfikacja zgodności BitBoardState z Position oraz różnicy po invalidate.
        assert_eq!(acc2.board_at(5), BitBoardState::from_pos(&pos2));
        acc.invalidate_cache();
        let st = acc.v3.as_ref().unwrap();
        assert!(st.finny.get(0, zone_d1, &board0, 16).is_none());
        assert!(st.finny.get(0, zone_e1, &board0, 16).is_none());
    }

    #[test]
    fn v4_finny_diff_and_zero_copy_null_move() {
        let net = random_network_v4(32, 41);
        assert!(net.has_king_buckets());
        let mut pos = Position::from_fen("4k2r/8/8/8/8/8/8/3K1N2 w - - 0 1").unwrap();
        let mut acc = AccStack::new(32, 16);
        let mut fresh = AccStack::new(32, 1);
        acc.refresh(0, &pos, &net);
        assert_eq!(acc.data.as_ptr() as usize % 64, 0);
        assert_eq!(acc.get(0, Color::White).as_ptr() as usize % 64, 0);
        assert_eq!(acc.get(0, Color::Black).as_ptr() as usize % 64, 0);

        // Ruch zerowy współdzieli sloty obu perspektyw bez kopiowania.
        acc.copy_up(0);
        acc.update(1, &net);
        assert_eq!(acc.meta[1].slot, acc.meta[0].slot);
        assert_eq!(acc.get(1, Color::White), acc.get(0, Color::White));
        assert_eq!(acc.get(1, Color::Black), acc.get(0, Color::Black));

        // Leniwy przeskok strefy króla przez niepoliczone ply + różnicowe trafienie Finny'ego.
        let moves = ["d1e1", "h8h7", "e1d1", "h7h6", "f1g3", "h6h5", "d1e1"];
        for (i, uci) in moves.iter().enumerate() {
            let ply = i + 1;
            let m = pos.parse_uci_move(uci).unwrap();
            let d = move_delta(&pos, m);
            acc.apply(ply, &d, &net);
            pos.do_move(m);
            // Nie wywołujemy update() na pośrednich ply, żeby wymusić przeskok strefy.
            if i == 2 || i == 6 {
                fresh.refresh(0, &pos, &net);
                assert_eq!(
                    acc.evaluate(ply + 1, pos.side_to_move(), &net),
                    fresh.evaluate(0, pos.side_to_move(), &net),
                    "v4 eval ply={} ruch={uci}",
                    ply + 1
                );
                for c in Color::ALL {
                    assert_eq!(
                        acc.get(ply + 1, c),
                        fresh.get(0, c),
                        "v4 acc ply={} persp={c:?}",
                        ply + 1
                    );
                }
            }
        }
        assert_eq!(acc.board_at(moves.len() + 1), BitBoardState::from_pos(&pos));
    }

    #[test]
    fn align64_and_add_sub_rows_inplace_match_scalar() {
        let blocks = vec![simd::Align64I16::default(); 4];
        assert_eq!(blocks.as_ptr() as usize % 64, 0);
        assert_eq!(simd::blocks_as_i16(&blocks).len(), 128);

        for n in [7usize, 16, 33, 64, 128, 145, 256] {
            let base: Vec<i16> = (0..n)
                .map(|i| match i % 5 {
                    0 => i16::MAX,
                    1 => i16::MIN,
                    _ => (i as i16).wrapping_mul(311).wrapping_sub(500),
                })
                .collect();
            let r1: Vec<i16> = (0..n)
                .map(|i| (i as i16).wrapping_mul(17).wrapping_add(3))
                .collect();
            let r2: Vec<i16> = (0..n).map(|i| (i as i16).wrapping_mul(-41)).collect();
            let s1: Vec<i16> = (0..n).map(|i| (i as i16).wrapping_mul(13)).collect();
            let s2: Vec<i16> = (0..n).map(|i| (i as i16).wrapping_mul(-29)).collect();

            for (adds, subs) in [
                (vec![], vec![]),
                (vec![r1.as_slice()], vec![]),
                (vec![], vec![s1.as_slice()]),
                (
                    vec![r1.as_slice(), r2.as_slice()],
                    vec![s1.as_slice(), s2.as_slice()],
                ),
            ] {
                let mut got = base.clone();
                simd::add_sub_rows_inplace(&mut got, &adds, &subs);
                let mut got_acc = base.clone();
                let mut got_dst = vec![0i16; n];
                simd::add_sub_rows_inplace_copy(&mut got_acc, &mut got_dst, &adds, &subs);
                let mut want = base.clone();
                for i in 0..n {
                    let mut v = want[i];
                    for r in &adds {
                        v = v.wrapping_add(r[i]);
                    }
                    for s in &subs {
                        v = v.wrapping_sub(s[i]);
                    }
                    want[i] = v;
                }
                assert_eq!(got, want, "n={n} adds={} subs={}", adds.len(), subs.len());
                assert_eq!(
                    got_acc,
                    want,
                    "copy acc n={n} adds={} subs={}",
                    adds.len(),
                    subs.len()
                );
                assert_eq!(
                    got_dst,
                    want,
                    "copy dst n={n} adds={} subs={}",
                    adds.len(),
                    subs.len()
                );
            }
        }
    }
}
