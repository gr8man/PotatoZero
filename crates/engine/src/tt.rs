//! Tablica transpozycji: klastry 64 B (4 wpisy po 16 B), zapis bez blokad z kontrolą XOR.
//!
//! Wpis = dwa `AtomicU64`: `key ^ data` i `data`. Odczyt sprawdza `slot0 ^ data == key`,
//! więc rozerwany zapis z innego wątku wygląda jak brak trafienia (Lazy SMP w etapie 4).
//!
//! Lekcje z chess_v2 (PLAN.md 1C):
//! - wiek jest 5-bitową generacją porównywaną modulo 32, więc nie „zawija” starych wpisów
//!   w świeże (`relative_age`),
//! - oceny matowe i z tablic końcówek są przeliczane względem `ply` symetrycznie
//!   (`score_to_tt` / `score_from_tt`).

use std::sync::atomic::{AtomicU64, Ordering};

use chess::Move;

use crate::score::{MATE_IN_MAX_PLY, TB_WIN_IN_MAX_PLY};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

impl Bound {
    fn from_bits(b: u64) -> Bound {
        match b & 3 {
            1 => Bound::Upper,
            2 => Bound::Lower,
            3 => Bound::Exact,
            _ => Bound::None,
        }
    }
}

/// Odczytany wpis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
    pub pv: bool,
}

const ENTRIES: usize = 4;
const GEN_BITS: u32 = 5;
const GEN_CYCLE: u8 = 1 << GEN_BITS;
const GEN_MASK: u8 = GEN_CYCLE - 1;
/// Głębokość zapisywana z przesunięciem, żeby qsearch (0 i mniej) mieścił się w `u8`.
const DEPTH_OFFSET: i32 = 8;

#[repr(C, align(64))]
#[derive(Debug, Default)]
struct Cluster {
    slots: [AtomicU64; 2 * ENTRIES],
}

/// Pamięć pod tablicę transpozycji: na Linuxie 2 MB huge pages (mniej TLB misses),
/// z fallbackiem do zwykłej alokacji, jeśli wyrównany przydział się nie uda.
#[derive(Debug)]
struct Clusters {
    ptr: std::ptr::NonNull<Cluster>,
    len: usize,
    layout: std::alloc::Layout,
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
unsafe extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
}

#[allow(unsafe_code)]
impl Clusters {
    #[cfg(target_os = "linux")]
    const HUGE_PAGE: usize = 2 * 1024 * 1024;
    /// Linux `MADV_HUGEPAGE` (z `sys/mman.h`).
    #[cfg(target_os = "linux")]
    const MADV_HUGEPAGE: i32 = 14;

    fn try_new(n: usize) -> Option<Clusters> {
        let bytes = n.checked_mul(std::mem::size_of::<Cluster>())?;
        #[cfg(target_os = "linux")]
        if let Some(layout) = Self::huge_layout(bytes)
            && let Some(c) = Self::alloc_huge(layout, n)
        {
            return Some(c);
        }
        let layout =
            std::alloc::Layout::from_size_align(bytes, std::mem::align_of::<Cluster>()).ok()?;
        Self::alloc_zeroed(layout, n)
    }

    #[cfg(target_os = "linux")]
    fn huge_layout(bytes: usize) -> Option<std::alloc::Layout> {
        let size = bytes
            .checked_add(Self::HUGE_PAGE - 1)?
            .checked_div(Self::HUGE_PAGE)?
            .checked_mul(Self::HUGE_PAGE)?;
        std::alloc::Layout::from_size_align(size, Self::HUGE_PAGE).ok()
    }

    /// Alokuje bez dotykania stron, prosi o huge page i dopiero wtedy zeruje pamięć:
    /// `MADV_HUGEPAGE` musi zadziałać, zanim powstaną strony 4 KB.
    #[cfg(target_os = "linux")]
    fn alloc_huge(layout: std::alloc::Layout, len: usize) -> Option<Clusters> {
        // SAFETY: `layout` ma niezerowy rozmiar; wynik sprawdzamy na null.
        let raw = unsafe { std::alloc::alloc(layout) };
        let ptr = std::ptr::NonNull::new(raw.cast::<Cluster>())?;
        // SAFETY: blok ma `layout.size()` bajtów i jest żywy do `Drop`; `madvise` to
        // podpowiedź, a zerowanie inicjalizuje każdy `Cluster` (pola `AtomicU64`).
        unsafe {
            let _ = madvise(ptr.as_ptr().cast(), layout.size(), Self::MADV_HUGEPAGE);
            std::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, layout.size());
        }
        Some(Clusters { ptr, len, layout })
    }

    fn alloc_zeroed(layout: std::alloc::Layout, len: usize) -> Option<Clusters> {
        // SAFETY: `layout` ma niezerowy rozmiar; wynik sprawdzamy na null.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = std::ptr::NonNull::new(raw.cast::<Cluster>())?;
        Some(Clusters { ptr, len, layout })
    }
}

#[allow(unsafe_code)]
impl std::ops::Deref for Clusters {
    type Target = [Cluster];
    fn deref(&self) -> &[Cluster] {
        // SAFETY: `ptr` wskazuje `len` zainicjalizowanych (zerowych) `Cluster` w zaalokowanym
        // bloku, który żyje do `Drop`; pamięć nie jest zwalniana ani przenoszona.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

#[allow(unsafe_code)]
impl Drop for Clusters {
    fn drop(&mut self) {
        // SAFETY: zwalniamy dokładnie ten sam layout, którym zaalokowano `ptr`.
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout);
        }
    }
}

// SAFETY: `Cluster` składa się wyłącznie z `AtomicU64`; `Clusters` jest niezmienne co do
// adresu i rozmiaru, a dostęp do atomików jest bezpieczny między wątkami.
#[allow(unsafe_code)]
unsafe impl Send for Clusters {}
#[allow(unsafe_code)]
unsafe impl Sync for Clusters {}

#[derive(Debug)]
pub struct Tt {
    clusters: Clusters,
    generation: std::sync::atomic::AtomicU8,
}

/// Pakowanie: ruch 16 | wynik 16 | ocena 16 | głębokość 8 | gen 5 + pv 1 + bound 2.
#[inline]
fn pack(mv: Move, score: i32, eval: i32, depth: i32, gen8: u8) -> u64 {
    (mv.0 as u64)
        | ((score as i16 as u16 as u64) << 16)
        | ((eval as i16 as u16 as u64) << 32)
        | (((depth + DEPTH_OFFSET).clamp(1, 255) as u64) << 48)
        | ((gen8 as u64) << 56)
}

#[inline]
fn unpack(data: u64) -> Entry {
    let gb = (data >> 56) as u8;
    Entry {
        mv: Move(data as u16),
        score: (data >> 16) as u16 as i16 as i32,
        eval: (data >> 32) as u16 as i16 as i32,
        depth: ((data >> 48) & 0xFF) as i32 - DEPTH_OFFSET,
        bound: Bound::from_bits(gb as u64),
        pv: gb & 4 != 0,
    }
}

#[inline]
fn depth_raw(data: u64) -> i32 {
    ((data >> 48) & 0xFF) as i32
}

#[inline]
fn gen_of(data: u64) -> u8 {
    ((data >> 56) as u8) >> 3
}

impl Tt {
    /// Tablica o rozmiarze `mb` megabajtów (co najmniej 1 klaster). Panikuje przy braku
    /// pamięci — wejście użytkownika idzie przez [`Tt::try_new`].
    pub fn new(mb: usize) -> Tt {
        Tt::try_new(mb).expect("brak pamięci na TT")
    }

    /// Jak [`Tt::new`], ale `None`, gdy nie da się zaalokować pamięci.
    pub fn try_new(mb: usize) -> Option<Tt> {
        let bytes = mb.max(1).checked_mul(1024 * 1024)?;
        let n = (bytes / std::mem::size_of::<Cluster>()).max(1);
        let clusters = Clusters::try_new(n)?;
        Some(Tt {
            clusters,
            generation: std::sync::atomic::AtomicU8::new(0),
        })
    }

    pub fn clear(&self) {
        for c in self.clusters.iter() {
            for s in &c.slots {
                s.store(0, Ordering::Relaxed);
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Nowe wyszukiwanie: kolejna generacja (modulo 32).
    pub fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed);
        self.generation.store((g + 1) & GEN_MASK, Ordering::Relaxed);
    }

    #[inline]
    fn generation(&self) -> u8 {
        self.generation.load(Ordering::Relaxed)
    }

    #[inline]
    fn cluster(&self, key: u64) -> &Cluster {
        // Mnożenie zamiast modulo: równomierny indeks dla dowolnej liczby klastrów.
        let idx = ((key as u128 * self.clusters.len() as u128) >> 64) as usize;
        &self.clusters[idx]
    }

    /// Wiek wpisu względem zadanej generacji (0 = bieżąca), odporny na zawinięcie licznika.
    #[inline]
    fn relative_age(&self, data: u64, cur_gen: u8) -> i32 {
        ((GEN_CYCLE + cur_gen - gen_of(data)) & GEN_MASK) as i32
    }

    pub fn probe(&self, key: u64) -> Option<Entry> {
        let c = self.cluster(key);
        for i in 0..ENTRIES {
            let data = c.slots[2 * i + 1].load(Ordering::Relaxed);
            let k = c.slots[2 * i].load(Ordering::Relaxed);
            if data != 0 && k ^ data == key {
                return Some(unpack(data));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        eval: i32,
        depth: i32,
        bound: Bound,
        pv: bool,
    ) {
        let c = self.cluster(key);
        let cur_gen = self.generation();
        // Wybór slotu: ten sam klucz, puste, albo najmniej wartościowy (płytki i stary).
        let mut target = 0;
        let mut worst = i32::MAX;
        let mut old_data = 0;
        let mut same = false;
        for i in 0..ENTRIES {
            let data = c.slots[2 * i + 1].load(Ordering::Relaxed);
            let k = c.slots[2 * i].load(Ordering::Relaxed);
            if data == 0 {
                target = i;
                old_data = 0;
                same = false;
                break;
            }
            if k ^ data == key {
                target = i;
                old_data = data;
                same = true;
                break;
            }
            let value = depth_raw(data) - 8 * self.relative_age(data, cur_gen);
            if value < worst {
                worst = value;
                target = i;
                old_data = data;
            }
        }
        let mut mv = mv;
        if same {
            let old = unpack(old_data);
            // Ten sam klucz: nie nadpisuj głębszego wpisu z bieżącej generacji płytkim
            // nie-dokładnym wynikiem; zachowaj stary ruch, gdy nowy go nie ma.
            if mv == Move::NONE {
                mv = old.mv;
            }
            if bound != Bound::Exact
                && depth + 4 <= old.depth
                && self.relative_age(old_data, cur_gen) == 0
            {
                return;
            }
        }
        let gb = (cur_gen << 3) | ((pv as u8) << 2) | bound as u8;
        let data = pack(mv, score, eval, depth, gb);
        c.slots[2 * target].store(key ^ data, Ordering::Relaxed);
        c.slots[2 * target + 1].store(data, Ordering::Relaxed);
    }

    /// Zapełnienie w promilach (próbka pierwszych 1000 klastrów, tylko bieżąca generacja).
    pub fn hashfull(&self) -> u32 {
        let n = self.clusters.len().min(1000);
        let cur_gen = self.generation();
        let mut used = 0;
        for c in &self.clusters[..n] {
            for i in 0..ENTRIES {
                let data = c.slots[2 * i + 1].load(Ordering::Relaxed);
                if data != 0 && self.relative_age(data, cur_gen) == 0 {
                    used += 1;
                }
            }
        }
        (used * 1000 / (n * ENTRIES)) as u32
    }

    /// Podpowiedź dla procesora: pobierz klaster do cache.
    #[inline]
    #[allow(unsafe_code)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `self.cluster(key)` zwraca poprawny wskaźnik do zaalokowanego `Cluster`;
        // `_mm_prefetch` tylko podpowiada sprzętowi i nie dereferencjuje pamięci w modelu Rust.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                (self.cluster(key) as *const Cluster).cast::<i8>(),
            );
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `self.cluster(key)` zwraca poprawny wskaźnik do zaalokowanego `Cluster`;
        // `prfm` jest podpowiedzią sprzętową i nie dereferencjuje pamięci w modelu Rust.
        unsafe {
            let ptr = (self.cluster(key) as *const Cluster).cast::<u8>();
            core::arch::asm!(
                "prfm pldl1keep, [{p}]",
                p = in(reg) ptr,
                options(nostack, preserves_flags, readonly),
            );
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = key;
        }
    }
}

/// Ocena do zapisu w TT: maty i wygrane z tablic jako odległość od bieżącego węzła.
#[inline]
pub fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score >= TB_WIN_IN_MAX_PLY {
        score + ply
    } else if score <= -TB_WIN_IN_MAX_PLY {
        score - ply
    } else {
        score
    }
}

/// Ocena z TT z powrotem względem korzenia. Wynik matowy/TB, który przy obecnym liczniku
/// 50 ruchów mógłby nie zdążyć, jest obniżany do granicy (jak w Stockfishu).
#[inline]
pub fn score_from_tt(score: i32, ply: i32, rule50: i32) -> i32 {
    use crate::score::{MATE, TB_WIN};
    if score >= TB_WIN_IN_MAX_PLY {
        // Mat lub wygrana TB, której mogłaby nie zdążyć przed regułą 50 ruchów.
        if score >= MATE_IN_MAX_PLY && MATE - score > 100 - rule50 {
            return TB_WIN_IN_MAX_PLY - 1;
        }
        if TB_WIN - score > 100 - rule50 {
            return TB_WIN_IN_MAX_PLY - 1;
        }
        score - ply
    } else if score <= -TB_WIN_IN_MAX_PLY {
        if score <= -MATE_IN_MAX_PLY && MATE + score > 100 - rule50 {
            return -TB_WIN_IN_MAX_PLY + 1;
        }
        if TB_WIN + score > 100 - rule50 {
            return -TB_WIN_IN_MAX_PLY + 1;
        }
        score + ply
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::{MATE, TB_WIN, mate_in, mated_in};

    #[test]
    fn store_and_probe_round_trip() {
        let tt = Tt::new(1);
        let m = Move(0x1234);
        tt.store(42, m, -317, 55, 7, Bound::Lower, true);
        let e = tt.probe(42).unwrap();
        assert_eq!(
            (e.mv, e.score, e.eval, e.depth, e.bound, e.pv),
            (m, -317, 55, 7, Bound::Lower, true)
        );
        assert!(tt.probe(43).is_none());
        tt.store(42, m, 0, 0, -1, Bound::Upper, false);
        assert!(tt.probe(42).is_some());
    }

    #[test]
    fn mate_scores_round_trip_at_any_ply() {
        for ply in 0..100 {
            for s in [
                mate_in(ply + 3),
                mated_in(ply + 5),
                TB_WIN - ply - 7,
                -TB_WIN + ply + 9,
                123,
                -456,
            ] {
                let back = score_from_tt(score_to_tt(s, ply), ply, 0);
                assert_eq!(back, s, "ply {ply} wynik {s}");
            }
        }
        // Mat znaleziony na ply 10 w odległości 4 od węzła: odczyt na ply 2 to mat w 6.
        let stored = score_to_tt(mate_in(10 + 4), 10);
        assert_eq!(score_from_tt(stored, 2, 0), mate_in(2 + 4));
        assert_eq!(MATE - stored, 4);
    }

    #[test]
    fn mate_beyond_fifty_move_horizon_is_capped() {
        let stored = score_to_tt(mate_in(30), 0);
        assert!(score_from_tt(stored, 0, 90) < mate_in(30));
        assert_eq!(score_from_tt(stored, 0, 0), mate_in(30));
    }

    #[test]
    fn age_survives_generation_wrap() {
        let tt = Tt::new(1);
        // Stary wpis o dużej głębokości.
        tt.store(1, Move(1), 0, 0, 20, Bound::Exact, false);
        for _ in 0..300 {
            tt.new_search();
        }
        let old = tt
            .clusters
            .iter()
            .position(|c| c.slots[1].load(Ordering::Relaxed) != 0)
            .unwrap();
        // Wypełnij ten sam klaster świeżymi płytkimi wpisami o innych kluczach.
        let mut stored = 0;
        let mut k = 2u64;
        while stored < ENTRIES {
            if std::ptr::eq(tt.cluster(k), &tt.clusters[old]) {
                tt.store(k, Move(2), 0, 0, 1, Bound::Exact, false);
                stored += 1;
            }
            k = k.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        }
        // Stary wpis (300 wyszukiwań temu) musiał przegrać ze świeżymi mimo głębokości 20,
        // chyba że jego wiek modulo 32 akurat wynosi 0 — wtedy test nie dowodzi niczego.
        if (300 % GEN_CYCLE as usize) != 0 {
            assert!(tt.probe(1).is_none(), "stary głęboki wpis wypiera świeże");
        }
    }

    #[test]
    fn allocation_keeps_requested_size_and_alignment() {
        let tt = Tt::new(1);
        assert_eq!(
            tt.clusters.len(),
            1024 * 1024 / std::mem::size_of::<Cluster>()
        );
        #[cfg(target_os = "linux")]
        assert_eq!(
            tt.clusters.ptr.as_ptr() as usize % Clusters::HUGE_PAGE,
            0,
            "TT powinna być wyrównana do 2 MB"
        );
    }

    #[test]
    fn hashfull_counts_current_generation() {
        let tt = Tt::new(1);
        assert_eq!(tt.hashfull(), 0);
        for k in 1..20_000u64 {
            tt.store(
                k.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                Move(1),
                0,
                0,
                1,
                Bound::Exact,
                false,
            );
        }
        assert!(tt.hashfull() > 0);
        tt.new_search();
        assert_eq!(tt.hashfull(), 0);
    }
}
