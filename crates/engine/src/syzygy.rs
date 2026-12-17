//! Sondowanie tablic końcówek Syzygy (pliki `.rtbw` = WDL), własna implementacja w samym Rust
//! (bez `unsafe` i bez zewnętrznych bibliotek), przeniesiona z chess_v2 (tam także DTZ).
//!
//! Format jest nieoficjalnie udokumentowany przez implementację Ronalda de Mana; ten kod odtwarza
//! jego kodowanie indeksów i dekompresję par symboli, a poprawność jest sprawdzana testami na
//! prawdziwych plikach (patrz `tests/syzygy.rs`).
//!
//! **Zakres:** WDL z pionami i bez (sonda [`Tablebase::probe_wdl`]). Parser plików rozumie też
//! nagłówki DTZ, ale sondy DTZ tu jeszcze nie ma (w chess_v2 jest, bez pionów).
//!
//! **Odczyt plików:** w pamięci jest tylko początek pliku (nagłówek, kodowanie, tablice symboli
//! i mapy DTZ, zwykle kilka–kilkaset KB); indeksy i bloki danych są czytane z dysku przy każdej
//! sondzie (`read_exact_at`, pamięć podręczną stron trzyma system). Tablice 7-figurowe mają razem
//! ok. 17 TB, więc wczytywanie całych plików do pamięci nie wchodzi w grę.
//!
//! Wartości WDL: `-2` przegrana, `-1` przegrana "z klauzulą 50 ruchów" (blessed loss), `0` remis,
//! `1` wygrana z klauzulą 50 ruchów (cursed win), `2` wygrana.

use chess::{Bitboard, Color, MoveKind, PieceType, Position, generate_legal};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io;
use std::path::PathBuf;
use std::sync::OnceLock;

const WDL_MAGIC: [u8; 4] = [0x71, 0xe8, 0x23, 0x5d];
const DTZ_MAGIC: [u8; 4] = [0xd7, 0x66, 0x0c, 0xa5];
const MAX_PIECES: usize = 7;
/// Ile pierwszych bajtów pliku czytamy od razu (nagłówek musi się w tym zmieścić; przy większym
/// nagłówku próbujemy dalej, do [`MAX_HEADER`]).
const PREFIX: usize = 1 << 20;
/// Górna granica nagłówka: uszkodzony plik nie może kazać czytać całego pliku do pamięci.
const MAX_HEADER: usize = 64 << 20;

// ---------- tablice indeksowania (wyliczane, nie przepisywane) ----------

struct Indices {
    /// `binomial[k][n]` = C(n, k + 1)
    binomial: [[u64; 64]; 6],
    /// Indeks pary królów (pierwszy w trójkącie symetrii, drugi na dowolnym polu); -1 = nielegalne.
    kkidx: [[i32; 64]; 10],
    triangle: [u8; 64],
    lower: [u8; 64],
    offdiag: [i8; 64],
    /// Indeks pola piona w obrębie pliku (po złożeniu plików e–h na a–d): `plik * 6 + rząd - 1`.
    flap: [u8; 64],
    /// Numeracja 48 pól pionów (rzędy 2–7) tak, że pary lustrzane d/e leżą obok siebie.
    ptwist: [u8; 64],
    /// `pawnidx[n - 1][flap]`: liczba układów wiodących pionów o mniejszym wiodącym polu.
    pawnidx: [[u64; 24]; 5],
    /// `pfactor[n - 1][plik]`: liczba układów n wiodących pionów, gdy najniższy stoi na pliku.
    pfactor: [[u64; 4]; 5],
}

#[allow(clippy::needless_range_loop)]
fn indices() -> &'static Indices {
    static CELL: OnceLock<Indices> = OnceLock::new();
    CELL.get_or_init(|| {
        let mut binomial = [[0u64; 64]; 6];
        for (k, row) in binomial.iter_mut().enumerate() {
            for (n, cell) in row.iter_mut().enumerate() {
                let (mut num, mut den) = (1u64, 1u64);
                for i in 0..=k {
                    num *= (n as u64).wrapping_sub(i as u64);
                    den *= i as u64 + 1;
                }
                *cell = if n <= k { 0 } else { num / den };
            }
        }
        let mut triangle = [0u8; 64];
        let mut lower = [0u8; 64];
        let mut offdiag = [0i8; 64];
        let mut next_lower = 0u8;
        for sq in 0..64usize {
            let (r, f) = (sq / 8, sq % 8);
            let (fr, rr) = (f.min(7 - f), r.min(7 - r));
            let (a, b) = (fr.min(rr), fr.max(rr));
            triangle[sq] = match (a, b) {
                (0, 1) => 0,
                (0, 2) => 1,
                (0, 3) => 2,
                (1, 2) => 3,
                (1, 3) => 4,
                (2, 3) => 5,
                (0, 0) => 6,
                (1, 1) => 7,
                (2, 2) => 8,
                _ => 9,
            };
            offdiag[sq] = match r.cmp(&f) {
                std::cmp::Ordering::Greater => 1,
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
            };
            if f == r {
                lower[sq] = 28 + f as u8;
            } else if f > r {
                lower[sq] = next_lower;
                next_lower += 1;
            }
        }
        for sq in 0..64usize {
            let (r, f) = (sq / 8, sq % 8);
            if f < r {
                lower[sq] = lower[f * 8 + r];
            }
        }
        // Kwadrat reprezentujący klasę trójkąta (pierwszy król).
        const INV_TRIANGLE: [usize; 10] = [1, 2, 3, 10, 11, 19, 0, 9, 18, 27];
        let mut kkidx = [[-1i32; 64]; 10];
        let mut idx = 0;
        // Najpierw wszystkie pary, w których drugi król nie stoi na przekątnej (dla króla na przekątnej:
        // tylko pod nią), potem pary z obydwoma królami na przekątnej (zweryfikowane na plikach).
        for diag_pairs in [false, true] {
            for (i, row) in kkidx.iter_mut().enumerate() {
                let s1 = INV_TRIANGLE[i];
                for (j, cell) in row.iter_mut().enumerate() {
                    let (r1, f1, r2, f2) = (s1 / 8, s1 % 8, j / 8, j % 8);
                    if r1.abs_diff(r2) <= 1 && f1.abs_diff(f2) <= 1 {
                        continue; // także s1 == j
                    }
                    let both_diag = i >= 6 && offdiag[j] == 0;
                    if both_diag != diag_pairs || (i >= 6 && offdiag[j] > 0) {
                        continue;
                    }
                    *cell = idx;
                    idx += 1;
                }
            }
        }
        debug_assert_eq!(idx, 462);
        let mut flap = [0u8; 64];
        let mut ptwist = [0u8; 64];
        for sq in 0..64usize {
            let (r, f) = (sq / 8, sq % 8);
            if (1..=6).contains(&r) {
                let fold = f.min(7 - f);
                flap[sq] = (fold * 6 + r - 1) as u8;
                ptwist[sq] = if f < 4 {
                    47 - 12 * f - 2 * (r - 1)
                } else {
                    46 - 12 * (7 - f) - 2 * (r - 1)
                } as u8;
            }
        }
        let mut pawnidx = [[0u64; 24]; 5];
        let mut pfactor = [[0u64; 4]; 5];
        for i in 0..5 {
            for file in 0..4 {
                let mut s = 0u64;
                for j in file * 6..file * 6 + 6 {
                    pawnidx[i][j] = s;
                    let sq = (j % 6 + 1) * 8 + j / 6;
                    s += if i == 0 {
                        1
                    } else {
                        binomial[i - 1][ptwist[sq] as usize]
                    };
                }
                pfactor[i][file] = s;
            }
        }
        Indices {
            binomial,
            kkidx,
            triangle,
            lower,
            offdiag,
            flap,
            ptwist,
            pawnidx,
            pfactor,
        }
    })
}

fn flipdiag(sq: u8) -> u8 {
    (sq >> 3) | ((sq & 7) << 3)
}

fn subfactor(k: u64, n: u64) -> u64 {
    let (mut f, mut l) = (n, 1u64);
    for i in 1..k {
        f *= n - i;
        l *= i + 1;
    }
    f / l
}

// ---------- struktury tablicy ----------

#[derive(Default, Clone, Debug)]
struct Pairs {
    constant: bool,
    min_len: u8,
    idx_bits: u32,
    block_size: u32,
    /// `offset[l - min_len]`
    offset: Vec<u16>,
    /// `base[l - min_len]`
    base: Vec<u64>,
    sym_len: Vec<u8>,
    sym_pat: usize,
    index_table: usize,
    size_table: usize,
    data: usize,
}

#[derive(Default, Clone, Debug)]
struct EncInfo {
    pairs: Pairs,
    factor: [u64; MAX_PIECES],
    pieces: [u8; MAX_PIECES],
    norm: [u8; MAX_PIECES],
}

#[derive(Debug)]
struct FileData {
    /// Początek pliku (co najmniej cały nagłówek); dalsze bajty czytane z `file` na żądanie.
    prefix: Vec<u8>,
    file: File,
    len: usize,
    /// `[strona * liczba_tablic + t]`
    ei: Vec<EncInfo>,
    dtz_flags: Vec<u8>,
    /// `[t][wdl_class]` = bezwzględne przesunięcie w pliku
    map_idx: Vec<[usize; 4]>,
}

#[derive(Debug)]
struct Table {
    num: usize,
    key: u64,
    symmetric: bool,
    kk_enc: bool,
    has_pawns: bool,
    pawns: [u8; 2],
    wdl: OnceLock<Option<FileData>>,
    dtz: OnceLock<Option<FileData>>,
    name: String,
}

fn rd16(b: &[u8], p: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(p..p + 2)?.try_into().ok()?))
}
fn rd32(b: &[u8], p: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(p..p + 4)?.try_into().ok()?))
}
fn rd_be32(b: &[u8], p: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(p..p + 4)?.try_into().ok()?))
}
fn rd_be64(b: &[u8], p: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(p..p + 8)?.try_into().ok()?))
}

/// Czyta dokładnie `buf.len()` bajtów od pozycji `off` (bez przesuwania kursora pliku, więc
/// wiele wątków może czytać ten sam plik naraz).
fn read_at(file: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
}

impl FileData {
    /// Bajty `[pos, pos + buf.len())`: z początku pliku w pamięci albo z dysku.
    fn read(&self, pos: usize, buf: &mut [u8]) -> Option<()> {
        let end = pos.checked_add(buf.len())?;
        if let Some(src) = self.prefix.get(pos..end) {
            buf.copy_from_slice(src);
            return Some(());
        }
        if end > self.len {
            return None;
        }
        read_at(&self.file, buf, pos as u64).ok()
    }

    fn u8_at(&self, pos: usize) -> Option<u8> {
        let mut b = [0u8; 1];
        self.read(pos, &mut b)?;
        Some(b[0])
    }

    fn u16_at(&self, pos: usize) -> Option<u16> {
        let mut b = [0u8; 2];
        self.read(pos, &mut b)?;
        Some(u16::from_le_bytes(b))
    }
}

/// Czyta nagłówek kodowania (kolejność figur i współczynniki) i zwraca liczbę indeksów.
fn init_enc_info(
    ei: &mut EncInfo,
    t: &TableShape,
    tb: &[u8],
    shift: u32,
    file: usize,
    enc: Enc,
) -> Option<u64> {
    let more_pawns = enc != Enc::Piece && t.pawns[1] > 0;
    for i in 0..t.num {
        let b = *tb.get(i + 1 + more_pawns as usize)?;
        ei.pieces[i] = (b >> shift) & 0x0f;
        ei.norm[i] = 0;
    }
    let order = (tb.first()? >> shift) & 0x0f;
    let order2 = if more_pawns {
        (tb.get(1)? >> shift) & 0x0f
    } else {
        0x0f
    };
    let mut k = match enc {
        Enc::Piece => {
            if t.kk_enc {
                2
            } else {
                3
            }
        }
        _ => t.pawns[0] as usize,
    };
    ei.norm[0] = k as u8;
    if more_pawns {
        ei.norm[k] = t.pawns[1];
        k += ei.norm[k] as usize;
    }
    let mut i = k;
    while i < t.num {
        let mut j = i;
        while j < t.num && ei.pieces[j] == ei.pieces[i] {
            ei.norm[i] += 1;
            j += 1;
        }
        i += ei.norm[i] as usize;
    }
    let ix = indices();
    let mut n = 64 - k as u64;
    let mut f = 1u64;
    let mut i = 0u8;
    while k < t.num || i == order || i == order2 {
        if i == order {
            ei.factor[0] = f;
            f *= match enc {
                Enc::Piece => {
                    if t.kk_enc {
                        462
                    } else {
                        31332
                    }
                }
                Enc::File => pawn::pfactor(ei.norm[0] as usize, file)?,
                Enc::Rank => pawn::rfactor(ei.norm[0] as usize, file)?,
            };
        } else if i == order2 {
            ei.factor[ei.norm[0] as usize] = f;
            f *= subfactor(ei.norm[ei.norm[0] as usize] as u64, 48 - ei.norm[0] as u64);
        } else {
            if k >= t.num {
                return None;
            }
            ei.factor[k] = f;
            f *= subfactor(ei.norm[k] as u64, n);
            n -= ei.norm[k] as u64;
            k += ei.norm[k] as usize;
        }
        i += 1;
        if i > 20 {
            return None;
        }
    }
    let _ = ix;
    Some(f)
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Enc {
    Piece,
    File,
    Rank,
}

struct TableShape {
    num: usize,
    kk_enc: bool,
    has_pawns: bool,
    pawns: [u8; 2],
}

/// Zwraca (pary, rozmiary index/size/data, flagi) i przesuwa `pos` za nagłówek.
fn setup_pairs(
    b: &[u8],
    pos: &mut usize,
    tb_size: u64,
    is_wdl: bool,
) -> Option<(Pairs, [usize; 3], u8)> {
    let p = *pos;
    let flags = *b.get(p)?;
    if flags & 0x80 != 0 {
        let min_len = if is_wdl { *b.get(p + 1)? } else { 0 };
        *pos = p + 2;
        return Some((
            Pairs {
                constant: true,
                min_len,
                ..Default::default()
            },
            [0, 0, 0],
            flags,
        ));
    }
    let block_size = *b.get(p + 1)? as u32;
    let idx_bits = *b.get(p + 2)? as u32;
    let real_blocks = rd32(b, p + 4)? as usize;
    let num_blocks = real_blocks + *b.get(p + 3)? as usize;
    let max_len = *b.get(p + 8)? as usize;
    let min_len = *b.get(p + 9)? as usize;
    // Uszkodzony plik nie może wywołać przesunięć poza zakres (panika zabiłaby proces).
    if min_len == 0
        || max_len < min_len
        || max_len > 63
        || !(1..=40).contains(&idx_bits)
        || block_size > 30
    {
        return None;
    }
    let h = max_len - min_len + 1;
    let num_syms = rd16(b, p + 10 + 2 * h)? as usize;
    let mut offset = Vec::with_capacity(h);
    for i in 0..h {
        offset.push(rd16(b, p + 10 + 2 * i)?);
    }
    let sym_pat = p + 12 + 2 * h;
    b.get(sym_pat..sym_pat + 3 * num_syms)?;
    *pos = p + 12 + 2 * h + 3 * num_syms + (num_syms & 1);

    let num_indices = (tb_size + (1u64 << idx_bits) - 1) >> idx_bits;
    let sizes = [
        6 * num_indices as usize,
        2 * num_blocks,
        (1usize << block_size) * real_blocks,
    ];

    // Długości symboli (rekurencyjnie, z pamięcią).
    let mut sym_len = vec![0u8; num_syms];
    let mut done = vec![false; num_syms];
    fn calc(
        b: &[u8],
        pat: usize,
        s: usize,
        len: &mut [u8],
        done: &mut [bool],
        depth: u32,
    ) -> Option<()> {
        if done[s] {
            return Some(());
        }
        if depth > 64 {
            return None;
        }
        let w = b.get(pat + 3 * s..pat + 3 * s + 3)?;
        let s2 = ((w[2] as usize) << 4) | (w[1] as usize >> 4);
        if s2 == 0x0fff {
            len[s] = 0;
        } else {
            let s1 = (((w[1] & 0xf) as usize) << 8) | w[0] as usize;
            if s1 >= len.len() || s2 >= len.len() {
                return None;
            }
            calc(b, pat, s1, len, done, depth + 1)?;
            calc(b, pat, s2, len, done, depth + 1)?;
            len[s] = len[s1].wrapping_add(len[s2]).wrapping_add(1);
        }
        done[s] = true;
        Some(())
    }
    for s in 0..num_syms {
        calc(b, sym_pat, s, &mut sym_len, &mut done, 0)?;
    }

    let mut base = vec![0u64; h];
    for i in (0..h.saturating_sub(1)).rev() {
        base[i] = base[i + 1]
            .checked_add(offset[i] as u64)?
            .checked_sub(offset[i + 1] as u64)?
            / 2;
    }
    for (i, v) in base.iter_mut().enumerate() {
        *v <<= 64 - (min_len + i);
    }
    Some((
        Pairs {
            constant: false,
            min_len: min_len as u8,
            idx_bits,
            block_size,
            offset,
            base,
            sym_len,
            sym_pat,
            ..Default::default()
        },
        sizes,
        flags,
    ))
}

/// Otwiera plik tablicy i czyta jego nagłówek. Pozostała część pliku zostaje na dysku.
fn load_file(
    shape: &TableShape,
    path: &PathBuf,
    is_wdl: bool,
    symmetric: bool,
) -> Option<FileData> {
    let _ = symmetric;
    let file = File::open(path).ok()?;
    let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    let mut want = PREFIX.min(len);
    loop {
        let mut prefix = vec![0u8; want];
        read_at(&file, &mut prefix, 0).ok()?;
        if let Some((ei, dtz_flags, map_idx)) = parse_header(shape, &prefix, len, is_wdl) {
            return Some(FileData {
                prefix,
                file,
                len,
                ei,
                dtz_flags,
                map_idx,
            });
        }
        // Nagłówek się nie zmieścił (albo plik jest uszkodzony): więcej, ale z górną granicą.
        let limit = MAX_HEADER.min(len);
        if want >= limit {
            return None;
        }
        want = (want * 4).min(limit);
    }
}

type Header = (Vec<EncInfo>, Vec<u8>, Vec<[usize; 4]>);

/// Rozbiór nagłówka z początku pliku `bytes` (cały plik ma `len` bajtów). `None`, gdy nagłówek
/// wychodzi poza `bytes` albo jest niespójny.
fn parse_header(shape: &TableShape, bytes: &[u8], len: usize, is_wdl: bool) -> Option<Header> {
    if bytes.get(0..4)? != if is_wdl { &WDL_MAGIC } else { &DTZ_MAGIC } {
        return None;
    }
    let split = is_wdl && (bytes.get(4)? & 1) != 0;
    if (bytes.get(4)? & 2 != 0) != shape.has_pawns {
        return None;
    }
    let enc = if !shape.has_pawns {
        Enc::Piece
    } else if is_wdl {
        Enc::File
    } else {
        Enc::Rank
    };
    let num_tables = if !shape.has_pawns {
        1
    } else if is_wdl {
        4
    } else {
        6
    };
    let sides = if split { 2 } else { 1 };
    let mut ei = vec![EncInfo::default(); num_tables * sides];
    let mut tb_size = vec![0u64; num_tables * sides];
    let mut pos = 5usize;
    for t in 0..num_tables {
        tb_size[t] = init_enc_info(&mut ei[t], shape, bytes.get(pos..)?, 0, t, enc)?;
        if split {
            tb_size[num_tables + t] =
                init_enc_info(&mut ei[num_tables + t], shape, bytes.get(pos..)?, 4, t, enc)?;
        }
        pos += shape.num + 1 + (shape.has_pawns && shape.pawns[1] > 0) as usize;
    }
    pos += pos & 1;

    let mut sizes = vec![[0usize; 3]; num_tables * sides];
    let mut dtz_flags = vec![0u8; num_tables];
    for t in 0..num_tables {
        let (p, s, flags) = setup_pairs(bytes, &mut pos, tb_size[t], is_wdl)?;
        ei[t].pairs = p;
        sizes[t] = s;
        if !is_wdl {
            dtz_flags[t] = flags;
        }
        if split {
            let (p, s, _) = setup_pairs(bytes, &mut pos, tb_size[num_tables + t], is_wdl)?;
            ei[num_tables + t].pairs = p;
            sizes[num_tables + t] = s;
        }
    }

    let mut map_idx = vec![[0usize; 4]; num_tables];
    if !is_wdl {
        for t in 0..num_tables {
            let flags = dtz_flags[t];
            if flags & 2 != 0 {
                if flags & 16 == 0 {
                    for slot in map_idx[t].iter_mut() {
                        *slot = pos + 1;
                        pos += 1 + *bytes.get(pos)? as usize;
                    }
                } else {
                    pos += pos & 1;
                    for slot in map_idx[t].iter_mut() {
                        *slot = pos + 2;
                        pos += 2 + 2 * rd16(bytes, pos)? as usize;
                    }
                }
            }
        }
        pos += pos & 1;
    }

    for t in 0..num_tables {
        for s in 0..sides {
            let i = s * num_tables + t;
            ei[i].pairs.index_table = pos;
            pos += sizes[i][0];
        }
    }
    for t in 0..num_tables {
        for s in 0..sides {
            let i = s * num_tables + t;
            ei[i].pairs.size_table = pos;
            pos += sizes[i][1];
        }
    }
    for t in 0..num_tables {
        for s in 0..sides {
            let i = s * num_tables + t;
            pos = (pos + 0x3f) & !0x3f;
            ei[i].pairs.data = pos;
            pos += sizes[i][2];
        }
    }
    if pos > len + 0x3f {
        return None;
    }
    Some((ei, dtz_flags, map_idx))
}

// ---------- kodowanie pozycji ----------

fn encode_piece(ei: &EncInfo, t: &TableShape, p: &mut [u8; MAX_PIECES]) -> u64 {
    let ix = indices();
    let n = t.num;
    if p[0] & 0x04 != 0 {
        for v in p.iter_mut().take(n) {
            *v ^= 0x07;
        }
    }
    if p[0] & 0x20 != 0 {
        for v in p.iter_mut().take(n) {
            *v ^= 0x38;
        }
    }
    if let Some(i) = (0..n).find(|&i| ix.offdiag[p[i] as usize] != 0)
        && ix.offdiag[p[i] as usize] > 0
    {
        for v in p.iter_mut().take(n) {
            *v = flipdiag(*v);
        }
    }
    let (mut idx, mut i);
    if t.kk_enc {
        idx = ix.kkidx[ix.triangle[p[0] as usize] as usize][p[1] as usize] as u64;
        i = 2;
    } else {
        let adj1 = (p[1] > p[0]) as u64;
        let adj2 = (p[2] > p[0]) as u64 + (p[2] > p[1]) as u64;
        let (p0, p1, p2) = (p[0] as usize, p[1] as usize, p[2] as u64);
        if ix.offdiag[p0] != 0 {
            idx = (ix.triangle[p0] as u64 * 63 + (p1 as u64 - adj1)) * 62 + p2 - adj2;
        } else if ix.offdiag[p1] != 0 {
            idx = (6 * 63 + (ix.lower[p0] as u64 - 28) * 28 + ix.lower[p1] as u64) * 62 + p2 - adj2;
        } else if ix.offdiag[p[2] as usize] != 0 {
            idx = 6 * 63 * 62
                + 4 * 28 * 62
                + ((ix.lower[p0] as u64 - 28) * 7 + (ix.lower[p1] as u64 - 28 - adj1)) * 28
                + ix.lower[p[2] as usize] as u64;
        } else {
            idx = 6 * 63 * 62
                + 4 * 28 * 62
                + 4 * 7 * 28
                + ((ix.lower[p0] as u64 - 28) * 7 + (ix.lower[p1] as u64 - 28 - adj1)) * 6
                + (ix.lower[p[2] as usize] as u64 - 28 - adj2);
        }
        i = 3;
    }
    idx *= ei.factor[0];
    while i < n {
        let t = ei.norm[i] as usize;
        p[i..i + t].sort_unstable();
        let mut s = 0u64;
        for m in i..i + t {
            let pm = p[m];
            let j = p[..i].iter().filter(|&&q| pm > q).count();
            s += ix.binomial[m - i][pm as usize - j];
        }
        idx += s * ei.factor[i];
        i += t;
    }
    idx
}

/// Dekompresja pary symboli: wartość dla indeksu `idx`. Z dysku czyta wpis indeksu, rozmiary
/// bloków i jeden blok danych.
fn decompress(fd: &FileData, d: &Pairs, idx: u64) -> Option<u8> {
    if d.constant {
        return Some(d.min_len);
    }
    let main_idx = usize::try_from(idx >> d.idx_bits).ok()?;
    let mut lit = (idx & ((1u64 << d.idx_bits) - 1)) as i64 - (1i64 << (d.idx_bits - 1));
    let mut entry = [0u8; 6];
    fd.read(
        d.index_table.checked_add(main_idx.checked_mul(6)?)?,
        &mut entry,
    )?;
    let mut block = rd32(&entry, 0)? as i64;
    lit += rd16(&entry, 4)? as i64;
    let size = |blk: i64| -> Option<i64> {
        let blk = usize::try_from(blk).ok()?;
        Some(fd.u16_at(d.size_table.checked_add(blk.checked_mul(2)?)?)? as i64)
    };
    if lit < 0 {
        loop {
            block -= 1;
            if block < 0 {
                return None;
            }
            lit += size(block)? + 1;
            if lit >= 0 {
                break;
            }
        }
    } else {
        while lit > size(block)? {
            lit -= size(block)? + 1;
            block += 1;
        }
    }
    // Blok danych plus zapas: dekoder czyta słowami i może sięgnąć kilka bajtów za blok
    // (w implementacji wzorcowej to następny blok w pamięci). Za końcem pliku zera.
    let start = d
        .data
        .checked_add((block as usize).checked_shl(d.block_size)?)?;
    let mut b = vec![0u8; (1usize << d.block_size) + 8];
    let avail = b.len().min(fd.len.checked_sub(start)?);
    fd.read(start, &mut b[..avail])?;
    let b = &b[..];
    let mut ptr = 0usize;
    let m = d.min_len as usize;
    let mut code = rd_be64(b, ptr)?;
    ptr += 8;
    let mut bitcnt = 0u32;
    let mut sym;
    loop {
        let mut l = m;
        while code < *d.base.get(l - m)? {
            l += 1;
        }
        let li = l - m;
        sym = *d.offset.get(li)? as usize + ((code - d.base[li]) >> (64 - l)) as usize;
        let len = *d.sym_len.get(sym)? as i64 + 1;
        if lit < len {
            break;
        }
        lit -= len;
        code <<= l;
        bitcnt += l as u32;
        if bitcnt >= 32 {
            bitcnt -= 32;
            code |= (rd_be32(b, ptr)? as u64) << bitcnt;
            ptr += 4;
        }
    }
    while *d.sym_len.get(sym)? != 0 {
        let w = fd
            .prefix
            .get(d.sym_pat + 3 * sym..d.sym_pat + 3 * sym + 3)?;
        let s1 = (((w[1] & 0xf) as usize) << 8) | w[0] as usize;
        let l1 = *d.sym_len.get(s1)? as i64 + 1;
        if lit < l1 {
            sym = s1;
        } else {
            lit -= l1;
            sym = ((w[2] as usize) << 4) | (w[1] as usize >> 4);
        }
    }
    fd.prefix.get(d.sym_pat + 3 * sym).copied()
}

mod pawn {
    use super::indices;

    /// Liczba układów `n` wiodących pionów dla pliku `t` (kodowanie plikowe, tablice WDL).
    pub fn pfactor(n: usize, t: usize) -> Option<u64> {
        (1..=5)
            .contains(&n)
            .then(|| indices().pfactor[n - 1][t.min(3)])
    }
    /// Kodowanie rzędowe (tablice DTZ z pionami) nie jest zaimplementowane.
    pub fn rfactor(_n: usize, _t: usize) -> Option<u64> {
        None
    }
}

/// Wybiera wiodący pion (najmniejszy `flap`) na pozycję 0 i zwraca plik tablicy (0..=3).
#[allow(clippy::needless_range_loop)]
fn pawn_file(p: &mut [u8], leading: usize) -> usize {
    let ix = indices();
    for i in 1..leading {
        if ix.flap[p[0] as usize] > ix.flap[p[i] as usize] {
            p.swap(0, i);
        }
    }
    [0, 1, 2, 3, 3, 2, 1, 0][(p[0] & 7) as usize]
}

/// Indeks pozycji w tablicy z pionami (kodowanie plikowe).
#[allow(clippy::needless_range_loop)]
fn encode_pawn_f(ei: &EncInfo, t: &TableShape, p: &mut [u8; MAX_PIECES]) -> u64 {
    let ix = indices();
    let n = t.num;
    let lead = ei.norm[0] as usize;
    if p[0] & 0x04 != 0 {
        for v in p.iter_mut().take(n) {
            *v ^= 0x07;
        }
    }
    // Pozostałe wiodące piony: malejąco wg `ptwist`.
    p[1..lead].sort_unstable_by(|a, b| ix.ptwist[*b as usize].cmp(&ix.ptwist[*a as usize]));
    let mut idx = ix.pawnidx[lead - 1][ix.flap[p[0] as usize] as usize];
    for i in 1..lead {
        idx += ix.binomial[lead - i - 1][ix.ptwist[p[i] as usize] as usize];
    }
    idx *= ei.factor[0];
    let mut i = lead;
    if ei.norm[lead] > 0 && t.pawns[1] > 0 {
        let t2 = ei.norm[lead] as usize;
        p[i..i + t2].sort_unstable();
        let mut s = 0u64;
        for m in i..i + t2 {
            let pm = p[m];
            let j = p[..i].iter().filter(|&&q| pm > q).count();
            s += ix.binomial[m - i][pm as usize - j - 8];
        }
        idx += s * ei.factor[lead];
        i += t2;
    }
    while i < n {
        let t = ei.norm[i] as usize;
        p[i..i + t].sort_unstable();
        let mut s = 0u64;
        for m in i..i + t {
            let pm = p[m];
            let j = p[..i].iter().filter(|&&q| pm > q).count();
            s += ix.binomial[m - i][pm as usize - j];
        }
        idx += s * ei.factor[i];
        i += t;
    }
    idx
}

/// Zdejmuje najniższe pole z bitboardu.
#[inline]
fn pop_lsb(bb: &mut Bitboard) -> u8 {
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    sq
}

// ---------- publiczne API ----------

pub struct Tablebase {
    dirs: Vec<PathBuf>,
    /// Tabele znalezione przy otwarciu, według materiału ([`material_key`]). Po zbudowaniu
    /// mapa się nie zmienia, więc wątki czytają ją bez blokad; pliki wczytywane są leniwie.
    tables: HashMap<u64, Table>,
    max_pieces: usize,
}

impl std::fmt::Debug for Tablebase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tablebase {{ max_pieces: {} }}", self.max_pieces)
    }
}

const WDL_TO_MAP: [usize; 5] = [1, 3, 0, 2, 0];
const PA_FLAGS: [u8; 5] = [8, 0, 0, 0, 4];

type Counts = [[u8; 6]; 2];

fn counts_of(pos: &Position) -> Counts {
    let mut c = [[0u8; 6]; 2];
    for color in Color::ALL {
        for kind in PieceType::ALL {
            c[color.idx()][kind.idx()] = pos.pieces_ct(color, kind).count_ones() as u8;
        }
    }
    c
}

fn table_name(c: &Counts) -> String {
    let mut s = String::new();
    for (i, side) in c.iter().enumerate() {
        if i == 1 {
            s.push('v');
        }
        for (kind, ch) in [
            (PieceType::King, 'K'),
            (PieceType::Queen, 'Q'),
            (PieceType::Rook, 'R'),
            (PieceType::Bishop, 'B'),
            (PieceType::Knight, 'N'),
            (PieceType::Pawn, 'P'),
        ] {
            for _ in 0..side[kind.idx()] {
                s.push(ch);
            }
        }
    }
    s
}

/// Dokładny (bez kolizji) klucz materiału: 4 bity na każdą z 12 liczności.
fn material_key(c: &Counts) -> u64 {
    c.iter()
        .flatten()
        .fold(0, |key, &n| (key << 4) | u64::from(n.min(15)))
}

/// Liczności z nazwy pliku (np. `KRPvKR`); `None` dla nazw w innym zapisie niż kanoniczny.
fn counts_from_name(name: &str) -> Option<Counts> {
    let mut c = [[0u8; 6]; 2];
    let mut side = 0;
    for ch in name.chars() {
        if ch == 'v' {
            side = 1;
            continue;
        }
        let kind = match ch {
            'K' => PieceType::King,
            'Q' => PieceType::Queen,
            'R' => PieceType::Rook,
            'B' => PieceType::Bishop,
            'N' => PieceType::Knight,
            'P' => PieceType::Pawn,
            _ => return None,
        };
        c[side][kind.idx()] = c[side][kind.idx()].checked_add(1)?;
    }
    (table_name(&c) == name).then_some(c)
}

fn new_table(counts: &Counts, name: String) -> Table {
    let (w, b) = (counts[0][0], counts[1][0]);
    let has_pawns = w + b > 0;
    let num: usize = counts.iter().flatten().map(|&x| x as usize).sum();
    let unique = counts.iter().flatten().filter(|&&x| x == 1).count();
    // Wiodąca jest strona z mniejszą (niezerową) liczbą pionów; przy jednej stronie ta z pionami.
    let white_leads = b == 0 || (w > 0 && b > w);
    let pawns = match (has_pawns, white_leads) {
        (false, _) => [0, 0],
        (true, true) => [w, b],
        (true, false) => [b, w],
    };
    Table {
        num,
        key: key_of(counts),
        symmetric: counts[0] == counts[1],
        kk_enc: unique == 2,
        has_pawns,
        pawns,
        wdl: OnceLock::new(),
        dtz: OnceLock::new(),
        name,
    }
}

fn key_of(c: &Counts) -> u64 {
    let mut k = 0u64;
    for (side, row) in c.iter().enumerate() {
        for (kind, &n) in row.iter().enumerate() {
            k = k
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((n as u64 + 1) * (1 + kind as u64 * 7 + side as u64 * 61));
        }
    }
    k
}

impl Tablebase {
    /// `path`: katalogi oddzielone `:` (jak w opcji `SyzygyPath`). Zwraca `None`, gdy nie ma
    /// żadnych tablic.
    pub fn open(path: &str) -> Option<Tablebase> {
        let dirs: Vec<PathBuf> = path
            .split(':')
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .collect();
        let mut max_pieces = 0;
        let mut tables = HashMap::new();
        for d in &dirs {
            let Ok(rd) = fs::read_dir(d) else { continue };
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if let Some(stem) = name.strip_suffix(".rtbw") {
                    let n = stem.chars().filter(|&c| c != 'v').count();
                    max_pieces = max_pieces.max(n);
                    if let Some(counts) = counts_from_name(stem)
                        && e.path().is_file()
                    {
                        tables
                            .entry(material_key(&counts))
                            .or_insert_with(|| new_table(&counts, stem.to_string()));
                    }
                }
            }
        }
        (max_pieces > 0).then_some(Tablebase {
            dirs,
            tables,
            max_pieces,
        })
    }

    /// Największa liczba figur (z królami), dla której są pliki WDL.
    pub fn max_pieces(&self) -> usize {
        self.max_pieces
    }

    fn find(&self, name: &str, ext: &str) -> Option<PathBuf> {
        self.dirs
            .iter()
            .map(|d| d.join(format!("{name}.{ext}")))
            .find(|p| p.is_file())
    }

    /// Tabela dla materiału: wprost albo z zamienionymi kolorami (`true`).
    fn table(&self, c: &Counts) -> Option<(&Table, bool)> {
        if let Some(t) = self.tables.get(&material_key(c)) {
            return Some((t, false));
        }
        let mirrored = [c[1], c[0]];
        let t = self.tables.get(&material_key(&mirrored))?;
        Some((t, true))
    }

    fn file_data<'a>(&self, t: &'a Table, is_wdl: bool) -> Option<&'a FileData> {
        let cell = if is_wdl { &t.wdl } else { &t.dtz };
        cell.get_or_init(|| {
            let path = self.find(&t.name, if is_wdl { "rtbw" } else { "rtbz" })?;
            let shape = TableShape {
                num: t.num,
                kk_enc: t.kk_enc,
                has_pawns: t.has_pawns,
                pawns: t.pawns,
            };
            load_file(&shape, &path, is_wdl, t.symmetric)
        })
        .as_ref()
    }

    /// Wartość z tablicy (bez przeszukiwania bić). `wdl` jest potrzebne tylko dla DTZ.
    /// `Err(())`: tablicy nie ma lub nie zawiera tej strony (DTZ).
    fn probe_table(&self, pos: &Position, is_wdl: bool, wdl: i32) -> Result<i32, ()> {
        let counts = counts_of(pos);
        if counts.iter().flatten().map(|&x| x as usize).sum::<usize>() > self.max_pieces.max(2) {
            return Err(());
        }
        let (t, swapped) = self.table(&counts).ok_or(())?;
        let _ = swapped;
        if t.has_pawns && !is_wdl {
            return Err(()); // DTZ z pionami (kodowanie rzędowe) nie jest zaimplementowane
        }
        let fd = self.file_data(t, is_wdl).ok_or(())?;
        let white = pos.side_to_move() == Color::White;
        let (cmirror, mirror, bside) = if !t.symmetric {
            if key_of(&counts) != t.key {
                (8u8, 0x38u8, white as usize)
            } else {
                (0, 0, !white as usize)
            }
        } else {
            (if white { 0 } else { 8 }, if white { 0 } else { 0x38 }, 0)
        };
        let shape = TableShape {
            num: t.num,
            kk_enc: t.kk_enc,
            has_pawns: t.has_pawns,
            pawns: t.pawns,
        };
        let num_tables = if t.has_pawns { 4 } else { 1 };
        let sides = fd.ei.len() / num_tables;
        let side_off = if is_wdl && sides == 2 {
            bside * num_tables
        } else {
            0
        };
        let mut ei = &fd.ei[side_off];
        if !is_wdl {
            let flags = fd.dtz_flags[0];
            if (flags & 1) as usize != bside && !t.symmetric {
                return Err(());
            }
        }
        let piece_of = |code: u8| -> (Color, PieceType) {
            let color = if ((code ^ cmirror) >> 3) == 0 {
                Color::White
            } else {
                Color::Black
            };
            let kind = match code & 7 {
                1 => PieceType::Pawn,
                2 => PieceType::Knight,
                3 => PieceType::Bishop,
                4 => PieceType::Rook,
                5 => PieceType::Queen,
                _ => PieceType::King,
            };
            (color, kind)
        };
        let mut p = [0u8; MAX_PIECES];
        let mut i = 0;
        if t.has_pawns {
            // Najpierw wiodące piony: z nich wynika plik (a-d), czyli właściwa tablica.
            let lead = ei.norm[0] as usize;
            let (color, kind) = piece_of(ei.pieces[0]);
            let mut bb: Bitboard = pos.pieces_ct(color, kind);
            while bb != 0 && i < lead {
                p[i] = pop_lsb(&mut bb) ^ mirror;
                i += 1;
            }
            if i != lead {
                return Err(());
            }
            let file = pawn_file(&mut p, lead);
            ei = &fd.ei[side_off + file];
        }
        while i < t.num {
            let (color, kind) = piece_of(ei.pieces[i]);
            let mut bb: Bitboard = pos.pieces_ct(color, kind);
            if bb == 0 {
                return Err(());
            }
            while bb != 0 {
                if i >= t.num {
                    return Err(());
                }
                p[i] = pop_lsb(&mut bb) ^ mirror;
                i += 1;
            }
        }
        let idx = if t.has_pawns {
            encode_pawn_f(ei, &shape, &mut p)
        } else {
            encode_piece(ei, &shape, &mut p)
        };
        let mut res = decompress(fd, &ei.pairs, idx).ok_or(())? as i32;
        if is_wdl {
            return Ok(res - 2);
        }
        let flags = fd.dtz_flags[0];
        if flags & 2 != 0 {
            let slot = fd.map_idx[0][WDL_TO_MAP[(wdl + 2) as usize]];
            res = if flags & 16 == 0 {
                fd.u8_at(slot + res as usize).ok_or(())? as i32
            } else {
                fd.u16_at(slot + 2 * res as usize).ok_or(())? as i32
            };
        }
        if flags & PA_FLAGS[(wdl + 2) as usize] == 0 || wdl & 1 != 0 {
            res *= 2;
        }
        Ok(res)
    }

    fn usable(&self, pos: &Position) -> bool {
        pos.castling_rights() == 0 && pos.occupied().count_ones() as usize <= self.max_pieces
    }

    /// Przeszukanie bić nad tablicą WDL (alfa-beta), zwraca (wartość, czy bicie daje wygraną).
    fn probe_ab(&self, pos: &mut Position, mut alpha: i32, beta: i32) -> Option<(i32, bool)> {
        let list = generate_legal(pos);
        for &m in list.iter() {
            let capture = m.kind() == MoveKind::EnPassant
                || (m.kind() != MoveKind::Castling && pos.piece_on(m.to()).is_some());
            if !capture {
                continue;
            }
            pos.do_move(m);
            let r = self.probe_ab(pos, -beta, -alpha);
            pos.undo_move(m);
            let (v, _) = r?;
            let v = -v;
            if v > alpha {
                if v >= beta {
                    return Some((v, true));
                }
                alpha = v;
            }
        }
        let v = if pos.occupied().count_ones() == 2 {
            0 // sam król przeciw samemu królowi
        } else {
            self.probe_table(pos, true, 0).ok()?
        };
        if alpha >= v {
            Some((alpha, alpha > 0))
        } else {
            Some((v, false))
        }
    }

    /// WDL pozycji (strona na ruchu): -2..=2. `None`, gdy brak tablicy lub pozycja nie nadaje się
    /// (roszada, za dużo figur).
    pub fn probe_wdl(&self, pos: &mut Position) -> Option<i32> {
        if !self.usable(pos) {
            return None;
        }
        self.probe_ab(pos, -2, 2).map(|(v, _)| v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_names_map_to_distinct_material_keys() {
        let names = [
            "KQvK", "KvKQ", "KRPvKR", "KRvKRP", "KPPPvK", "KBNvK", "KNNNNvKQ",
        ];
        let mut keys = std::collections::HashSet::new();
        for name in names {
            let c = counts_from_name(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(table_name(&c), name);
            assert!(keys.insert(material_key(&c)), "{name}");
        }
        for bad in ["KPRvK", "kqvk", "KXvK", "readme"] {
            assert!(counts_from_name(bad).is_none(), "{bad}");
        }
    }
}
