//! Generuje tablice „fancy magic” dla wież i gońców (`$OUT_DIR/magics.rs`).
//! Liczby magiczne szukane deterministycznym generatorem, więc wynik jest zawsze ten sam.

use std::fmt::Write as _;
use std::{env, fs, path::Path};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Atak promieniami z pola `sq` przy zajętości `occ` (pierwsza bierka na promieniu włącznie).
fn slide(sq: usize, occ: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let (f0, r0) = ((sq % 8) as i32, (sq / 8) as i32);
    let mut bb = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let s = 1u64 << (r * 8 + f);
            bb |= s;
            if occ & s != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    bb
}

/// Maska istotnej zajętości: promienie bez pól brzegowych.
fn relevant_mask(sq: usize, dirs: &[(i32, i32); 4]) -> u64 {
    let (f0, r0) = ((sq % 8) as i32, (sq / 8) as i32);
    let mut bb = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            bb |= 1u64 << (r * 8 + f);
            f += df;
            r += dr;
        }
    }
    bb
}

struct Entry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

/// Softwarowe `PEXT` (wykorzystywane przy kompilacji dla x86_64 z BMI2).
fn pext_sw(val: u64, mut mask: u64) -> usize {
    let mut res = 0u64;
    let mut bit = 1u64;
    while mask != 0 {
        let lsb = mask.isolate_lowest_one();
        if val & lsb != 0 {
            res |= bit;
        }
        mask ^= lsb;
        bit <<= 1;
    }
    res as usize
}

fn build(dirs: &[(i32, i32); 4], rng: &mut Rng, use_pext: bool) -> (Vec<Entry>, Vec<u64>) {
    let mut entries = Vec::with_capacity(64);
    let mut table = Vec::new();
    for sq in 0..64 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count_ones();
        let size = 1usize << bits;
        // Wszystkie podzbiory maski (Carry-Rippler) i odpowiadające ataki.
        let mut occs = Vec::with_capacity(size);
        let mut subset = 0u64;
        loop {
            occs.push((subset, slide(sq, subset, dirs)));
            subset = subset.wrapping_sub(mask) & mask;
            if subset == 0 {
                break;
            }
        }
        let offset = table.len();
        table.resize(offset + size, 0);
        if use_pext {
            for &(occ, att) in &occs {
                table[offset + pext_sw(occ, mask)] = att;
            }
            entries.push(Entry {
                mask,
                magic: 0,
                shift: 0,
                offset,
            });
            continue;
        }
        let shift = 64 - bits;
        let mut slots = vec![0u64; size];
        let mut used = vec![0u32; size];
        let mut epoch = 0u32;
        let magic = 'search: loop {
            let magic = rng.sparse();
            if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
                continue;
            }
            epoch += 1;
            for &(occ, att) in &occs {
                let idx = (occ.wrapping_mul(magic) >> shift) as usize;
                if used[idx] != epoch {
                    used[idx] = epoch;
                    slots[idx] = att;
                } else if slots[idx] != att {
                    continue 'search;
                }
            }
            break magic;
        };
        for &(occ, att) in &occs {
            table[offset + (occ.wrapping_mul(magic) >> shift) as usize] = att;
        }
        entries.push(Entry {
            mask,
            magic,
            shift,
            offset,
        });
    }
    (entries, table)
}

fn emit(out: &mut String, name: &str, entries: &[Entry], table: &[u64]) {
    writeln!(out, "pub(crate) static {name}_MAGICS: [Magic; 64] = [").unwrap();
    for e in entries {
        writeln!(
            out,
            "    Magic {{ mask: {:#018x}, magic: {:#018x}, shift: {}, offset: {} }},",
            e.mask, e.magic, e.shift, e.offset
        )
        .unwrap();
    }
    writeln!(out, "];").unwrap();
    writeln!(
        out,
        "pub(crate) static {name}_TABLE: [u64; {}] = [",
        table.len()
    )
    .unwrap();
    for chunk in table.chunks(8) {
        out.push_str("   ");
        for v in chunk {
            write!(out, " {v:#x},").unwrap();
        }
        out.push('\n');
    }
    writeln!(out, "];").unwrap();
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ARCH");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
    let use_pext = env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && env::var("CARGO_CFG_TARGET_FEATURE")
            .unwrap_or_default()
            .split(',')
            .any(|f| f == "bmi2");
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (rook, rook_table) = build(&ROOK_DIRS, &mut rng, use_pext);
    let (bishop, bishop_table) = build(&BISHOP_DIRS, &mut rng, use_pext);
    let mut out = String::new();
    out.push_str("// Wygenerowane przez build.rs — nie edytować.\n");
    emit(&mut out, "ROOK", &rook, &rook_table);
    emit(&mut out, "BISHOP", &bishop, &bishop_table);
    let path = Path::new(&env::var("OUT_DIR").unwrap()).join("magics.rs");
    fs::write(path, out).unwrap();
}
