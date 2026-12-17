//! Wbudowanie sieci: `POTATOZERO_EVALFILE=<plik>` (ustawia `make EVALFILE=...`).
//! Bez zmiennej silnik nie ma wbudowanej sieci i używa oceny zastępczej
//! (albo sieci z opcji UCI `EvalFile`).

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=POTATOZERO_EVALFILE");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("wbudowana.rs");
    let code = match std::env::var("POTATOZERO_EVALFILE") {
        Ok(p) if !p.is_empty() => {
            let path = std::fs::canonicalize(&p)
                .unwrap_or_else(|e| panic!("POTATOZERO_EVALFILE={p}: {e}"));
            println!("cargo:rerun-if-changed={}", path.display());
            format!(
                "pub const WBUDOWANA: Option<&[u8]> = Some(include_bytes!({:?}));\n",
                path.display().to_string()
            )
        }
        _ => "pub const WBUDOWANA: Option<&[u8]> = None;\n".to_string(),
    };
    std::fs::write(out, code).expect("zapis wbudowana.rs");
}
