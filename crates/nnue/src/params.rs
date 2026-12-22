//! Search parameters stored with a net: an optional section at the end of a PZNN file.
//!
//! Layout after the net payload: entries `[u8 name_len][name][i32 LE value]`, then
//! `u32 LE section_len` (entries only) and the magic `PZTP`. The names are UCI option
//! names (`T_RazorMul`, `PruneScale`, ...); the engine applies them when it loads the net,
//! unless the same option was set explicitly. Files without the section are unchanged,
//! and [`crate::Network::from_bytes`] ignores the section.

/// Magic at the very end of a file with a parameter section.
pub const PARAMS_MAGIC: &[u8; 4] = b"PZTP";

/// Parameters as (UCI option name, value) pairs.
pub type Params = Vec<(String, i32)>;

/// Splits a file into the net bytes and its parameters (empty without a section).
pub fn split(b: &[u8]) -> (&[u8], Params) {
    parse(b).unwrap_or((b, Vec::new()))
}

fn parse(b: &[u8]) -> Option<(&[u8], Params)> {
    let n = b.len();
    if n < 8 || &b[n - 4..] != PARAMS_MAGIC {
        return None;
    }
    let len = u32::from_le_bytes(b[n - 8..n - 4].try_into().ok()?) as usize;
    let start = (n - 8).checked_sub(len)?;
    let mut sec = &b[start..n - 8];
    let mut out = Vec::new();
    while !sec.is_empty() {
        let l = sec[0] as usize;
        if l == 0 || sec.len() < 1 + l + 4 {
            return None;
        }
        let name = std::str::from_utf8(&sec[1..1 + l]).ok()?.to_string();
        let v = i32::from_le_bytes(sec[1 + l..1 + l + 4].try_into().ok()?);
        out.push((name, v));
        sec = &sec[1 + l + 4..];
    }
    Some((&b[..start], out))
}

/// `net` (a PZNN file, with or without a section) with its section replaced by `params`
/// (none when empty).
pub fn with_params(net: &[u8], params: &[(String, i32)]) -> Result<Vec<u8>, String> {
    let (base, _) = split(net);
    let mut out = base.to_vec();
    if params.is_empty() {
        return Ok(out);
    }
    let mut sec = Vec::new();
    for (name, v) in params {
        let l = u8::try_from(name.len()).map_err(|_| format!("za długa nazwa {name}"))?;
        if l == 0 || !name.is_ascii() || name.contains(char::is_whitespace) {
            return Err(format!("zła nazwa parametru `{name}`"));
        }
        sec.push(l);
        sec.extend_from_slice(name.as_bytes());
        sec.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&sec);
    out.extend_from_slice(&(sec.len() as u32).to_le_bytes());
    out.extend_from_slice(PARAMS_MAGIC);
    Ok(out)
}

/// Parameters of the file at `path`.
pub fn load(path: &std::path::Path) -> Result<Params, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(split(&b).1)
}

/// Parameters of the embedded net (empty without one).
pub fn embedded() -> Params {
    crate::WBUDOWANA.map_or_else(Vec::new, |b| split(b).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_net_still_loads() {
        let net = crate::random_network_v3(32, 7).to_bytes();
        assert!(split(&net).1.is_empty());
        let p = vec![
            ("T_RazorMul".to_string(), 290),
            ("PruneScale".to_string(), -5),
        ];
        let f = with_params(&net, &p).unwrap();
        let (base, got) = split(&f);
        assert_eq!(base, &net[..]);
        assert_eq!(got, p);
        assert_eq!(
            crate::Network::from_bytes(&f).unwrap(),
            crate::Network::from_bytes(&net).unwrap()
        );
        // Replacing and clearing.
        let f2 = with_params(&f, &p[..1]).unwrap();
        assert_eq!(split(&f2).1, p[..1]);
        assert_eq!(with_params(&f2, &[]).unwrap(), net);
        assert!(with_params(&net, &[("a b".into(), 1)]).is_err());
        // A broken section is not a section.
        let mut bad = f.clone();
        let n = bad.len();
        bad[n - 8] = 0xFF;
        assert!(split(&bad).1.is_empty());
    }
}
