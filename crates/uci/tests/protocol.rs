//! Testy binarki przez stdin/stdout, tak jak używa jej GUI, fastchess i OpenBench.

use std::io::Write;
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_potatozero");

fn talk(input: &str) -> String {
    let mut child = Command::new(BIN)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn handshake_and_quit() {
    let out = talk("uci\nisready\nquit\n");
    assert!(out.contains("uciok"));
    assert!(out.trim_end().ends_with("readyok"));
}

#[test]
fn eof_without_quit_exits_cleanly() {
    let out = talk("isready\n");
    assert_eq!(out.trim(), "readyok");
}

#[test]
fn bench_from_command_line() {
    let out = Command::new(BIN).arg("bench").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let words: Vec<_> = text.split_whitespace().collect();
    assert_eq!(words.len(), 4, "{text}");
    assert_eq!((words[1], words[3]), ("nodes", "nps"));
}

#[test]
fn go_returns_legal_move() {
    let out = talk("position startpos moves e2e4\ngo depth 1\nquit\n");
    let mv = out
        .lines()
        .find_map(|l| l.strip_prefix("bestmove "))
        .expect("brak bestmove");
    let mut pos = chess::Position::startpos();
    pos.do_move(pos.parse_uci_move("e2e4").unwrap());
    assert!(pos.parse_uci_move(mv).is_some(), "nielegalny {mv}");
}
