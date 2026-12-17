//! Perft: liczba liści drzewa legalnych ruchów (test generatora).

use crate::movegen::generate_legal;
use crate::position::Position;
use crate::types::Move;

/// Liczba węzłów na głębokości `depth` (liczenie zbiorcze na ostatnim poziomie).
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = generate_legal(pos);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for &m in moves.iter() {
        pos.do_move(m);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    nodes
}

/// Perft z rozbiciem na ruchy korzenia.
pub fn perft_divide(pos: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    let moves = generate_legal(pos);
    let mut out = Vec::with_capacity(moves.len());
    for &m in moves.iter() {
        pos.do_move(m);
        let n = if depth <= 1 { 1 } else { perft(pos, depth - 1) };
        pos.undo_move(m);
        out.push((m, n));
    }
    out
}
