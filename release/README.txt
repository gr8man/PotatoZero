PotatoZero: a UCI chess engine with an NNUE evaluation
=======================================================

Engine:   @WERSJA@ (release @TAG@, commit @COMMIT@)
Package:  @SYSTEM@, @CPU@
Net:      @SIEC@.nnue (built into the binary)
SHA-256:  @SHA@
Bench:    @BENCH@ nodes (`@EXE@ bench`)
Source:   https://github.com/gr8man/PotatoZero

Contents
--------
@EXE@        the engine; the net is built in, nothing else is needed
@SIEC@.nnue  the same net as a separate file (for the EvalFile option or other tools)
README.txt   this file

Which package
-------------
x86-64-v3  for CPUs with AVX2: Intel Haswell (2013) and later, AMD Zen and later.
           Faster (about 8% on bench).
x86-64-v2  for older 64-bit CPUs (SSE4.2 and POPCNT, about 2009 and later).
If the v3 binary stops at once or reports an illegal instruction, use v2.

Use
---
PotatoZero has no window of its own: it speaks the UCI protocol, so load it into a chess
GUI such as Cute Chess, Arena, BanksiaGUI or En Croissant (add a UCI engine and pick
@EXE@). On Linux the file must be executable: chmod +x @EXE@

From a terminal:
  @EXE@ bench          search a fixed set of positions, print "<nodes> nodes <nps> nps"
  @EXE@                then type UCI commands, e.g. "uci", "go depth 12", "quit"

UCI options
-----------
Hash           transposition table size in MB (default 16)
Clear Hash     empty the transposition table
Move Overhead  time kept in reserve per move, in ms, for GUI and network lag (default 10)
UCI_Chess960   play Chess960 / Fischer Random (default false)
EvalFile       path to another .nnue net; <embedded> = the built-in one
Threads        1 (the engine searches on one thread)

License
-------
GPL-3.0-or-later. The source code is at the address above.
