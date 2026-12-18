PotatoZero: a UCI chess engine with an NNUE evaluation
=======================================================

Engine:   @WERSJA@ (release @TAG@, commit @COMMIT@)
Package:  @SYSTEM@, @WARIANT@ (@CPU@)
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
modern      for almost every computer from the last 10 years: CPUs with AVX2, i.e.
            Intel Core 4th generation (Haswell, 2013) and later, AMD Ryzen and later.
            About 8% faster.
compatible  for older 64-bit CPUs (about 2009 and later). Same engine, a bit slower.
If the modern build closes at once or reports an illegal instruction, use compatible.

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
