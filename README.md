# PotatoZero

A UCI chess engine written in Rust, with an NNUE evaluation.

## Download

Every release (engine `vX.Y.Z` or net `pzNNN`) has ready packages for Linux (`.tar.gz`)
and Windows (`.zip`), built by `.github/workflows/release.yml`: the engine with the net built
in, the net as a separate `.nnue` file and a `README.txt`. Take `modern` (CPUs with AVX2:
Intel 2013 and later, AMD Ryzen) on almost any recent computer, `compatible` on older ones.
See [Releases](https://github.com/gr8man/PotatoZero/releases).

## Build

```bash
scripts/zbuduj_silnik.sh      # downloads the net named in siec.txt (GitHub release), builds, runs bench
make EXE=potatozero EVALFILE=pz003.nnue   # or: build with a net you already have
```

The binary speaks UCI on standard input. `potatozero bench` prints the bench signature
(`<N> nodes <M> nps`); every commit message carries it as `Bench: N`. Without a net the
engine falls back to a hand-written evaluation.

| Crate | Role |
|---|---|
| `crates/chess` | board, move generation, FEN, perft |
| `crates/engine` | search, evaluation, TT, `bench` |
| `crates/nnue` | network format, accumulator, SIMD |
| `crates/uci` | the `potatozero` binary (UCI, `bench`, puzzle test) |

## Statistics

Once a day (at midnight) GitHub Actions (`.github/workflows/zadania.yml`) runs the latest
commit on `main` through 30,000 Lichess puzzles from `books/zadania.csv` at 50,000 nodes per
move and appends the result to the history on the `statystyki` branch (a commit that already
has a result is skipped). A node limit instead of a time limit makes the result reproducible
and independent of the machine. The rating is the engine's rating on the Lichess puzzle scale
(not game Elo): the R at which the expected number of solved puzzles equals the actual number.

![Puzzle test history](https://raw.githubusercontent.com/gr8man/PotatoZero/statystyki/zadania.svg)

Once a week GitHub Actions (`.github/workflows/rating.yml`) also measures Elo on the CCRL
Blitz scale: the latest commit plays 150 games at 60+0.6 against each of three anchor engines
with known CCRL Blitz ratings (Frozenight 6.0.0 = 3362, Stash 37.0 = 3419, Carp 3.0.1 = 3526,
list of 2026-12-12), the three matches running in parallel. Each match gives an estimate
(anchor rating + measured Elo difference); the chart shows their median. Hover a point for the
per-anchor results. The error of a single estimate is roughly ±40 Elo, so read the trend,
not single points.

![Elo history](https://raw.githubusercontent.com/gr8man/PotatoZero/statystyki/rating.svg)

![Latest run per anchor](https://raw.githubusercontent.com/gr8man/PotatoZero/statystyki/rating-ostatni.svg)

Wins, draws and losses of PotatoZero against each anchor, one bar per weekly run (score
under each bar), to see whether it gains on each engine:

![Results per anchor](https://raw.githubusercontent.com/gr8man/PotatoZero/statystyki/rating-mecze.svg)

## License

[GPL-3.0-or-later](LICENSE). The code may be used, modified and distributed, including
commercially, provided the source code of the modified version is released under the same license.

Parts taken from Stockfish or Halogen (GPL-3.0) must carry their source and copyright notice
in a comment. We do not copy code from Reckless (AGPL-3.0), because it would force AGPL.
