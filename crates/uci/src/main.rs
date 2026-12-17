//! Binarka silnika. `potatozero bench [głębokość]` uruchamia bench i kończy (tak wywołuje
//! OpenBench); `potatozero zadania ...` liczy test zadań taktycznych (`engine::zadania`);
//! bez argumentów czyta komendy UCI ze standardowego wejścia.

use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};

use uci::{Flow, Session, write_bench};

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    if args.first().map(String::as_str) == Some("bench") {
        let depth = args
            .get(1)
            .and_then(|d| d.parse().ok())
            .unwrap_or(engine::BENCH_DEPTH);
        write_bench(depth, &mut out)?;
        return out.flush();
    }

    if args.first().map(String::as_str) == Some("zadania") {
        drop(out);
        let cfg = match engine::zadania::Config::parse(&args[1..]) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("zadania: {e}");
                eprintln!(
                    "użycie: potatozero zadania [--plik books/zadania.csv] [--czas 300 | --nodes N] \
                     [--threads T] [--limit N] [--hash MB] [--silnik ŚCIEŻKA] \
                     [--wynik WYNIK.csv] [--porownaj STARY.csv] [--pokaz N] [--json PLIK]"
                );
                std::process::exit(2);
            }
        };
        engine::zadania::run(&cfg)?;
        return Ok(());
    }

    drop(out);
    let mut session = Session::new(Arc::new(Mutex::new(io::stdout())));
    for line in io::stdin().lock().lines() {
        if session.handle(&line?) == Flow::Quit {
            break;
        }
    }
    // EOF bez `quit`: dokończ (przerwij) wyszukiwanie, żeby `bestmove` trafił na wyjście.
    session.stop_and_wait();
    Ok(())
}
