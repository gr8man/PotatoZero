# Budowanie dla OpenBench: `make EXE=<nazwa> [EVALFILE=<sieć>]`.
# OpenBench uruchamia potem `<nazwa> bench` i czyta linię `<N> nodes <M> nps`.
EXE      ?= chess_v3
EVALFILE ?=
ARCH     ?= native

# Sieć do wbudowania (czytana przez build.rs crate `nnue` od etapu 2).
ifneq ($(EVALFILE),)
  export CHESS_V3_EVALFILE := $(abspath $(EVALFILE))
endif

.PHONY: all clean
all:
	RUSTFLAGS="-C target-cpu=$(ARCH)" cargo build --locked --release -p uci
	cp target/release/chess_v3 $(EXE)

clean:
	cargo clean
