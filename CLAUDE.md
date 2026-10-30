# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Msieve: a C library (`libmsieve.a`) plus a demo driver (`demo.c` → `./msieve`) for factoring integers with SQUFOF/tiny QS/ECM, MPQS, and the number field sieve. This checkout is Subversion `^/trunk` (`svn info`); its `Changes` entry for 1.54 has no release date yet. The branch `^/branches/polysize`, which reworks NFS polynomial selection, is checked out next to it at `../msieve-polysize` and has its own CLAUDE.md. Version control is svn, not git.

Background docs in the tree: `Readme` (general use), `Readme.nfs` (the NFS workflow, intermediate file formats, and every `-np`/`-ns`/`-nc` option string), `Readme.qs`, `Changes`.

## Build

```sh
make all                  # builds libmsieve.a and ./msieve
make all ECM=1            # link GMP-ECM (-lecm), enables ECM
make all CUDA=12          # or 13; GPU stage 1 poly selection, needs nvcc
make all VBITS=256        # linear algebra vector width: 64 (default), 128, 256
make all NO_ZLIB=1 / MPI=1 / BOINC=1
make clean
```

Plain `make` only prints help. Requires GMP, zlib and pthreads. `CFLAGS` uses `-O3 -march=native -DNDEBUG`; there is a commented-out `-g` `OPT_FLAGS` line in the Makefile for debugging. On this macOS machine `gcc` is Apple clang.

Header dependencies are coarse. Each object group depends on all of its group's headers, so editing a header in `include/` rebuilds nearly everything. Object suffixes: `.o` for `common/`, `.qo` for `mpqs/`, `.no` for `gnfs/`. `mpqs/sieve_core.c` is compiled twice (32k and 64k block sizes) under different `ROUTINE_NAME`s.

**A new source file must be added to the right list in the Makefile** (`COMMON_SRCS`, `QS_SRCS`, `NFS_SRCS`, or the `*_GPU_SRCS`/`*_NOGPU_SRCS` variants). The Visual Studio project directories (`build.vc*`, `build.cuda.vc*`, `build.vs`, `build.cuda.vs`) have their own file lists.

There is no test suite. Changes are checked by running the binary on real inputs and reading the log. The input numbers used for testing (`rsa100` … `rsa896`) live in `../msieve-polysize`; `worktodo.ini` is the default input file.

## Running

```sh
./msieve -h                               # all options
./msieve -v <N>                           # factor N, logging to screen and msieve.log
./msieve -v -np1 -nps <N>                 # poly selection stage 1 + size optimization only
./msieve -v -nps -s <name> <N>            # size-optimize hits in <name>.m → <name>.ms
./msieve -v -npr <N>                      # root-optimize <dat>.ms → <dat>.p and the .fb file
./msieve -v -np "polydegree=5 min_coeff=X max_coeff=Y stage2_norm=Z" <N>
```

Integers can be expressions, e.g. `"(10^53-1)/9"`. Defaults: log file `msieve.log`, data file `msieve.dat` (with derived files `msieve.dat.m`, `.ms`, `.p`, …), factor base file `msieve.fb`. All NFS options go in **one** quoted string, even when several stage flags are given. NFS poly selection and sieving run only for inputs above about 85 digits.

## Architecture

- **Public API** (`include/msieve.h`): `msieve_obj_new(...)` → `msieve_run(obj)` → `msieve_obj_free`. All state lives in the `msieve_obj`. Which stages run is controlled by `MSIEVE_FLAG_*` bits, e.g. `MSIEVE_FLAG_NFS_POLY1` / `NFS_POLYSIZE` / `NFS_POLYROOT` / `NFS_SIEVE` / `NFS_FILTER` / `NFS_LA` / `NFS_SQRT`; the demo maps `-np1`/`-nps`/`-npr`/`-ns`/`-nc1`… onto these. Options arrive as a free-form `name=value` string that each module parses.
- **Dispatch** (`common/driver.c`): trial division and small methods (`common/smallfact/`: SQUFOF, tinyqs, optional GMP-ECM), then MPQS (`mpqs/`) or NFS (`gnfs/gnfs.c`) depending on size.
- **Shared back end** (`common/`): filtering (`common/filter/`: singletons, cliques, merge), block Lanczos (`common/lanczos/`, vector width set by `VBITS`, optional MPI), batch factoring, savefile I/O (gzip-aware), `mp.c` (its own fixed-size multi-precision type `mp_t`, used alongside GMP), `dd.h` (double-double), and numerical helpers (`minimize.c`, `integrate.c`, `polyroot.c`, `dickman.c`).
- **NFS** (`gnfs/`): `poly/` (selection) → `sieve/` (line siever) → `filter/` (NFS-specific duplicate and singleton passes, feeding the common filter) → LA (common) → `sqrt/`.
- **Polynomial selection** (`gnfs/poly/`). `poly.c` drives it; `poly_skew.c` holds the degree 4–6 search. `poly_param.c` has the per-size default parameter tables (stage 1/2 norms, deadlines, E-value cutoffs), and `size_score.c`/`root_score.c` do the scoring (Murphy E, alpha).
  - `stage1/`: collision search for leading coefficient a_d plus a linear polynomial. The CPU version (`stage1_sieve_cpu.c`) and the GPU version (`stage1_sieve_gpu.c` + `stage1_core_gpu/*.cu`, sorting via `cub/`) are mutually exclusive at build time. Output goes to `<dat>.m`, one line per hit: `a_d R1 R0`.
  - `stage2/`: `stage2.c` holds the `poly_sizeopt_*` and `poly_rootopt_*` entry points. Size optimization (translation, skew and rotation that minimize a norm) is in `optimize.c`, with a separate degree-6 path in `optimize_deg6.c`; root sieves for each degree are in `root_sieve_*.c`.

## Conventions

K&R-ish C with tab indentation and the opening brace on the function signature line; static helpers have their return type on the line above. Integer types come from msieve (`uint32`, `uint64`, `int32`, …), not `<stdint.h>` names. Allocate with `xmalloc`/`xcalloc`/`xrealloc`. Log through `logprintf(obj, ...)` so that `-q`/`-v` are respected. Each file starts with the public-domain header block. Functions are separated by `/*---...---*/` rule lines.
