# Project: Peapods

- Build Rust: `VIRTUAL_ENV=.venv .venv/bin/maturin develop --release`
- Paper PDFs and algorithm notes in `refs/`, own write-ups in `notes/` (both gitignored) — see `refs/README.md`
- Use `$audit` for mathematical research, including theorem discovery, proof swarms, verification, and long research campaigns. Follow its research workflow in the selected checkout. Reserve `$campaign` for software development campaigns or an explicit user request.
- Before a proof attempt or reporting a problem open, follow `notes/AGENTS.md`. Search the results ledger by statement and reconcile any target ID with `.venv/bin/python notes/ledger/research.py reconcile ID`. Recheck from the result side when a proof lands.
- For citation discovery, impact or research intake, follow the recording and handoff rules in `notes/AGENTS.md`. The coordinator or one assigned writer records material findings promptly via `research.py` and verifies the affected rows. See `notes/ledger/graph.md` for scoped queries.
- When unsure about an algorithm or physics claim, check `refs/` and `notes/` first; only fall back to web search if they don't cover it
- For restoring private project files, use the [restore-private-files skill](skills/restore-private-files/SKILL.md). Read `notes/AGENTS.md` after restoration for ledger maintenance and artifact-availability policy.

## Git

- No branches besides `main` and `gh-pages` (the docs site). Work on a local `main` that tracks `origin/main` and push straight to it: `git fetch origin`, `git merge origin/main` (never rebase or force-push), `git push origin HEAD:main`. No feature branches or pull requests.
- Several sessions may share one checkout: stage only your own files.
- A session in its own worktree cannot check out `main`; it works detached at `origin/main` and pushes `HEAD:main` the same way.
- Branches removed on 2026-11-10 are archived in `notes/branch-archive/` (see its README). Never push those refs.

## Benchmark baseline (main, 2026-09-29; 64x64, 16 temps, 50 sweeps, 128 realizations; Intel Core Ultra 9 285K, 24 threads, Linux)

| Mode | ms/sweep | d945d92 (2026-07-01, unreleased), same machine |
|------|----------|------------------------------------------------|
| metropolis | 1.47 | 3.49 |
| gibbs | 1.37 | 4.83 |
| metropolis + SW cluster | 7.63 | 14.82 |
| metropolis + Wolff cluster | 3.99 | 7.10 |
| metropolis + PT | 1.35 | 3.19 |

Median of 5 interleaved runs of `benchmarks/sweep_modes.py` (removed 2026-10-03; in git history).

Rust bench: `cargo run --release --example bench -p spin-sim` (configure with `PEAPODS_*` env vars, see the example). It prints a state checksum; behavior-neutral changes must leave it unchanged. `bench_xy` does the same for XY.

## Performance notes

- Bottleneck is cache pressure + dependent load chains, not compute — see `refs/cache-optimization.md`
- Sweep ordering options (checkerboard, typewriter, random, etc.) — see `refs/sweep-orderings.md`
- Measured without gain (2026-09-29): Z-order site layout (working set is cache-resident; the stride fast paths matter more), LTO/codegen-units=1, Rem's union-find (+7% on 3D CMR), pooled O(|C|) Wolff buffers (slower for large clusters)

## Local Overrides

- In chat responses, prefer inline math rendering for short expressions.
- If an expression is too long for inline math or hurts readability, place it on its own line instead.
