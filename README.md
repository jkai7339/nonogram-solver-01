# Nonogram solver

A fast, deterministic nonogram solver written in plain JavaScript (runs as
`main.ts` under Node 22's type stripping). It reads `/input/<id>/puzzle.txt`
for each instance and writes `/output/<id>/solution.txt`.

## Algorithm

1. **Exact DP line solver.** For each row/column, forward/backward dynamic
   programming over the clue's blocks computes every cell all consistent
   placements agree on. Rows and columns are iterated to a fixpoint with
   dirty-line tracking, so only lines affected by a change are re-solved.
2. **Full probing (pbnsolve style).** At every search node, each unknown cell
   is tried filled and empty with *incremental* propagation (only the trial
   cell's row and column start dirty, so a no-op trial costs ~2 line solves).
   A value that contradicts is ruled out; cells both trials agree on are set.
   Probing is what cracks dense random puzzles where line solving stalls —
   on the practice set it reduces one 44x43 puzzle from 1,874 unknowns to 26
   before any branching.
3. **Depth-first search.** After probing, branch on the line with the fewest
   consistent placements (counted exactly by a capped DP, never enumerated
   unless small) and recurse over its placements; if no line is enumerable,
   branch on the most balanced unknown cell of the most constrained line
   (fill counts from the counting DP). Placements are enumerated by
   DP-guided backtracking with a direct gap check, so pre-filled cells are
   always covered.

## Determinism and budgets

- No randomness, no clock reads, no environment reads except the input and
  output directories. Branching order is fixed.
- Work is budgeted by counting line solves, never by wall time, so two runs
  on the same set write byte-identical output. Each puzzle gets a budget by
  size (small <=30/side: 30k; medium 40-50/side: 320k; big 60-70/side:
  100k), with an 800k global cap across the set; a puzzle that runs out of
  budget still writes a format-valid grid (unknowns as `.`).
- Measured: practice set 6/10 solved (score 600,000) in ~12 s on one CPU
  here; three extra sets drawn with the kit's own generator score 700,000,
  600,000 and 600,000 in ~13-16 s. The 60-70 tier is the hard one: line
  solving and probing determine almost nothing there, and the kit's own
  probing reference search fails those puzzles at 2M work too. The small
  and medium tiers solve on every set tested. The 60 s wall budget leaves
  ample headroom for a harder final draw and a slower sandbox.

## Run

```
node main.ts
# or, outside the grader:
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Files

- `main.ts` — the solver (Node builtins only).
- `LICENSE` — MIT (the kit starter's licence).
- `README.md` — this file.
