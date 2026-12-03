// Nonogram solver: exact DP line solving to a fixpoint, full probing at
// every search node (try each unknown cell both ways with incremental
// propagation; a contradicting value is ruled out, cells both trials agree
// on are set), and depth-first search branching over the placements of the
// most constrained line (single-cell branch only when every line has too
// many placements to enumerate). Fully deterministic: fixed branching order,
// no randomness, no clock, no environment reads except the input/output
// dirs. Work is budgeted by counting line solves, never by wall time, so
// two runs on the same set write byte-identical output.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes
// $MAKEFUN_OUTPUT_DIR or /output; one solution.txt per instance id).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// A line with at most this many consistent placements is enumerated and
// branched over; above it we fall back to a single-cell branch.
const ENUM_MAX = 64;

// Per-puzzle search budget in line solves, by puzzle size (max side).
// Measured needs on the practice set and three extra generated sets:
//   - small (<=30/side) solve in under 1k line solves;
//   - medium (40-50/side) need 9k-282k (probing is effective there but
//     takes many passes), so they get headroom over the worst observed;
//   - big (60-70/side) either solve cheaply (~70k, one observed case) or
//     need over 1M (the kit's own probing search fails there at 2M work),
//     so they get a lottery-ticket allowance and no more.
// The global cap bounds the whole set's wall near a third of the 60 s limit.
const perPuzzleBudget = (w, h) => {
  const side = Math.max(w, h);
  if (side <= 30) return 30000;
  if (side <= 50) return 320000;
  return 100000;
};
// Global budget across the whole set, in line solves.
const GLOBAL_BUDGET = 800000;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/** One puzzle's solver. All scratch arrays are allocated once and reused. */
class Solver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.maxL = Math.max(this.W, this.H);
    this.maxK = 0;
    for (const c of puzzle.rows) if (c.length > this.maxK) this.maxK = c.length;
    for (const c of puzzle.cols) if (c.length > this.maxK) this.maxK = c.length;
    const L = this.maxL;
    const K = this.maxK;
    this.S1 = L + 1; // fwd/count stride
    this.S2 = L + 2; // bwd stride
    this.fwd = new Uint8Array((K + 1) * this.S1);
    this.bwd = new Uint8Array((K + 1) * this.S2);
    this.cntF = new Float64Array((K + 1) * this.S1);
    this.cntB = new Float64Array((K + 1) * this.S2);
    this.emptyPref = new Int32Array(L + 1);
    this.filledPref = new Int32Array(L + 1);
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    // Scratch dirty sets for single-cell trials (reused; refilled per trial).
    this.trialDR = new Uint8Array(this.H);
    this.trialDC = new Uint8Array(this.W);
    this.lineSolves = 0; // work spent, in line solves
    this.budget = 0;
    this.outOfBudget = false;
    this.nodes = 0; // propagate() calls (incl. trials)
    this.dfsNodes = 0; // dfs() calls
  }

  /** Prefix sums of EMPTY / FILLED over `line` (length L). */
  prefix(line, L) {
    const eP = this.emptyPref;
    const fP = this.filledPref;
    eP[0] = 0;
    fP[0] = 0;
    for (let i = 0; i < L; i++) {
      eP[i + 1] = eP[i] + (line[i] === EMPTY ? 1 : 0);
      fP[i + 1] = fP[i] + (line[i] === FILLED ? 1 : 0);
    }
  }

  /**
   * Forward/backward feasibility tables for `line` against `clue`, into
   * this.fwd / this.bwd. fwd[j][i]: blocks 0..j-1 fit in [0, i).
   * bwd[j][i]: blocks j..k-1 fit in [i, L). Returns false if no placement fits.
   */
  computeFwdBwd(line, clue) {
    const L = line.length;
    const k = clue.length;
    const S1 = this.S1;
    const S2 = this.S2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    this.prefix(line, L);
    for (let i = 0; i <= L; i++) fwd[i] = fP[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S1;
      const pbase = (j - 1) * S1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && eP[i] - eP[s] === 0) {
            if (j === 1) ok = fwd[s];
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[pbase + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * S1 + L]) return false;
    for (let i = 0; i <= L; i++) bwd[k * S2 + i] = fP[L] - fP[i] === 0 ? 1 : 0;
    // bwd[j][L] for j < k (blocks still to place in an empty suffix) is
    // never written by the loop below, yet is read at i = L - 1 — and the
    // scratch array is reused across calls, so a shorter clue's init loop
    // could have left a 1 there. It must be 0.
    for (let j = 0; j < k; j++) bwd[j * S2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S2;
      const nbase = (j + 1) * S2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && eP[e] - eP[i] === 0) {
            if (j === k - 1) ok = bwd[k * S2 + e];
            else if (e < L && line[e] !== FILLED && bwd[nbase + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    return true;
  }

  /**
   * Exact line solve: writes into `out` every cell all consistent placements
   * agree on (UNKNOWN where they disagree). Returns false on contradiction.
   */
  solveLine(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    if (!this.computeFwdBwd(line, clue)) return false;
    const S1 = this.S1;
    const S2 = this.S2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eP = this.emptyPref;
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S1 + c] && bwd[j * S2 + c + 1]) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    const fm = this.fillMark;
    for (let i = 0; i <= L; i++) fm[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eP[s + len] - eP[s] !== 0) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED && fwd[j * S1 + s - 1];
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * S2 + e] : e < L && line[e] !== FILLED && bwd[(j + 1) * S2 + e + 1];
        if (!right) continue;
        fm[s]++;
        fm[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of placements of `clue` consistent with `line`, capped at cap+1. */
  countPlacements(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const S1 = this.S1;
    const cnt = this.cntF;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    this.prefix(line, L);
    for (let i = 0; i <= L; i++) cnt[i] = fP[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S1;
      const pbase = (j - 1) * S1;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && eP[i] - eP[s] === 0) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[pbase + s - 1];
        }
        cnt[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * S1 + L];
  }

  /**
   * All placements of `clue` consistent with `line` (bwd must already be
   * computed for this line/clue by computeFwdBwd). Each placement is a full
   * line array (FILLED in the blocks, EMPTY elsewhere).
   *
   * NOTE: the fwd table alone cannot validate a partially chosen prefix —
   * it only says *some* arrangement of the earlier blocks fits — so the
   * gap between the previous block and this one is checked directly: every
   * cell there must be non-FILLED, otherwise that filled cell would be
   * covered by no block. (A fwd-based check here used to enumerate
   * placements that left pre-filled cells uncovered.)
   */
  enumeratePlacements(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const S2 = this.S2;
    const bwd = this.bwd;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    const starts = new Int32Array(k);
    const rec = (j, pos) => {
      if (j === k) {
        const pl = new Int8Array(L);
        for (let c = 0; c < L; c++) pl[c] = EMPTY;
        for (let b = 0; b < k; b++) {
          const s = starts[b];
          for (let c = s; c < s + clue[b]; c++) pl[c] = FILLED;
        }
        out.push(pl);
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (eP[s + len] - eP[s] !== 0) continue;
        // Gap since the previous block (or the line start) holds no FILLED
        // cell: any filled cell there would be covered by no block.
        const gapStart = j === 0 ? 0 : starts[j - 1] + clue[j - 1];
        if (fP[s] - fP[gapStart] !== 0) continue;
        const e = s + len;
        const right =
          j === k - 1 ? fP[L] - fP[e] === 0 : e < L && line[e] !== FILLED && bwd[(j + 1) * S2 + e + 1];
        if (!right) continue;
        starts[j] = s;
        rec(j + 1, e + 1);
      }
    };
    rec(0, 0);
  }

  /**
   * Per-cell fill counts for `line`/`clue`: {total, fill} where fill[c] is the
   * number of consistent placements with cell c filled. Used to pick a
   * balanced single-cell branch when no line can be enumerated.
   */
  fillCounts(line, clue) {
    const L = line.length;
    const k = clue.length;
    const S1 = this.S1;
    const S2 = this.S2;
    const cntF = this.cntF;
    const cntB = this.cntB;
    const eP = this.emptyPref;
    const fP = this.filledPref;
    this.prefix(line, L);
    for (let i = 0; i <= L; i++) cntF[i] = fP[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S1;
      const pbase = (j - 1) * S1;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += cntF[base + i - 1];
        const s = i - len;
        if (s >= 0 && eP[i] - eP[s] === 0) {
          if (j === 1) v += cntF[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cntF[pbase + s - 1];
        }
        cntF[base + i] = v;
      }
    }
    const total = cntF[k * S1 + L];
    for (let i = 0; i <= L; i++) cntB[k * S2 + i] = fP[L] - fP[i] === 0 ? 1 : 0;
    // cntB[j][L] for j < k (blocks still to place in an empty suffix) is
    // never written by the loop below, yet is read at i = L - 1 — and the
    // scratch array is reused across calls, so a shorter clue's init loop
    // could have left a 1 there. It must be 0. (Same stale-slot class as
    // the bwd table in computeFwdBwd.)
    for (let j = 0; j < k; j++) cntB[j * S2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S2;
      const nbase = (j + 1) * S2;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v += cntB[base + i + 1];
        const e = i + len;
        if (e <= L && eP[e] - eP[i] === 0) {
          if (j === k - 1) v += cntB[k * S2 + e];
          else if (e < L && line[e] !== FILLED) v += cntB[nbase + e + 1];
        }
        cntB[base + i] = v;
      }
    }
    const fill = new Float64Array(L);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eP[s + len] - eP[s] !== 0) continue;
        const left = j === 0 ? (fP[s] === 0 ? 1 : 0) : s >= 1 && line[s - 1] !== FILLED ? cntF[j * S1 + s - 1] : 0;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? fP[L] - fP[e] === 0
              ? 1
              : 0
            : e < L && line[e] !== FILLED
              ? cntB[(j + 1) * S2 + e + 1]
              : 0;
        if (!right) continue;
        const w = left * right;
        for (let c = s; c < e; c++) fill[c] += w;
      }
    }
    return { total, fill };
  }

  /**
   * Line solving to a fixpoint on `grid` (in place). `dr`/`dc` are the
   * initially dirty rows/columns; when omitted every line starts dirty.
   * The arrays are consumed (cleared as lines are processed), so a caller
   * that reuses them must refill them. Returns 'solved' | 'stuck' |
   * 'contradiction'. Stops early with 'stuck' and sets outOfBudget when the
   * line-solve budget is spent.
   */
  propagate(grid, dr = null, dc = null) {
    this.nodes++;
    const { W, H } = this;
    const { rows, cols } = this.p;
    const rowDirty = dr ?? this.rowDirty;
    const colDirty = dc ?? this.colDirty;
    if (!dr) rowDirty.fill(1);
    if (!dc) colDirty.fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.lineSolves > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(this.rowBuf, rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.lineSolves > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!this.solveLine(this.colBuf, cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** The line (row or column) with the fewest consistent placements (>1). */
  chooseBranch(grid) {
    const { W, H } = this;
    const { rows, cols } = this.p;
    let best = null;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        this.rowBuf[x] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const c = this.countPlacements(this.rowBuf.subarray(0, W), rows[y], ENUM_MAX + 1);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        best = { isRow: true, index: y, count: c };
        if (c === 2) break;
      }
    }
    if (bestCount !== 2) {
      for (let x = 0; x < W; x++) {
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const c = this.countPlacements(this.colBuf.subarray(0, H), cols[x], ENUM_MAX + 1);
        if (c > 1 && c < bestCount) {
          bestCount = c;
          best = { isRow: false, index: x, count: c };
          if (c === 2) break;
        }
      }
    }
    return best;
  }

  /** Copy a line's cells out of `grid` into `buf`. */
  readLine(grid, isRow, index, buf) {
    const { W } = this;
    if (isRow) {
      for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
      return W;
    }
    for (let y = 0; y < this.H; y++) buf[y] = grid[y * W + index];
    return this.H;
  }

  /** Write a placement (full line array) into `grid`. */
  applyLine(grid, isRow, index, pl) {
    const { W } = this;
    if (isRow) {
      for (let x = 0; x < W; x++) grid[index * W + x] = pl[x];
    } else {
      for (let y = 0; y < this.H; y++) grid[y * W + index] = pl[y];
    }
  }

  /**
   * One cell tried at `value` on a copy of `grid`, propagated incrementally
   * from that cell's row and column only (so a trial that changes nothing
   * costs ~2 line solves). {grid, status}.
   */
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = this.trialDR;
    const dc = this.trialDC;
    dr.fill(0);
    dc.fill(0);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  /**
   * Full probing (pbnsolve style): line-solve to a fixpoint, then try every
   * unknown cell both ways. A value that contradicts is ruled out; cells
   * both trials agree on are set; repeat until a full pass moves nothing.
   * Returns 'solved' | 'stuck' | 'contradiction'. This is the inference
   * that cracks dense random puzzles where line solving stalls.
   */
  probe(grid) {
    let st = this.propagate(grid);
    if (st !== 'stuck' || this.outOfBudget) return st;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.outOfBudget) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            st = this.propagate(grid);
            if (st !== 'stuck') return st;
            if (this.outOfBudget) return 'stuck';
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  dfs(grid, depth) {
    this.dfsNodes++;
    if (this.outOfBudget) return null;
    const st = this.probe(grid);
    if (st === 'solved') return grid;
    if (st === 'contradiction' || this.outOfBudget) return null;
    const branch = this.chooseBranch(grid);
    if (!branch) return null; // stuck but no branchable line: should not happen
    if (branch.count <= ENUM_MAX) {
      const { W, H } = this;
      const { rows, cols } = this.p;
      const L = branch.isRow ? W : H;
      const clue = branch.isRow ? rows[branch.index] : cols[branch.index];
      const buf = branch.isRow ? this.rowBuf : this.colBuf;
      this.readLine(grid, branch.isRow, branch.index, buf);
      const line = buf.subarray(0, L);
      if (!this.computeFwdBwd(line, clue)) return null;
      const placements = [];
      this.enumeratePlacements(line, clue, placements);
      for (const pl of placements) {
        const g = grid.slice();
        this.applyLine(g, branch.isRow, branch.index, pl);
        const r = this.dfs(g, depth + 1);
        if (r) return r;
        if (this.outOfBudget) return null;
      }
      return null;
    }
    // No enumerable line: branch on the most balanced unknown cell of the
    // most constrained line.
    const { W, H } = this;
    const { rows, cols } = this.p;
    const L = branch.isRow ? W : H;
    const clue = branch.isRow ? rows[branch.index] : cols[branch.index];
    const buf = branch.isRow ? this.rowBuf : this.colBuf;
    this.readLine(grid, branch.isRow, branch.index, buf);
    const line = buf.subarray(0, L);
    const { total, fill } = this.fillCounts(line, clue);
    let bestPos = -1;
    let bestDiff = Infinity;
    let bestFill = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] !== UNKNOWN) continue;
      const d = Math.abs(fill[c] - total / 2);
      if (d < bestDiff) {
        bestDiff = d;
        bestPos = c;
        bestFill = fill[c];
      }
    }
    if (bestPos < 0) return null;
    const cell = branch.isRow ? branch.index * W + bestPos : bestPos * W + branch.index;
    const order = bestFill * 2 >= total ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g, depth + 1);
      if (r) return r;
      if (this.outOfBudget) return null;
    }
    return null;
  }

  /** Solve; returns {grid, solved}. `grid` is always a full grid (unknowns kept). */
  solve(budget) {
    this.budget = budget;
    this.lineSolves = 0;
    this.outOfBudget = false;
    this.nodes = 0;
    this.dfsNodes = 0;
    const grid = new Int8Array(this.W * this.H);
    const r = this.dfs(grid, 0);
    if (r) return { grid: r, solved: true };
    // Budget out (or, impossibly, no solution): return the root grid, which
    // dfs already propagated in place — a format-valid partial answer.
    return { grid, solved: false };
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

const ids = readdirSync(I).sort();
let globalSpent = 0;
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const want = perPuzzleBudget(puzzle.width, puzzle.height);
  const budget = Math.max(1000, Math.min(want, GLOBAL_BUDGET - globalSpent));
  const { grid, solved } = solver.solve(budget);
  globalSpent += solver.lineSolves;
  if (DEBUG) {
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} solved=${solved} dfsNodes=${solver.dfsNodes} propagateCalls=${solver.nodes} lineSolves=${solver.lineSolves} budget=${budget} outOfBudget=${solver.outOfBudget} unknownsLeft=${unk}`,
    );
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
