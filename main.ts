// Nonogram solver for make.fun "Build the best nonogram solver" (nonogram-solver-01).
// One program answers a whole set (10 puzzles) in a single run, within a fixed
// amount of *work*, never the wall clock, so two runs are identical.
//
// Method (written from scratch for this entry):
//   1. Exact line solving by forward/backward dynamic programming: every cell
//      that is the same in all completions of a line is fixed. Lines are
//      re-solved only when a crossing line changed them, and identical line
//      states are cached. A full grid is verified against every clue before
//      it counts as solved.
//   2. Belief propagation (cavity method) on the big puzzles: messages pass
//      between row/column clue factors and cells, computed by a weighted
//      forward/backward DP per line with the target cell's own weight removed.
//      The most polarised unknown cell is branched on, likeliest value first.
//      Beliefs are refreshed every few search nodes; between refreshes the
//      last beliefs guide the branching. BP is charged work like line solves,
//      so the run stays inside a deterministic work budget.
//   3. Full probing (every unknown cell tried both ways) at the root of the
//      smaller puzzles, and whenever few unknowns are left (the endgame).
//   4. Depth-first search over the branch points, with an explicit stack.
//      A deterministic work budget (counted line solves plus charged BP)
//      caps the search per puzzle; an unfinished puzzle still gets a
//      well-formed answer grid.
//
// Input:  /input/<id>/puzzle.txt  ("<w> <h>", row clues, column clues; "0" = empty)
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line per row)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work accounting: every line solve costs 1 unit, every BP iteration costs
// BP_WORK_PER_ITER units. Budgets are absolute counts against the shared
// counter, so the run is fully deterministic.
const work = { used: 0, limit: 0 };

// Tuning knobs (fixed constants: the run stays deterministic).
const BP_ITERS = 12; // belief-propagation iterations per refresh
const BP_REFRESH_EVERY = 25; // search-loop iterations between BP refreshes
const BP_WORK_PER_ITER = 400; // work units charged per BP iteration
const BP_MIN_CELLS = 1500; // use BP only on puzzles at least this big
const ENDGAME_UNKNOWN = 400; // unknowns at/below which full probing runs
const NODE_WORK = 50; // work units charged per search node, so the budget
// always advances (line solves cost ~0 once the cache is warm) and a
// thrashing search still terminates deterministically.
const TOTAL_WORK = 1500000; // whole-set work budget
const RESERVE_WORK = 250000; // work held back per puzzle still to come, so
// one hard puzzle may take a large share while later puzzles keep enough
// for a typical solve; the total stays deterministic and the wall time
// bounded (~1.5M work is ~45 s at the measured ~30 us per work unit).

// ---------------------------------------------------------------------------
// Exact line solving.
//
// line: Int8Array of UNKNOWN/FILLED/EMPTY, length L. clue: block lengths.
// out: Int8Array length L, filled with the forced value of every cell.
// Returns 1 = ok, 0 = contradiction, -1 = work budget spent.
const scratch = {
  pf: new Int32Array(0),
  pe: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  diff: new Int32Array(0),
  canEmpty: new Uint8Array(0),
};
function ensureScratch(L, k) {
  if (scratch.pf.length < L + 1) {
    scratch.pf = new Int32Array(L + 1);
    scratch.pe = new Int32Array(L + 1);
    scratch.diff = new Int32Array(L + 1);
    scratch.canEmpty = new Uint8Array(L);
  }
  const need = (k + 1) * (L + 1);
  if (scratch.fwd.length < need) {
    scratch.fwd = new Uint8Array(need);
    scratch.bwd = new Uint8Array(need);
  }
}

// Line-solve cache: a line's forced result is a pure function of its clue
// and its known cells, so identical states solved again (across trials and
// branches) are reused. Keyed by the line's id within the puzzle plus its
// cell states. Cleared per puzzle; a cached hit costs no work and changes
// nothing about the result, so runs stay deterministic.
const lineCache = new Map();
function cacheKey(lineId, line) {
  let s = lineId + ':';
  for (let i = 0; i < line.length; i++) s += line[i];
  return s;
}

function solveLine(line, clue, out, lineId = -1) {
  let key = null;
  if (lineId >= 0) {
    key = cacheKey(lineId, line);
    const hit = lineCache.get(key);
    if (hit !== undefined) {
      if (hit === null) return 0;
      out.set(hit);
      return 1;
    }
  }
  if (++work.used > work.limit) return -1;
  const r = solveLineCompute(line, clue, out);
  if (key !== null) {
    if (lineCache.size > 500000) lineCache.clear();
    lineCache.set(key, r === 1 ? out.slice() : null);
  }
  return r;
}

function solveLineCompute(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  // Empty clue: the whole line is empty.
  if (k === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) return 0;
      out[i] = EMPTY;
    }
    return 1;
  }
  // Fully packed clue: blocks fill the line with single gaps, exactly one way.
  let total = k - 1;
  for (let j = 0; j < k; j++) total += clue[j];
  if (total === L) {
    let i = 0;
    for (let j = 0; j < k; j++) {
      for (let t = 0; t < clue[j]; t++, i++) {
        if (line[i] === EMPTY) return 0;
        out[i] = FILLED;
      }
      if (j + 1 < k) {
        if (line[i] === FILLED) return 0;
        out[i] = EMPTY;
        i++;
      }
    }
    return 1;
  }

  ensureScratch(L, k);
  const { pf, pe, fwd, bwd, diff, canEmpty } = scratch;
  const W = L + 1;
  for (let i = 0; i < L; i++) {
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => pf[b] - pf[a] === 0;
  const noEmpty = (a, b) => pe[b] - pe[a] === 0;

  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i). Column 0 of rows j >= 1
  // is never written by the recurrence below, so initialise it (no block fits
  // in zero cells); likewise bwd[j][L] for j < k (blocks left, no cells left).
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return 0;

  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  // A cell can be filled when some block placement covers it (difference array).
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[base + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W + e] === 1;
      else right = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += diff[c];
    const canFill = cover > 0;
    const canEmp = canEmpty[c] === 1;
    const v = line[c];
    if (v === FILLED) {
      if (!canFill) return 0;
      out[c] = FILLED;
    } else if (v === EMPTY) {
      if (!canEmp) return 0;
      out[c] = EMPTY;
    } else {
      if (!canFill && !canEmp) return 0;
      out[c] = canFill && canEmp ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
  }
  return 1;
}

// Whether a complete grid satisfies every row and column clue.
function verifyGrid(p, grid) {
  const W = p.width;
  const H = p.height;
  const same = (clue, cells) => {
    let j = 0;
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        if (j >= clue.length || clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  };
  for (let y = 0; y < H; y++) {
    const row = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x]);
    if (!same(p.rows[y], row)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(p.cols[x], col)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point. dirtyR/dirtyC mark lines to (re)solve; when
// null, every line is dirty. Mutates grid. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'. Full lines are solved too, so a line that
// fills up against its clue is caught, and a full grid is verified.
function propagate(p, grid, dirtyR, dirtyC) {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyR ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyC ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let changed = true; changed; ) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (work.used >= work.limit) return 'budget';
      const rs = solveLine(rowBuf, p.rows[y], rowOut, y);
      if (rs === -1) return 'budget';
      if (rs === 0) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (work.used >= work.limit) return 'budget';
      const cs = solveLine(colBuf, p.cols[x], colOut, p.height + x);
      if (cs === -1) return 'budget';
      if (cs === 0) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(p, grid) ? 'solved' : 'contradiction';
}

// One trial: set one cell, propagate only the lines it touches. Returns the
// propagated grid, or null on contradiction; a budget marker on budget.
function trial(p, grid, cell, value) {
  const W = p.width;
  const H = p.height;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const st = propagate(p, g, dr, dc);
  if (st === 'contradiction') return null;
  if (st === 'budget') return { grid: null, status: 'budget' };
  return { grid: g, status: st };
}

function countKnown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
  return n;
}

// Full probing on `grid` (changed in place): propagate, then try every
// unknown cell both ways. A value that contradicts is ruled out; cells both
// trials agree on are fixed; repeat until a pass moves nothing.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function probe(p, grid) {
  let st = propagate(p, grid, null, null);
  if (st !== 'stuck') return st;
  for (let pass = 0; pass < 100; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.used >= work.limit) return 'budget';
      const a = trial(p, grid, cell, FILLED);
      const b = trial(p, grid, cell, EMPTY);
      if ((a !== null && a.status === 'budget') || (b !== null && b.status === 'budget')) return 'budget';
      if (a === null && b === null) return 'contradiction';
      if (a === null) {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b === null) {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const s2 = propagate(p, grid, null, null);
        if (s2 !== 'stuck') return s2;
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Belief propagation (cavity method) for the big puzzles.
//
// Factor graph: cells are variables, each row/column clue a factor. Messages
// pass between factors and cells; a line's message to a cell is the weighted
// forward/backward DP over the line's placements with the target cell's own
// weight removed (the cavity), so no cell reinforces itself. All weights live
// in log space (prefix sums), so no product ever underflows to 0/0. Scratch
// buffers are reused across calls; the fwd/bwd columns the recurrences never
// write are re-initialised on every call.
//
// A run costs BP_WORK_PER_ITER work units per iteration, charged to the
// shared budget, so the wall time stays inside the deterministic budget.
const bpScratch = {
  lPF: new Float64Array(0),
  lPE: new Float64Array(0),
  fwd: new Float64Array(0),
  bwd: new Float64Array(0),
  pw: new Float64Array(0),
};
function ensureBP(L, k) {
  if (bpScratch.lPF.length < L + 1) {
    bpScratch.lPF = new Float64Array(L + 1);
    bpScratch.lPE = new Float64Array(L + 1);
  }
  const need = (k + 1) * (L + 1);
  if (bpScratch.fwd.length < need) {
    bpScratch.fwd = new Float64Array(need);
    bpScratch.bwd = new Float64Array(need);
  }
  if (bpScratch.pw.length < k * (L + 1)) bpScratch.pw = new Float64Array(k * (L + 1));
}

// Line cavity messages. clue, wF, wE are per-cell weights (probabilities).
// outF/outE (length L) receive log m_{line->c}(filled) / (empty).
// Returns false when the line has no completion under these weights.
function lineCavityMessages(clue, wF, wE, outF, outE) {
  const L = wF.length;
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < L; i++) { outF[i] = -30; outE[i] = 0; }
    return true;
  }
  ensureBP(L, k);
  const { lPF, lPE, fwd, bwd, pw } = bpScratch;
  lPF[0] = 0;
  lPE[0] = 0;
  for (let i = 0; i < L; i++) {
    lPF[i + 1] = lPF[i] + Math.log(wF[i]);
    lPE[i + 1] = lPE[i] + Math.log(wE[i]);
  }
  const Wd = L + 1;
  // Columns fwd[j][0] (j>=1) and bwd[j][L] (j<k) are never written by the
  // recurrences below, so initialise them on every call.
  for (let j = 1; j <= k; j++) fwd[j * Wd] = 0;
  for (let j = 0; j < k; j++) bwd[j * Wd + L] = 0;
  const ewPre = (i) => Math.exp(lPE[i]);
  const ewSuf = (i) => Math.exp(lPE[L] - lPE[i]);
  // fwd[j][i]: weight of first j blocks in first i cells.
  for (let i = 0; i <= L; i++) fwd[i] = ewPre(i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * Wd;
    const prev = (j - 1) * Wd;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bw = Math.exp(lPF[i] - lPF[s]);
        if (j === 1) v += ewPre(s) * bw;
        else if (s >= 1) v += fwd[prev + s - 1] * wE[s - 1] * bw;
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * Wd + L];
  if (!(Z > 0)) return false;
  // bwd[j][i]: weight of blocks j..k-1 in cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * Wd + i] = ewSuf(i);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * Wd;
    const next = (j + 1) * Wd;
    for (let i = L - 1; i >= 0; i--) {
      let v = wE[i] * bwd[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const bw = Math.exp(lPF[e] - lPF[i]);
        if (j === k - 1) v += bw * ewSuf(e);
        else if (e < L) v += bw * wE[e] * bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  // Placement weights pw[j][s] = left * blockWeight * right, each computed
  // once and shared by every cell the placement covers.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * Wd;
    const next = (j + 1) * Wd;
    for (let s = 0; s + len <= L; s++) {
      let left;
      let right;
      if (j === 0) left = ewPre(s);
      else left = s >= 1 ? fwd[base + s - 1] * wE[s - 1] : 0;
      const e = s + len;
      if (j === k - 1) right = ewSuf(e);
      else right = e < L ? wE[e] * bwd[next + e + 1] : 0;
      pw[j * Wd + s] = left * Math.exp(lPF[e] - lPF[s]) * right;
    }
  }
  for (let c = 0; c < L; c++) {
    let totE = 0;
    for (let j = 0; j <= k; j++) totE += fwd[j * Wd + c] * bwd[j * Wd + c + 1];
    let totF = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const lo = Math.max(0, c - len + 1);
      const hi = Math.min(c, L - len);
      for (let s = lo; s <= hi; s++) totF += pw[j * Wd + s] / wF[c];
    }
    outF[c] = Math.log(Math.max(totF, 1e-300));
    outE[c] = Math.log(Math.max(totE, 1e-300));
  }
  return true;
}

// Run BP on a puzzle. grid: known cells. Returns beliefs Float64Array.
// iters: iterations; damping: fraction of the new message kept.
function runBP(p, grid, iters, damping = 0.5) {
  const W = p.width;
  const H = p.height;
  const N = W * H;
  let tot = 0;
  for (let y = 0; y < H; y++) tot += p.rows[y].reduce((a, v) => a + v, 0);
  const prior = tot / N;
  const lpF = Math.log(prior);
  const lpE = Math.log(1 - prior);
  const rF = new Float64Array(N);
  const rE = new Float64Array(N);
  const cF = new Float64Array(N);
  const cE = new Float64Array(N);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const mF = new Float64Array(Math.max(W, H));
  const mE = new Float64Array(Math.max(W, H));
  const clampW = (v) => {
    if (v < 1e-6) v = 1e-6;
    if (v > 1 - 1e-6) v = 1 - 1e-6;
    return v;
  };
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] === FILLED) { wF[x] = 0.999999; wE[x] = 1e-6; }
        else if (grid[i] === EMPTY) { wF[x] = 1e-6; wE[x] = 0.999999; }
        else {
          const lf = lpF + cF[i];
          const le = lpE + cE[i];
          const mx = Math.max(lf, le);
          const pf = Math.exp(lf - mx);
          const pe = Math.exp(le - mx);
          wF[x] = clampW(pf / (pf + pe));
          wE[x] = clampW(pe / (pf + pe));
        }
      }
      if (!lineCavityMessages(p.rows[y], wF.subarray(0, W), wE.subarray(0, W), mF, mE)) continue;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const mx = Math.max(mF[x], mE[x]);
        rF[i] = damping * (mF[x] - mx) + (1 - damping) * rF[i];
        rE[i] = damping * (mE[x] - mx) + (1 - damping) * rE[i];
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] === FILLED) { wF[y] = 0.999999; wE[y] = 1e-6; }
        else if (grid[i] === EMPTY) { wF[y] = 1e-6; wE[y] = 0.999999; }
        else {
          const lf = lpF + rF[i];
          const le = lpE + rE[i];
          const mx = Math.max(lf, le);
          const pf = Math.exp(lf - mx);
          const pe = Math.exp(le - mx);
          wF[y] = clampW(pf / (pf + pe));
          wE[y] = clampW(pe / (pf + pe));
        }
      }
      if (!lineCavityMessages(p.cols[x], wF.subarray(0, H), wE.subarray(0, H), mF, mE)) continue;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const mx = Math.max(mF[y], mE[y]);
        cF[i] = damping * (mF[y] - mx) + (1 - damping) * cF[i];
        cE[i] = damping * (mE[y] - mx) + (1 - damping) * cE[i];
      }
    }
  }
  const b = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] === FILLED) { b[i] = 1; continue; }
    if (grid[i] === EMPTY) { b[i] = 0; continue; }
    const lf = lpF + rF[i] + cF[i];
    const le = lpE + rE[i] + cE[i];
    const mx = Math.max(lf, le);
    const pf = Math.exp(lf - mx);
    const pe = Math.exp(le - mx);
    b[i] = pf / (pf + pe);
  }
  return b;
}

// ---------------------------------------------------------------------------
// Search.

// The unknown cell of the line (row or column) with the fewest unknowns.
function pickBranchCell(p, grid) {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// The unknown cell the beliefs are most sure about (finite beliefs only;
// a non-finite belief counts as unsure).
function pickBeliefCell(grid, beliefs) {
  let best = -1;
  let bestScore = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const b = beliefs[i];
    const sc = Number.isFinite(b) ? Math.abs(b - 0.5) : 0;
    if (sc > bestScore) { bestScore = sc; best = i; }
  }
  return best;
}

// Per-puzzle search state (reset in search()).
let beliefs = null;
let sinceBP = Infinity; // search-loop iterations since the last BP refresh
let useBP = false;

function refreshBeliefs(p, grid) {
  if (!useBP) return;
  const cost = BP_ITERS * BP_WORK_PER_ITER;
  if (work.used + cost > work.limit) return; // cannot afford it: keep stale beliefs
  work.used += cost;
  beliefs = runBP(p, grid, BP_ITERS);
  sinceBP = 0;
}

// Process one search node: propagate, then force by lookahead until the node
// either settles or needs a branch. Returns:
//   { kind: 'solved', grid } | { kind: 'contradiction' } | { kind: 'budget' }
//   | { kind: 'branch', grid, cell, first, second } where first/second are
//     trial grids (already propagated) for the two values of cell.
function processNode(p, grid, settled, depth) {
  let g = grid;
  // Charge the node itself so the work budget always advances.
  work.used += NODE_WORK;
  if (work.used > work.limit) return { kind: 'budget' };
  // Small puzzles: full probing at the root settles them fast.
  if (!settled && !useBP && depth === 0) {
    const st = probe(p, g);
    if (st === 'contradiction') return { kind: 'contradiction' };
    if (st === 'budget') return { kind: 'budget' };
    if (st === 'solved') return { kind: 'solved', grid: g };
    settled = true;
  }
  for (;;) {
    if (!settled) {
      const st = propagate(p, g, null, null);
      if (st === 'contradiction') return { kind: 'contradiction' };
      if (st === 'budget') return { kind: 'budget' };
      if (st === 'solved') return { kind: 'solved', grid: g };
    }
    settled = false;
    // Endgame: few unknowns left -> full probing cracks the residual cheaply.
    let unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unk++;
    if (unk > 0 && unk <= ENDGAME_UNKNOWN) {
      const ps = probe(p, g);
      if (ps === 'solved') return { kind: 'solved', grid: g };
      if (ps === 'contradiction') return { kind: 'contradiction' };
      if (ps === 'budget') return { kind: 'budget' };
      settled = true;
    }
    // Beliefs refresh, from the current (propagated, possibly forced) grid,
    // once every BP_REFRESH_EVERY loop iterations.
    if (beliefs === null || sinceBP >= BP_REFRESH_EVERY) refreshBeliefs(p, g);
    sinceBP++;
    const cell = beliefs !== null ? pickBeliefCell(g, beliefs) : pickBranchCell(p, g);
    if (cell < 0) return { kind: 'solved', grid: g };
    const likely = beliefs !== null && Number.isFinite(beliefs[cell]) && beliefs[cell] < 0.5 ? EMPTY : FILLED;
    const other = likely === FILLED ? EMPTY : FILLED;
    const a = trial(p, g, cell, likely);
    const b = trial(p, g, cell, other);
    if (work.used >= work.limit) return { kind: 'budget' };
    if ((a !== null && a.status === 'budget') || (b !== null && b.status === 'budget')) return { kind: 'budget' };
    if (a === null && b === null) return { kind: 'contradiction' };
    if (a === null) { g = b.grid; settled = true; continue; }
    if (b === null) { g = a.grid; settled = true; continue; }
    if (a.status === 'solved') return { kind: 'solved', grid: a.grid };
    if (b.status === 'solved') return { kind: 'solved', grid: b.grid };
    // Both values survive: branch. With BP beliefs, the likelier value goes
    // first — it is the reliable guide (reordering by "more-determining"
    // here systematically sent the search down wrong branches). Without
    // beliefs (small puzzles), the more-determining trial goes first.
    if (beliefs !== null) return { kind: 'branch', grid: g, cell, first: a.grid, second: b.grid };
    const ka = countKnown(a.grid);
    const kb = countKnown(b.grid);
    if (ka >= kb) return { kind: 'branch', grid: g, cell, first: a.grid, second: b.grid };
    return { kind: 'branch', grid: g, cell, first: b.grid, second: a.grid };
  }
}

// Depth-first search with an explicit stack. Returns a solved grid or null.
function search(p, limit) {
  work.limit = work.used + limit;
  lineCache.clear();
  beliefs = null;
  sinceBP = Infinity;
  useBP = p.width * p.height >= BP_MIN_CELLS;
  const W = p.width;
  const H = p.height;
  const root = new Int8Array(W * H);
  const stack = [{ grid: root, settled: false, depth: 0, cell: -1, first: null, second: null, next: 0 }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (frame.cell < 0) {
      const r = processNode(p, frame.grid, frame.settled, frame.depth);
      if (r.kind === 'solved') return r.grid;
      if (r.kind === 'contradiction' || r.kind === 'budget') {
        stack.pop();
        if (r.kind === 'budget') return null;
        continue;
      }
      frame.cell = r.cell;
      frame.first = r.first;
      frame.second = r.second;
      frame.next = 0;
      continue;
    }
    if (frame.next === 0) {
      frame.next = 1;
      stack.push({ grid: frame.first, settled: true, depth: frame.depth + 1, cell: -1, first: null, second: null, next: 0 });
    } else if (frame.next === 1) {
      frame.next = 2;
      stack.push({ grid: frame.second, settled: true, depth: frame.depth + 1, cell: -1, first: null, second: null, next: 0 });
    } else {
      stack.pop();
    }
    if (work.used >= work.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Puzzle I/O.
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === undefined || s.trim() === '' || s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function renderGrid(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve the whole set, sharing one work budget across its puzzles.
// Puzzles are attempted smallest first so the cheap ones never starve; each
// puzzle's budget is its share of the work still left, so unused budget
// flows on to the harder puzzles.
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, p, cells: p.width * p.height };
});
puzzles.sort((a, b) => a.cells - b.cells);

let remainingCells = puzzles.reduce((s, q) => s + q.cells, 0);
let remainingWork = TOTAL_WORK;
for (let qi = 0; qi < puzzles.length; qi++) {
  const q = puzzles[qi];
  const proportional = Math.floor((remainingWork * q.cells) / remainingCells);
  const reserveBased = remainingWork - RESERVE_WORK * (puzzles.length - qi - 1);
  let share = Math.max(proportional, reserveBased);
  if (share < 2000) share = Math.min(2000, remainingWork);
  if (share > remainingWork) share = remainingWork;
  if (share <= 0) share = 0;
  const sol = share > 0 ? search(q.p, share) : null;
  remainingWork = TOTAL_WORK - work.used;
  remainingCells -= q.cells;
  const grid = sol ?? new Int8Array(q.p.width * q.p.height);
  mkdirSync(join(O, q.id), { recursive: true });
  writeFileSync(join(O, q.id, 'solution.txt'), renderGrid(q.p, grid));
}
