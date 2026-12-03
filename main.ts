// Nonogram solver: exact DP line solving to a fixed point, then backtracking
// search that branches on whole lines (fewest placements first) with cell
// branching as fallback. Deterministic: budgets are counted in units of work,
// never wall-clock time, so two runs write identical bytes.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
// Local test: MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Branch on a whole line when it has at most this many consistent placements.
const ENUM_MAX = 32;
// Placement-count cap used when picking the branching line.
const COUNT_CAP = 129;

class BudgetOut extends Error {}

class Solver {
  constructor(W, H, rows, cols, budget) {
    this.W = W;
    this.H = H;
    this.rows = rows; // clues per row, length H
    this.cols = cols; // clues per col, length W
    this.budget = budget;
    this.work = 0; // counted line-solve units; deterministic budget
    this.bestGrid = null;
    this.bestUnknown = Infinity;
    const N = Math.max(W, H);
    const K = Math.max(...rows.map((c) => c.length), ...cols.map((c) => c.length));
    this.N = N;
    this.K = K;
    // Reused DP scratch, sized (K+1) x (N+1).
    const S = (K + 1) * (N + 1);
    this.pref = new Uint8Array(S);
    this.suf = new Uint8Array(S);
    this.pref2 = new Uint8Array(S);
    this.suf2 = new Uint8Array(S);
    this.cnt = new Float64Array(S);
    this.filledPref = new Int32Array(N + 1);
    this.emptyPref = new Int32Array(N + 1);
    this.diff = new Int32Array(N + 1);
    this.vals = new Int8Array(N);
    this.out = new Int8Array(N);
    this.canFill = new Uint8Array(N);
    this.canEmpty = new Uint8Array(N);
    this.lineBuf = new Int8Array(N);
    // Propagation worklist: a reused growable array (a fixed-size typed
    // array would silently drop pushes once lines re-enqueue past it).
    this.qArr = [];
    this.dirty = new Uint8Array(H + W);
  }

  useWork(n) {
    this.work += n;
    if (this.work > this.budget) throw new BudgetOut();
  }

  // Exact line solve. vals: Int8Array length n (0/1/2). b: clue array.
  // out: Int8Array length n, receives deduced values (0 = still unknown).
  // Returns -1 contradiction, else number of cells newly determined.
  solveLine(vals, b, out, n) {
    this.useWork(1);
    const k = b.length;
    const stride = this.N + 1;
    const { pref, suf, pref2, suf2, filledPref, emptyPref, diff } = this;
    filledPref[0] = 0;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (vals[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (vals[i] === EMPTY ? 1 : 0);
    }
    const fillable = (a, c) => emptyPref[c] - emptyPref[a] === 0;
    const noFilled = (a, c) => filledPref[c] - filledPref[a] === 0;
    // pref[j][i]: first j blocks in [0..i) with cell i-1 empty (or i==0, j==0).
    for (let i = 0; i <= n; i++) pref[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const bj = b[j - 1];
      const rowJ = j * stride;
      const rowJm = (j - 1) * stride;
      pref[rowJ] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (vals[i - 1] !== FILLED && pref[rowJ + i - 1]) v = 1;
        else {
          const s = i - 1 - bj;
          if (s >= 0 && vals[i - 1] !== FILLED && fillable(s, i - 1) && pref[rowJm + s]) v = 1;
        }
        pref[rowJ + i] = v;
      }
    }
    // suf[j][i]: last j blocks in [i..n) with cell i empty (or i==n, j==0).
    for (let i = 0; i <= n; i++) suf[i] = noFilled(i, n) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const bj = b[k - j];
      const rowJ = j * stride;
      const rowJm = (j - 1) * stride;
      suf[rowJ + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (vals[i] !== FILLED && suf[rowJ + i + 1]) v = 1;
        else {
          const e = i + 1 + bj;
          if (e <= n && vals[i] !== FILLED && fillable(i + 1, e) && suf[rowJm + e]) v = 1;
        }
        suf[rowJ + i] = v;
      }
    }
    // pref2[j][i]: first j blocks in [0..i) (last may end at i-1).
    // suf2[j][i]: last j blocks in [i..n) (first may start at i).
    for (let j = 0; j <= k; j++) {
      const rowJ = j * stride;
      for (let i = 0; i <= n; i++) pref2[rowJ + i] = pref[rowJ + i];
      for (let i = 0; i <= n; i++) suf2[rowJ + i] = suf[rowJ + i];
    }
    for (let j = 1; j <= k; j++) {
      const bj = b[j - 1];
      const rowJ = j * stride;
      const rowJm = (j - 1) * stride;
      for (let i = bj; i <= n; i++) {
        if (!pref2[rowJ + i] && pref[rowJm + i - bj] && fillable(i - bj, i)) pref2[rowJ + i] = 1;
      }
      const bk = b[k - j];
      for (let i = 0; i + bk <= n; i++) {
        if (!suf2[rowJ + i] && suf[rowJm + i + bk] && fillable(i, i + bk)) suf2[rowJ + i] = 1;
      }
    }
    if (!pref2[k * stride + n]) return -1; // no placement at all
    // canFill via difference array over block placements.
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const bj = b[j];
      const rowP = j * stride;
      const rowS = (k - j - 1) * stride;
      for (let s = 0; s + bj <= n; s++) {
        if (pref[rowP + s] && suf[rowS + s + bj] && fillable(s, s + bj)) {
          diff[s]++;
          diff[s + bj]--;
        }
      }
    }
    let run = 0;
    let changed = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      const cf = run > 0;
      let ce = false;
      for (let j = 0; j <= k; j++) {
        if (pref2[j * stride + p] && suf2[(k - j) * stride + p + 1]) { ce = true; break; }
      }
      let v;
      if (cf && !ce) v = FILLED;
      else if (!cf && ce) v = EMPTY;
      else if (!cf && !ce) return -1;
      else v = vals[p];
      out[p] = v;
      if (v !== UNKNOWN && v !== vals[p]) changed++;
    }
    return changed;
  }

  // Count consistent placements of a line, capped at cap.
  countPlacements(vals, b, n, cap) {
    this.useWork(1);
    const k = b.length;
    const stride = this.N + 1;
    const { cnt, filledPref, emptyPref } = this;
    filledPref[0] = 0;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (vals[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (vals[i] === EMPTY ? 1 : 0);
    }
    const fillable = (a, c) => emptyPref[c] - emptyPref[a] === 0;
    const noFilled = (a, c) => filledPref[c] - filledPref[a] === 0;
    if (k === 0) return noFilled(0, n) ? 1 : 0;
    for (let i = 0; i <= n; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j < k; j++) {
      const bj = b[j - 1];
      const rowJ = j * stride;
      const rowJm = (j - 1) * stride;
      cnt[rowJ] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (vals[i - 1] !== FILLED) v += cnt[rowJ + i - 1];
        const s = i - 1 - bj;
        if (s >= 0 && vals[i - 1] !== FILLED && fillable(s, i - 1)) v += cnt[rowJm + s];
        cnt[rowJ + i] = v > cap ? cap : v;
      }
    }
    // Total: last block at [s, s+b), prefix counted, tail non-filled.
    const blast = b[k - 1];
    const rowKm = (k - 1) * stride;
    let total = 0;
    for (let s = 0; s + blast <= n; s++) {
      if (fillable(s, s + blast) && noFilled(s + blast, n)) {
        total += cnt[rowKm + s];
        if (total >= cap) return cap;
      }
    }
    return total;
  }

  // Enumerate all consistent placements of a line (only called when the
  // count is small). cb receives an Int8Array of length n (1/2 only).
  // Correctness note: the prefix blocks are already fixed when choosing the
  // next one, so an existential prefix table would wrongly admit a witness
  // that places an earlier block elsewhere. Instead check directly that
  // every gap cell before the chosen start holds no known-filled cell, and
  // use the suffix table (still existential, the suffix is unchosen) for
  // the remaining blocks.
  enumerate(vals, b, n, cb) {
    const k = b.length;
    const { suf, filledPref, emptyPref } = this;
    const stride = this.N + 1;
    filledPref[0] = 0;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (vals[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (vals[i] === EMPTY ? 1 : 0);
    }
    const fillable = (a, c) => emptyPref[c] - emptyPref[a] === 0;
    const noFilled = (a, c) => filledPref[c] - filledPref[a] === 0;
    for (let i = 0; i <= n; i++) suf[i] = noFilled(i, n) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const bj = b[k - j];
      const rowJ = j * stride;
      const rowJm = (j - 1) * stride;
      suf[rowJ + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (vals[i] !== FILLED && suf[rowJ + i + 1]) v = 1;
        else {
          const e = i + 1 + bj;
          if (e <= n && vals[i] !== FILLED && fillable(i + 1, e) && suf[rowJm + e]) v = 1;
        }
        suf[rowJ + i] = v;
      }
    }
    const placement = new Int8Array(n).fill(EMPTY);
    const rec = (j, prevEnd) => {
      if (j === k) {
        if (!noFilled(prevEnd + 1, n)) return;
        this.useWork(1);
        cb(placement.slice());
        return;
      }
      const bj = b[j];
      const rowS = (k - j - 1) * stride;
      const lo = j === 0 ? 0 : prevEnd + 2;
      for (let s = lo; s + bj <= n; s++) {
        if (!noFilled(prevEnd + 1, s)) continue;
        if (!fillable(s, s + bj)) continue;
        if (!suf[rowS + s + bj]) continue;
        for (let p = s; p < s + bj; p++) placement[p] = FILLED;
        rec(j + 1, s + bj - 1);
        for (let p = s; p < s + bj; p++) placement[p] = EMPTY;
      }
    };
    rec(0, -1);
  }

  // Read a line's current values from grid into this.vals; returns length.
  readLine(grid, id) {
    const { W, H } = this;
    if (id < H) {
      const y = id;
      const base = y * W;
      for (let x = 0; x < W; x++) this.vals[x] = grid[base + x];
      return W;
    }
    const x = id - H;
    for (let y = 0; y < H; y++) this.vals[y] = grid[y * W + x];
    return H;
  }

  lineClue(id) {
    return id < this.H ? this.rows[id] : this.cols[id - this.H];
  }

  // Propagate grid to a fixed point. queueInit: array of line ids to start
  // from (all lines when empty). Returns false on contradiction.
  propagate(grid, queueInit) {
    const { W, H } = this;
    const total = H + W;
    let head = 0;
    const { dirty, qArr: queue } = this;
    queue.length = 0;
    for (let i = 0; i < total; i++) dirty[i] = 0;
    const push = (id) => {
      if (!dirty[id]) { dirty[id] = 1; queue.push(id); }
    };
    if (queueInit.length === 0) {
      for (let i = 0; i < total; i++) push(i);
    } else {
      for (const id of queueInit) push(id);
    }
    while (head < queue.length) {
      const id = queue[head++];
      dirty[id] = 0;
      const n = this.readLine(grid, id);
      const changed = this.solveLine(this.vals, this.lineClue(id), this.out, n);
      if (changed < 0) return false;
      if (changed > 0) {
        if (id < H) {
          const y = id;
          const base = y * W;
          for (let x = 0; x < W; x++) {
            if (this.out[x] !== UNKNOWN && this.out[x] !== grid[base + x]) {
              grid[base + x] = this.out[x];
              push(H + x);
            }
          }
        } else {
          const x = id - H;
          for (let y = 0; y < H; y++) {
            if (this.out[y] !== UNKNOWN && this.out[y] !== grid[y * W + x]) {
              grid[y * W + x] = this.out[y];
              push(y);
            }
          }
        }
      }
    }
    return true;
  }

  countUnknown(grid) {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  }

  noteBest(grid) {
    const u = this.countUnknown(grid);
    if (u < this.bestUnknown) {
      this.bestUnknown = u;
      this.bestGrid = grid.slice();
    }
  }

  // Depth-first search; grid is already propagated. Returns a solved grid
  // or null. Throws BudgetOut when the work budget is exhausted.
  search(grid) {
    this.noteBest(grid);
    if (this.bestUnknown === 0) return grid;
    const { W, H } = this;
    // Branch on the first line (rows top to bottom, then columns) that
    // still has unknown cells: a coherent frontier, so column constraints
    // accumulate and contradictions surface early. (Measured: far cheaper
    // than picking the globally fewest-placement line on this puzzle family.)
    let bestId = -1;
    let bestCount = Infinity;
    let bestVals = null;
    let bestN = 0;
    for (let id = 0; id < H + W; id++) {
      const n = this.readLine(grid, id);
      let hasUnknown = false;
      for (let p = 0; p < n; p++) if (this.vals[p] === UNKNOWN) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      const c = this.countPlacements(this.vals, this.lineClue(id), n, COUNT_CAP);
      bestId = id;
      bestCount = c;
      bestVals = this.vals.slice(0, n);
      bestN = n;
      break;
    }
    if (bestId === -1) return null; // no branchable line but unsolved (should not happen)
    const isRow = bestId < H;
    if (bestCount <= ENUM_MAX) {
      const placements = [];
      this.enumerate(bestVals, this.lineClue(bestId), bestN, (pl) => placements.push(pl));
      for (const placement of placements) {
        const g2 = grid.slice();
        if (isRow) {
          const y = bestId;
          const base = y * W;
          for (let x = 0; x < W; x++) g2[base + x] = placement[x];
        } else {
          const x = bestId - H;
          for (let y = 0; y < H; y++) g2[y * W + x] = placement[y];
        }
        const init = [];
        if (isRow) for (let x = 0; x < W; x++) init.push(H + x);
        else for (let y = 0; y < H; y++) init.push(y);
        if (this.propagate(g2, init)) {
          const r = this.search(g2);
          if (r) return r;
        }
      }
      return null;
    }
    // Fallback: try the first unknown cell of the chosen line both ways.
    let cell = -1;
    if (isRow) {
      const y = bestId;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) { cell = base + x; break; }
    } else {
      const x = bestId - H;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { cell = y * W + x; break; }
    }
    if (cell < 0) return null;
    const x = cell % W;
    const y = (cell / W) | 0;
    const okGrids = [];
    for (const v of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[cell] = v;
      if (this.propagate(g2, [y, H + x])) {
        if (this.countUnknown(g2) === 0) return g2;
        okGrids.push(g2);
      }
    }
    if (okGrids.length === 0) return null;
    if (okGrids.length === 1) return this.search(okGrids[0]);
    for (const g2 of okGrids) {
      const r = this.search(g2);
      if (r) return r;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H); // all UNKNOWN
    try {
      if (!this.propagate(grid, [])) return { grid, solved: false, exhausted: false };
      const r = this.search(grid);
      if (r) return { grid: r, solved: true, exhausted: false };
      return { grid: this.bestGrid ?? grid, solved: false, exhausted: false };
    } catch (e) {
      if (e instanceof BudgetOut) return { grid: this.bestGrid ?? grid, solved: false, exhausted: true };
      throw e;
    }
  }
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function budgetFor(cells) {
  const perCell = Number(process.env.MAKEFUN_BUDGET_PER_CELL ?? '0');
  if (perCell > 0) return Math.floor(perCell * cells);
  if (cells <= 900) return 30000;
  if (cells <= 2600) return 200000;
  return 50000;
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    // Work budget scales with puzzle size (counted work units, never wall
    // time, so two runs agree). Small puzzles solve in <1k units; the
    // 40-50 tier gets room for a borderline case; the 60-70 tier gets a
    // capped share so a hard set cannot eat the whole 60 s wall.
    const cells = p.width * p.height;
    const budget = budgetFor(cells);
    const solver = new Solver(p.width, p.height, p.rows, p.cols, budget);
    const { grid, solved } = solver.solve();
    const out = [];
    for (let y = 0; y < p.height; y++) {
      let line = '';
      for (let x = 0; x < p.width; x++) line += grid[y * p.width + x] === FILLED ? '#' : '.';
      out.push(line);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
    if (process.env.MAKEFUN_VERBOSE) {
      console.error(`${id}: ${p.width}x${p.height} solved=${solved} work=${solver.work} unknown=${solver.bestUnknown}`);
    }
  }
}

main();
