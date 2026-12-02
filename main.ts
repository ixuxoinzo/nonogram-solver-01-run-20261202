// Nonogram solver, written from scratch for make.fun nonogram-solver-01.
// Strategy: exact line solving by forward/backward DP over clue placements,
// iterated row/column propagation to a fixed point, then depth-first search
// branching on the whole placement set of the most constrained line
// (fewest consistent placements), with a deterministic work budget per
// puzzle (counted in line solves, never the wall clock, so two runs agree
// byte for byte). Unsolved puzzles still emit a well-formed grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget: line-solve calls allowed per puzzle, scaled by puzzle size.
// Chosen so the whole practice set finishes well inside the 60 s wall
// with margin for slower server hardware. Small puzzles solve in under
// a thousand work units; the medium tier needs up to ~80k for probing.
function budgetFor(cells) {
  if (cells <= 800) return 20000;
  if (cells <= 2600) return 110000;
  return 30000;
}

class Solver {
  constructor(width, height, rows, cols) {
    this.W = width;
    this.H = height;
    this.rows = rows;
    this.cols = cols;
    this.nLines = height + width;
    this.maxLen = Math.max(width, height);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    this.S = maxK + 1; // stride for DP tables (pos * S + blocksPlaced)
    const sz = (this.maxLen + 1) * this.S;
    this.F = new Uint8Array(sz);
    this.B = new Uint8Array(sz);
    this.C = new Float64Array(sz * 2);
    this.line = new Int8Array(this.maxLen);
    this.emptyPref = new Int32Array(this.maxLen + 1);
    this.filledPref = new Int32Array(this.maxLen + 1);
    this.diff = new Int32Array(this.maxLen + 1);
    this.work = 0;
    this.budget = 0;
    this.out = false; // budget exhausted
  }

  clueOf(isRow, idx) {
    return isRow ? this.rows[idx] : this.cols[idx - this.H];
  }
  lenOf(isRow, idx) {
    return isRow ? this.W : this.H;
  }
  // Copy a line out of grid into this.line; return its length.
  readLine(grid, isRow, idx) {
    const n = this.lenOf(isRow, idx);
    if (isRow) {
      const base = idx * this.W;
      for (let i = 0; i < n; i++) this.line[i] = grid[base + i];
    } else {
      const x = idx - this.H;
      for (let y = 0; y < n; y++) this.line[y] = grid[y * this.W + x];
    }
    return n;
  }
  // Write this.line back into grid; enqueue perpendicular lines for cells
  // that changed. Returns number of changed cells.
  writeLine(grid, isRow, idx, queue, inQ) {
    const n = this.lenOf(isRow, idx);
    let changed = 0;
    if (isRow) {
      const base = idx * this.W;
      for (let i = 0; i < n; i++) {
        if (grid[base + i] !== this.line[i]) {
          grid[base + i] = this.line[i];
          changed++;
          const lid = this.H + i;
          if (!inQ[lid]) { inQ[lid] = 1; queue.push(lid); }
        }
      }
    } else {
      const x = idx - this.H;
      for (let y = 0; y < n; y++) {
        if (grid[y * this.W + x] !== this.line[y]) {
          grid[y * this.W + x] = this.line[y];
          changed++;
          const lid = y;
          if (!inQ[lid]) { inQ[lid] = 1; queue.push(lid); }
        }
      }
    }
    return changed;
  }

  // Exact line solve on this.line (length n, clue). Writes forced cells
  // into this.line. Returns 1 if anything changed, 0 if unchanged,
  // -1 on contradiction. Forward/backward placement DP:
  // F[j][i] = first j blocks fit in line[0..i), B[j][i] = blocks j.. fit
  // in line[i..n). A block starting at s is anchored on F[j][s-1] (the
  // cell s-1 is its separator), so a block ending exactly at i is a
  // valid prefix ending at i.
  solveLineInPlace(clue, n) {
    const Ln = n + 1;
    const F = this.F;
    const B = this.B;
    const line = this.line;
    const m = clue.length;
    this.emptyPref[0] = 0;
    this.filledPref[0] = 0;
    for (let i = 0; i < n; i++) {
      this.emptyPref[i + 1] = this.emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledPref[i + 1] = this.filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => this.emptyPref[b] - this.emptyPref[a] === 0;
    const noFilled = (a, b) => this.filledPref[b] - this.filledPref[a] === 0;
    F.fill(0, 0, (m + 1) * Ln);
    B.fill(0, 0, (m + 1) * Ln);
    for (let i = 0; i <= n; i++) F[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= m; j++) {
      const len = clue[j - 1];
      const base = j * Ln;
      const pbase = (j - 1) * Ln;
      for (let i = 0; i <= n; i++) {
        let ok = 0;
        if (i > 0 && F[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
        if (!ok && i >= len && noEmpty(i - len, i)) {
          const s = i - len;
          if (j === 1) ok = F[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && F[pbase + s - 1]) ok = 1;
        }
        F[base + i] = ok;
      }
    }
    if (!F[m * Ln + n]) return -1;
    for (let i = 0; i <= n; i++) B[m * Ln + i] = noFilled(i, n) ? 1 : 0;
    for (let j = m - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * Ln;
      const nbase = (j + 1) * Ln;
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && B[base + i + 1]) ok = 1;
        if (!ok) {
          const e = i + len;
          if (e <= n && noEmpty(i, e)) {
            if (j === m - 1) ok = B[m * Ln + e] ? 1 : 0;
            else if (e < n && line[e] !== FILLED && B[nbase + e + 1]) ok = 1;
          }
        }
        B[base + i] = ok;
      }
    }
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < m; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= n; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? F[s] === 1 : s >= 1 && line[s - 1] !== FILLED && F[j * Ln + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === m - 1 ? B[m * Ln + e] === 1 : e < n && line[e] !== FILLED && B[(j + 1) * Ln + e + 1] === 1;
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let changed = 0;
    let run = 0;
    for (let pos = 0; pos < n; pos++) {
      run += diff[pos];
      const canF = run > 0;
      let canE = false;
      if (line[pos] !== FILLED) {
        for (let j = 0; j <= m; j++) {
          if (F[j * Ln + pos] && B[j * Ln + pos + 1]) { canE = true; break; }
        }
      }
      if (!canF && !canE) return -1;
      if (canF && !canE && line[pos] !== FILLED) { line[pos] = FILLED; changed++; }
      else if (canE && !canF && line[pos] !== EMPTY) { line[pos] = EMPTY; changed++; }
    }
    return changed ? 1 : 0;
  }

  // Number of placements of clue consistent with this.line (capped).
  // State machine over positions: afterBlock=1 means the previous cell
  // was a block's last cell, so the next cell must be its separator.
  countPlacements(clue, n, cap) {
    const line = this.line;
    const m = clue.length;
    this.emptyPref[0] = 0;
    for (let i = 0; i < n; i++) this.emptyPref[i + 1] = this.emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    const noEmpty = (a, b) => this.emptyPref[b] - this.emptyPref[a] === 0;
    // cnt[pos][j][after] flattened: ((pos*(m+1)+j)*2+after)
    const C = this.C;
    C.fill(0, 0, (n + 1) * (m + 1) * 2);
    C[0] = 1; // pos 0, j 0, after 0
    const W = (m + 1) * 2;
    for (let pos = 0; pos < n; pos++) {
      for (let j = 0; j <= m; j++) {
        for (let after = 0; after <= 1; after++) {
          const v = C[pos * W + j * 2 + after];
          if (!v) continue;
          if (after === 1) {
            if (line[pos] !== FILLED) {
              const idx = (pos + 1) * W + j * 2;
              const nv = C[idx] + v;
              C[idx] = nv > cap ? cap : nv;
            }
            continue;
          }
          if (line[pos] !== FILLED) {
            const idx = (pos + 1) * W + j * 2;
            const nv = C[idx] + v;
            C[idx] = nv > cap ? cap : nv;
          }
          if (j < m) {
            const len = clue[j];
            const end = pos + len;
            if (end <= n && noEmpty(pos, end)) {
              const idx = end * W + (j + 1) * 2 + 1;
              const nv = C[idx] + v;
              C[idx] = nv > cap ? cap : nv;
            }
          }
        }
      }
    }
    let total = C[n * W + m * 2] + C[n * W + m * 2 + 1];
    return total > cap ? cap : total;
  }

  // Enumerate all placements of clue consistent with this.line into `out`
  // (each an Int8Array of length n). Deterministic order: block-first.
  enumPlacements(clue, n, out) {
    const line = this.line;
    const m = clue.length;
    const cur = new Int8Array(n);
    const emptyPref = this.emptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const rec = (pos, j, after) => {
      if (pos === n) {
        if (j === m) out.push(cur.slice());
        return;
      }
      if (after === 1) {
        if (line[pos] === FILLED) return;
        cur[pos] = EMPTY;
        rec(pos + 1, j, 0);
        return;
      }
      if (j === m) {
        if (line[pos] === FILLED) return;
        cur[pos] = EMPTY;
        rec(pos + 1, j, 0);
        return;
      }
      const len = clue[j];
      const end = pos + len;
      if (end <= n && noEmpty(pos, end)) {
        for (let i = pos; i < end; i++) cur[i] = FILLED;
        // rec(end, j+1, 1): position end is the separator cell after
        // the block (or the end of the line, handled by pos===n).
        rec(end, j + 1, 1);
      }
      if (line[pos] !== FILLED) {
        cur[pos] = EMPTY;
        rec(pos + 1, j, 0);
      }
    };
    rec(0, 0, 0);
  }

  // Propagate grid to a fixed point. `initial` is the list of line ids to
  // start from (null = all lines). Returns 'solved' | 'stuck' |
  // 'contradiction' | 'budget'. Mutates grid.
  propagate(grid, initial) {
    const queue = [];
    const inQ = new Uint8Array(this.nLines);
    const seed = initial ?? Array.from({ length: this.nLines }, (_, i) => i);
    for (const lid of seed) {
      if (!inQ[lid]) { inQ[lid] = 1; queue.push(lid); }
    }
    let head = 0;
    while (head < queue.length) {
      const lid = queue[head++];
      inQ[lid] = 0;
      if (this.work >= this.budget) { this.out = true; return 'budget'; }
      this.work++;
      const isRow = lid < this.H;
      const n = this.readLine(grid, isRow, lid);
      const r = this.solveLineInPlace(this.clueOf(isRow, lid), n);
      if (r === -1) return 'contradiction';
      if (r === 1) this.writeLine(grid, isRow, lid, queue, inQ);
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  // One trial: set cell to value on a copy and propagate from its
  // row and column only. Returns {status, grid}.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    const status = this.propagate(g, [y, this.H + x]);
    return { status, grid: g };
  }

  // Probing, in place on grid: line solving, then each unknown cell
  // tried both ways. A value that contradicts is ruled out (the other
  // trial's whole grid, with everything its propagation forced, is
  // kept); cells both trials agree on are set; repeat until a full
  // pass moves nothing. Returns 'solved' | 'stuck' | 'contradiction' |
  // 'budget'. Standard technique, implemented here from scratch.
  probe(grid) {
    const st = this.propagate(grid);
    if (st !== 'stuck') return st;
    for (let pass = 0; pass < 100 && !this.out; pass++) {
      let moved = false;
      const cells = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.out) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        if (a.status === 'budget') return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction') { grid.set(b.grid); moved = true; continue; }
        if (b.status === 'contradiction') { grid.set(a.grid); moved = true; continue; }
        // Intersection: cells both trials agree on.
        const dirty = [];
        const seen = new Uint8Array(this.nLines);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            const y = (i / this.W) | 0;
            const x = i % this.W;
            if (!seen[y]) { seen[y] = 1; dirty.push(y); }
            if (!seen[this.H + x]) { seen[this.H + x] = 1; dirty.push(this.H + x); }
          }
        }
        if (dirty.length > 0) {
          const st2 = this.propagate(grid, dirty);
          if (st2 !== 'stuck') return st2;
          moved = true;
        }
      }
      if (!moved) break;
    }
    return this.out ? 'budget' : 'stuck';
  }

  isSolved(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // Depth-first search. Returns a solved grid or null.
  search(grid, depth) {
    const status = this.propagate(grid);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    if (this.out) return null;
    // Probe at the root, and at deeper nodes once few cells are left.
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    if (depth === 0 || unk <= 120) {
      const ps = this.probe(grid);
      if (ps === 'solved') return grid;
      if (ps !== 'stuck') return null;
    }
    // Pick the line with the fewest consistent placements (>1).
    let bestLid = -1;
    let bestCount = Infinity;
    let bestUnknown = Infinity;
    for (let lid = 0; lid < this.nLines; lid++) {
      const isRow = lid < this.H;
      const n = this.readLine(grid, isRow, lid);
      let u = 0;
      for (let i = 0; i < n; i++) if (this.line[i] === UNKNOWN) u++;
      if (u === 0) continue;
      const cnt = this.countPlacements(this.clueOf(isRow, lid), n, 4096);
      if (cnt < 2) continue; // 0 = contradiction (should not happen), 1 = would have been forced
      if (cnt < bestCount || (cnt === bestCount && u < bestUnknown)) {
        bestCount = cnt; bestLid = lid; bestUnknown = u;
        if (cnt === 2) break;
      }
    }
    if (bestLid === -1) {
      // No line has >1 placement but cells are unknown: fall back to
      // branching on the first unknown cell of the most constrained line.
      let cell = -1;
      let fewest = Infinity;
      for (let lid = 0; lid < this.nLines; lid++) {
        const isRow = lid < this.H;
        const n = this.readLine(grid, isRow, lid);
        let u = 0;
        let first = -1;
        for (let i = 0; i < n; i++) if (this.line[i] === UNKNOWN) { u++; if (first < 0) first = i; }
        if (u > 0 && u < fewest) {
          fewest = u;
          cell = isRow ? lid * this.W + first : first * this.W + (lid - this.H);
        }
      }
      if (cell < 0) return null;
      for (const val of [FILLED, EMPTY]) {
        if (this.out) return null;
        const child = grid.slice();
        child[cell] = val;
        const res = this.search(child, depth + 1);
        if (res) return res;
      }
      return null;
    }
    const isRow = bestLid < this.H;
    const n = this.readLine(grid, isRow, bestLid);
    if (bestCount <= 256) {
      // Branch on whole line placements.
      const placements = [];
      this.enumPlacements(this.clueOf(isRow, bestLid), n, placements);
      for (const p of placements) {
        if (this.out) return null;
        const child = grid.slice();
        if (isRow) {
          const base = bestLid * this.W;
          for (let i = 0; i < n; i++) child[base + i] = p[i];
        } else {
          const x = bestLid - this.H;
          for (let y = 0; y < n; y++) child[y * this.W + x] = p[y];
        }
        const res = this.search(child, depth + 1);
        if (res) return res;
      }
      return null;
    }
    // Too many placements: branch on a single cell of that line.
    // Pick the first unknown cell of the line; try FILLED first (puzzles
    // are dense, ~50%+ filled), then EMPTY.
    let cell = -1;
    for (let i = 0; i < n; i++) if (this.line[i] === UNKNOWN) { cell = i; break; }
    if (cell === -1) return null;
    for (const val of [FILLED, EMPTY]) {
      if (this.out) return null;
      const child = grid.slice();
      if (isRow) child[bestLid * this.W + cell] = val;
      else child[cell * this.W + (bestLid - this.H)] = val;
      const res = this.search(child, depth + 1);
      if (res) return res;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    this.budget = budgetFor(this.W * this.H);
    this.work = 0;
    this.out = false;
    const solved = this.search(grid, 0);
    if (solved) return solved;
    // Budget exhausted or (should not happen) no solution: fall back to
    // the propagated partial grid so the output is still well-formed.
    const partial = new Int8Array(this.W * this.H);
    this.work = 0;
    this.out = false;
    this.budget = 20000;
    this.propagate(partial);
    return partial;
  }
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

for (const id of readdirSync(I).sort()) {
  const { width, height, rows, cols } = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(width, height, rows, cols);
  const grid = solver.solve();
  const outLines = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    outLines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), outLines.join('\n') + '\n');
}
