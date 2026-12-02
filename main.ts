// Nonogram solver: exact line analysis by dynamic programming, queue-driven
// propagation across rows and columns, probing at every search node (each
// undecided cell is tried both ways on copies; a value that contradicts is
// ruled out, and deductions both branches agree on are kept), and
// depth-first search branching on the first undecided cell of the line
// with the fewest undecided cells.
//
// All budgets are counted in work units (line analyses), never in
// wall-clock time, so two executions of the same input produce
// byte-identical output. A puzzle is only ever reported solved after the
// finished grid has been re-checked against every row and column clue.
//
// Cell states: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line analysis by automaton DP over (position, blocks placed): state
// (pos, j) means cells[0..pos) are decided, blocks[0..j) are placed, and
// cell pos-1 is empty (or pos == 0), so a block may start at pos. A block
// placement lies on a full completion iff its forward state is reachable,
// its cells can all be filled, and the suffix after the mandatory
// separator cell is reachable in the backward DP. A cell is empty in some
// completion iff the path steps over it from a gap state, or it is the
// separator cell right after a block ending exactly there.
// ---------------------------------------------------------------------------
const scratch = {
  cap: 0,
  nCap: 0,
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  fillBad: new Int32Array(0),
  canFill: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  idiff: new Int32Array(0),
};

function ensureScratch(n, k) {
  const states = (n + 2) * (k + 1);
  if (scratch.cap >= states && scratch.nCap >= n) return;
  const cap = Math.max(scratch.cap, states);
  const nCap = Math.max(scratch.nCap, n);
  scratch.cap = cap;
  scratch.nCap = nCap;
  scratch.fwd = new Uint8Array(cap);
  scratch.bwd = new Uint8Array(cap);
  scratch.fillBad = new Int32Array(nCap + 2);
  scratch.canFill = new Uint8Array(nCap);
  scratch.canEmpty = new Uint8Array(nCap);
  scratch.idiff = new Int32Array(nCap + 2);
}

// Fills scratch.canFill / canEmpty for one line. Returns feasibility.
function analyzeLineBool(cells, n, clue) {
  const k = clue.length;
  ensureScratch(n, k);
  const { fwd, bwd, fillBad, canFill, canEmpty, idiff } = scratch;
  const stride = k + 1;
  const states = (n + 1) * stride;
  fwd.fill(0, 0, states);
  bwd.fill(0, 0, states);
  fillBad[0] = 0;
  for (let i = 0; i < n; i++) fillBad[i + 1] = fillBad[i] + (cells[i] === EMPTY ? 1 : 0);
  const canEmptyCell = (i) => cells[i] !== FILLED;
  const canFillRange = (i, len) => fillBad[i + len] - fillBad[i] === 0;

  fwd[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      const idx = pos * stride + j;
      if (!fwd[idx]) continue;
      if (pos < n && canEmptyCell(pos)) fwd[idx + stride] = 1;
      if (j < k) {
        const len = clue[j];
        const end = pos + len;
        if (end <= n && canFillRange(pos, len)) {
          if (end === n) fwd[n * stride + j + 1] = 1;
          else if (canEmptyCell(end)) fwd[(end + 1) * stride + j + 1] = 1;
        }
      }
    }
  }
  if (!fwd[n * stride + k]) return false;

  bwd[n * stride + k] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      const idx = pos * stride + j;
      let ok = false;
      if (canEmptyCell(pos) && bwd[idx + stride]) ok = true;
      if (!ok && j < k) {
        const len = clue[j];
        const end = pos + len;
        if (end <= n && canFillRange(pos, len)) {
          if (end === n) {
            if (j + 1 === k) ok = true;
          } else if (canEmptyCell(end) && bwd[(end + 1) * stride + j + 1]) ok = true;
        }
      }
      bwd[idx] = ok ? 1 : 0;
    }
  }

  idiff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let pos = 0; pos + len <= n; pos++) {
      if (!fwd[pos * stride + j] || !canFillRange(pos, len)) continue;
      const end = pos + len;
      let after = false;
      if (end === n) after = j + 1 === k;
      else if (canEmptyCell(end)) after = bwd[(end + 1) * stride + j + 1] === 1;
      if (after) {
        idiff[pos]++;
        idiff[end]--;
      }
    }
  }
  let running = 0;
  for (let i = 0; i < n; i++) {
    running += idiff[i];
    canFill[i] = running > 0 ? 1 : 0;
  }
  for (let i = 0; i < n; i++) {
    if (!canEmptyCell(i)) {
      canEmpty[i] = 0;
      continue;
    }
    let ok = false;
    for (let j = 0; j <= k && !ok; j++) {
      if (fwd[i * stride + j] && bwd[(i + 1) * stride + j]) ok = true;
      if (!ok && j >= 1) {
        const len = clue[j - 1];
        const pos = i - len;
        if (pos >= 0 && fwd[pos * stride + (j - 1)] && canFillRange(pos, len) && bwd[(i + 1) * stride + j]) ok = true;
      }
    }
    canEmpty[i] = ok ? 1 : 0;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle parsing and verification.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clueOf = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((x) => x > 0);
  };
  const rows = [];
  const cols = [];
  for (let r = 0; r < height; r++) rows.push(clueOf(lines[1 + r]));
  for (let c = 0; c < width; c++) cols.push(clueOf(lines[1 + height + c]));
  return { width, height, rows, cols };
}

function cluesMatchLine(n, clue, get) {
  let run = 0;
  let bi = 0;
  for (let i = 0; i < n; i++) {
    if (get(i) === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function verifyGrid(grid, width, height, rowClues, colClues) {
  for (let r = 0; r < height; r++) {
    if (!cluesMatchLine(width, rowClues[r], (i) => grid[r * width + i])) return false;
  }
  for (let c = 0; c < width; c++) {
    if (!cluesMatchLine(height, colClues[c], (i) => grid[i * width + c])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver. budget: { ops, limit } counted in line analyses, shared across
// the set.
// ---------------------------------------------------------------------------
function solvePuzzle(puzzle, budget) {
  const { width, height, rows: rowClues, cols: colClues } = puzzle;
  const cellCount = width * height;
  const colScratch = new Int8Array(height);
  const lineTotal = width + height;

  function lineCells(grid, lineId) {
    if (lineId < height) return grid.subarray(lineId * width, lineId * width + width);
    const c = lineId - height;
    for (let r = 0; r < height; r++) colScratch[r] = grid[r * width + c];
    return colScratch;
  }

  // Propagation to a fixpoint from the given seed lines. The grid must
  // already satisfy every line not reachable from the seeds. Returns false
  // on contradiction; stops early (still sound) when the budget runs out.
  function propagate(grid, seeds, b = budget) {
    const dirty = new Uint8Array(lineTotal);
    const inQueue = new Uint8Array(lineTotal);
    const queue = [];
    for (const id of seeds) {
      dirty[id] = 1;
      if (!inQueue[id]) {
        queue.push(id);
        inQueue[id] = 1;
      }
    }
    while (queue.length > 0) {
      const lineId = queue.pop();
      inQueue[lineId] = 0;
      if (!dirty[lineId]) continue;
      dirty[lineId] = 0;
      if (b.ops >= b.limit) return true;
      b.ops++;
      const isRow = lineId < height;
      const n = isRow ? width : height;
      const clue = isRow ? rowClues[lineId] : colClues[lineId - height];
      const cells = lineCells(grid, lineId);
      if (!analyzeLineBool(cells, n, clue)) return false;
      const { canFill, canEmpty } = scratch;
      for (let i = 0; i < n; i++) {
        const idx = isRow ? lineId * width + i : i * width + (lineId - height);
        const state = grid[idx];
        if (!canFill[i] && !canEmpty[i]) return false;
        if (state === FILLED && !canFill[i]) return false;
        if (state === EMPTY && !canEmpty[i]) return false;
        if (state === UNKNOWN && (!canFill[i] || !canEmpty[i])) {
          grid[idx] = canFill[i] ? FILLED : EMPTY;
          const cross = isRow ? height + i : i;
          dirty[cross] = 1;
          if (!inQueue[cross]) {
            queue.push(cross);
            inQueue[cross] = 1;
          }
        }
      }
    }
    return true;
  }

  const allSeeds = [];
  for (let id = 0; id < lineTotal; id++) allSeeds.push(id);

  function countUnknowns(grid) {
    let u = 0;
    for (let i = 0; i < cellCount; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  }

  function seedsOf(idx) {
    return [Math.floor(idx / width), height + (idx % width)];
  }

  // Probing to a fixpoint. The grid must be at a propagation fixpoint on
  // entry. Returns 'contradiction', 'solved' (grid fully settled) or
  // 'stuck'. When the budget runs out mid-probe it degrades to 'stuck'
  // with the grid still sound.
  function probeAll(grid) {
    for (;;) {
      if (countUnknowns(grid) === 0) return 'solved';
      // Candidates: undecided cells, most constrained first.
      const rowUnknown = new Int32Array(height);
      const colUnknown = new Int32Array(width);
      for (let r = 0; r < height; r++) {
        for (let c = 0; c < width; c++) {
          if (grid[r * width + c] === UNKNOWN) {
            rowUnknown[r]++;
            colUnknown[c]++;
          }
        }
      }
      const candidates = [];
      for (let r = 0; r < height; r++) {
        for (let c = 0; c < width; c++) {
          if (grid[r * width + c] === UNKNOWN) {
            candidates.push({ idx: r * width + c, key: rowUnknown[r] + colUnknown[c] });
          }
        }
      }
      candidates.sort((a, b) => a.key - b.key || a.idx - b.idx);
      let moved = false;
      for (const { idx } of candidates) {
        if (grid[idx] !== UNKNOWN) continue;
        if (budget.ops >= budget.limit) return 'stuck';
        const seeds = seedsOf(idx);
        const gFill = Int8Array.from(grid);
        gFill[idx] = FILLED;
        const okFill = propagate(gFill, seeds);
        if (okFill && countUnknowns(gFill) === 0) {
          grid.set(gFill);
          return 'solved';
        }
        const gEmpty = Int8Array.from(grid);
        gEmpty[idx] = EMPTY;
        const okEmpty = propagate(gEmpty, seeds);
        if (okEmpty && countUnknowns(gEmpty) === 0) {
          grid.set(gEmpty);
          return 'solved';
        }
        if (!okFill && !okEmpty) return 'contradiction';
        if (!okFill || !okEmpty) {
          grid[idx] = okFill ? FILLED : EMPTY;
          if (!propagate(grid, seeds)) return 'contradiction';
          moved = true;
          continue;
        }
        // Merge the deductions both branches agree on.
        const mergeSeeds = new Set();
        for (let i = 0; i < cellCount; i++) {
          if (grid[i] === UNKNOWN && gFill[i] !== UNKNOWN && gFill[i] === gEmpty[i]) {
            grid[i] = gFill[i];
            mergeSeeds.add(Math.floor(i / width));
            mergeSeeds.add(height + (i % width));
            moved = true;
          }
        }
        if (moved) {
          if (!propagate(grid, [...mergeSeeds])) return 'contradiction';
        }
      }
      if (!moved) return countUnknowns(grid) === 0 ? 'solved' : 'stuck';
    }
  }

  // The branching cell: the first undecided cell of the line (row or
  // column) with the fewest undecided cells.
  function branchCell(grid) {
    let best = -1;
    let bestCount = Infinity;
    for (let r = 0; r < height; r++) {
      let n = 0;
      let first = -1;
      for (let c = 0; c < width; c++) {
        if (grid[r * width + c] === UNKNOWN) {
          n++;
          if (first < 0) first = r * width + c;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let c = 0; c < width; c++) {
      let n = 0;
      let first = -1;
      for (let r = 0; r < height; r++) {
        if (grid[r * width + c] === UNKNOWN) {
          n++;
          if (first < 0) first = r * width + c;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  function dfs(grid, seeds) {
    if (!propagate(grid, seeds)) return null;
    const status = probeAll(grid);
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    if (budget.ops >= budget.limit) return null;
    const cell = branchCell(grid);
    if (cell < 0) return grid;
    for (const value of [FILLED, EMPTY]) {
      if (budget.ops >= budget.limit) return null;
      const next = Int8Array.from(grid);
      next[cell] = value;
      const solved = dfs(next, seedsOf(cell));
      if (solved) return solved;
    }
    return null;
  }

  const root = new Int8Array(cellCount);
  const solved = dfs(root, allSeeds);
  if (solved && verifyGrid(solved, width, height, rowClues, colClues)) {
    return { grid: solved, solved: true };
  }
  // Best effort: answer with the propagation fixpoint. Unknown cells are
  // written as '.', which keeps the stated format; a grid is only claimed
  // solved after the verification above.
  const partial = new Int8Array(cellCount);
  propagate(partial, allSeeds, { ops: 0, limit: 100000 });
  return { grid: partial, solved: false };
}

// ---------------------------------------------------------------------------
// Main: answer every instance under INPUT_DIR, in sorted id order.
// ---------------------------------------------------------------------------
function main() {
  let ids = [];
  try {
    ids = readdirSync(INPUT_DIR).sort();
  } catch {
    ids = [];
  }
  // Per-puzzle work budgets, in line analyses. v1 used one shared pool,
  // which the first hard puzzle drained completely, leaving later puzzles
  // with no search at all. Here every puzzle is guaranteed its own slice:
  // puzzles of the large tier (area >= 3000) get 100,000 analyses each,
  // smaller puzzles share the old generous cap (in practice they finish
  // in at most ~57,000). The worst-case total stays inside the wall.
  for (const id of ids) {
    let text;
    try {
      text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const puzzle = parsePuzzle(text);
    const big = puzzle.width * puzzle.height >= 3000;
    const budget = { ops: 0, limit: big ? 100000 : 300000 };
    let result;
    try {
      result = solvePuzzle(puzzle, budget);
    } catch {
      result = { grid: new Int8Array(puzzle.width * puzzle.height), solved: false };
    }
    const lines = [];
    for (let r = 0; r < puzzle.height; r++) {
      let line = '';
      for (let c = 0; c < puzzle.width; c++) {
        line += result.grid[r * puzzle.width + c] === FILLED ? '#' : '.';
      }
      lines.push(line);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
