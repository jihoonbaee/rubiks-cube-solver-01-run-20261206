// Sol rank1 experiment: unchanged v5 incumbent schedule plus 210000000 rootarenafastprefix nodes.
// Sol: deterministic symmetry-coordinate two-phase search with left premoves.
// Runtime data comes only from cube.txt; every table is generated from BASIC.
// The MIT cubie model and its attribution are in cube.mjs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { BASIC, Cube } from './cube.mjs';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const memory = new WebAssembly.Memory({initial:4096,maximum:4096});
let heap = 65536;
function alloc(Type,n) {
  heap = (heap + 7) & ~7;
  const out = new Type(memory.buffer,heap,n); heap += n * Type.BYTES_PER_ELEMENT;
  if(heap > memory.buffer.byteLength)throw new Error('kernel memory capacity');
  return out;
}
const NODE_BUDGET = 140000000;
const SYM_DEPTH = 8;
const FACES = 'URFDLB';
const ALL = Array.from({ length: 18 }, (_, i) => i);
const FACE = ALL.map((m) => (m / 3) | 0);
const P2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_P2 = new Uint8Array(18);
for (const m of P2) IN_P2[m] = 1;
const NEXT = Array.from({ length: 7 }, (_, f) => ALL.filter((m) => FACE[m] !== f && FACE[m] !== f - 3));
const NEXT2 = NEXT.map((moves) => P2.map((m, i) => moves.includes(m) ? i : -1).filter((i) => i >= 0));
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const AXES = [[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3], [2, 0, 1, 5, 3, 4]];

function identity() {
  return { cp: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]), co: new Int8Array(8), ep: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), eo: new Int8Array(12) };
}
function multiply(a, b, out) {
  for (let i = 0; i < 8; i++) { out.cp[i] = a.cp[b.cp[i]]; out.co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { out.ep[i] = a.ep[b.ep[i]]; out.eo[i] = a.eo[b.ep[i]] ^ b.eo[i]; }
}
function inverse(s) {
  const out = identity();
  for (let i = 0; i < 8; i++) { out.cp[s.cp[i]] = i; out.co[s.cp[i]] = (3 - s.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { out.ep[s.ep[i]] = i; out.eo[s.ep[i]] = s.eo[i]; }
  return out;
}
const TURNS = [];
for (let f = 0; f < 6; f++) {
  let s = identity();
  for (let p = 0; p < 3; p++) { const out = identity(); multiply(s, BASIC[f], out); TURNS.push(out); s = out; }
}
function rank(a, count = a.length) {
  let r = 0;
  for (let i = 0; i < count; i++) { let n = 0; for (let j = i + 1; j < count; j++) if (a[j] < a[i]) n++; r += n * FACT[count - i - 1]; }
  return r;
}
function unrank(r, n, out) {
  const available = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < n; i++) { const w = FACT[n - i - 1]; out[i] = available.splice((r / w) | 0, 1)[0]; r %= w; }
}
function twist(s) { let n = 0; for (let i = 0; i < 7; i++) n = n * 3 + s.co[i]; return n; }
function flip(s) { let n = 0; for (let i = 0; i < 11; i++) n = n * 2 + s.eo[i]; return n; }
function setTwist(n, s) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { s.co[i] = n % 3; sum += s.co[i]; n = (n / 3) | 0; }
  s.co[7] = (3 - sum % 3) % 3;
}
function setFlip(n, s) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) { s.eo[i] = n & 1; sum ^= s.eo[i]; n >>= 1; }
  s.eo[11] = sum;
}
const MASKS = [];
const MASK_RANK = new Int16Array(4096);
for (let mask = 0; mask < 4096; mask++) {
  let bits = 0; for (let x = mask; x; x &= x - 1) bits++;
  if (bits === 4) { MASK_RANK[mask] = MASKS.length; MASKS.push(mask); }
}
function slice(s) { let mask = 0; for (let i = 0; i < 12; i++) if (s.ep[i] >= 8) mask |= 1 << i; return MASK_RANK[mask]; }
function setSlice(n, s) { let a = 0, b = 8; for (let i = 0; i < 12; i++) s.ep[i] = MASKS[n] & (1 << i) ? b++ : a++; }
function slicePerm(s) { return rank(s.ep.subarray(8)); }
function moveTable(size, set, get, moves = ALL) {
  const out = alloc(Uint16Array,size * moves.length), a = identity(), b = identity();
  for (let i = 0; i < size; i++) { set(i, a); for (let k = 0; k < moves.length; k++) { multiply(a, TURNS[moves[k]], b); out[i * moves.length + k] = get(b); } }
  return out;
}
function prune(aSize, bSize, am, bm) {
  const table = alloc(Uint8Array,aSize * bSize).fill(255), queue = new Uint32Array(table.length);
  table[0] = 0; queue[0] = 0;
  for (let head = 0, tail = 1; head < tail; head++) {
    const at = queue[head], a = (at / bSize) | 0, b = at - a * bSize, d = table[at] + 1;
    for (let m = 0; m < 10; m++) { const n = am[a * 10 + m] * bSize + bm[b * 10 + m]; if (table[n] === 255) { table[n] = d; queue[tail++] = n; } }
  }
  return table;
}
const TWIST = moveTable(2187, setTwist, twist);
const FLIP = moveTable(2048, setFlip, flip);
const SLICE = moveTable(495, setSlice, slice);
const SLICE_GOAL = slice(identity());
const CP = moveTable(40320, (n, s) => unrank(n, 8, s.cp), (s) => rank(s.cp), P2);
const EP = moveTable(40320, (n, s) => unrank(n, 8, s.ep), (s) => rank(s.ep, 8), P2);
const SP = moveTable(24, (n, s) => { const p = new Int8Array(4); unrank(n, 4, p); for (let i = 0; i < 4; i++) s.ep[i + 8] = p[i] + 8; }, slicePerm, P2);
const CS = prune(40320, 24, CP, SP), ES = prune(40320, 24, EP, SP);

// Exact phase-two ball. Keys contain all three permutations, so a hash match
// is checked without relying on a fingerprint. The leading F nibble terminates
// a reversed path; the other nibbles contain phase-two move indices plus one.
const TAIL_DEPTH = 7;
function buildTail() {
  const size = 1 << 21, mask = size - 1;
  const low = alloc(Uint32Array,size), high = alloc(Uint8Array,size), path = alloc(Uint32Array,size);
  const queue = new Uint32Array(1_000_000);
  function slot(key) {
    const lo = key >>> 0, hi = (key / 4294967296) | 0;
    let at = (Math.imul(lo, 0x9e3779b1) ^ Math.imul(hi, 0x85ebca6b)) & mask;
    while (path[at] && (low[at] !== lo || (high[at] & 15) !== hi)) at = (at + 1) & mask;
    return at;
  }
  const start = slot(0); path[start] = 15; queue[0] = start;
  let filled = 1;
  for (let head = 0, tail = 1; head < tail; head++) {
    const at = queue[head], key = low[at] + (high[at] & 15) * 4294967296, d = (high[at] >>> 4) + 1;
    const p = (key / 24) | 0, sp = key - p * 24, cp = (p / 40320) | 0, ep = p - cp * 40320;
    const last = path[at] === 15 ? 6 : FACE[P2[(path[at] & 15) - 1]];
    for (let m = 0; m < 10; m++) {
      if (FACE[P2[m]] === last) continue;
      const n = (CP[cp * 10 + m] * 40320 + EP[ep * 10 + m]) * 24 + SP[sp * 10 + m], to = slot(n);
      if (path[to]) continue;
      if (++filled > size * 0.8) throw new Error('tail table capacity');
      low[to] = n >>> 0; high[to] = ((n / 4294967296) | 0) | (d << 4); path[to] = (path[at] * 16 + m + 1) >>> 0;
      // Depth-eight paths need nine nibbles including the sentinel. Store the
      // eight move nibbles and use the separate depth to decode that last layer.
      if (d < TAIL_DEPTH) { if (tail === queue.length) throw new Error('tail queue capacity'); queue[tail++] = to; }
    }
  }
  console.error('tail states', filled);
  return { low, high, path, mask };
}
const TAIL = buildTail();
let tailQueries = 0, tailHits = 0;
function tailSlot(cp, ep, sp) {
  tailQueries++;
  const key = (cp * 40320 + ep) * 24 + sp, lo = key >>> 0, hi = (key / 4294967296) | 0;
  let at = (Math.imul(lo, 0x9e3779b1) ^ Math.imul(hi, 0x85ebca6b)) & TAIL.mask;
  while (TAIL.path[at]) {
    if (TAIL.low[at] === lo && (TAIL.high[at] & 15) === hi) { tailHits++; return at; }
    at = (at + 1) & TAIL.mask;
  }
  return -1;
}

const REMAP_CACHE=new WeakMap();
function remapping(names, map) {
  let cached=REMAP_CACHE.get(map);if(cached?.has(names))return cached.get(names);
  const mapped = names.map((name) => [...name].map((c) => FACES[map[FACES.indexOf(c)]]).join(''));
  const pos = mapped.map((name) => names.findIndex((n) => [...n].sort().join('') === [...name].sort().join('')));
  const result={ mapped, pos, ori: mapped.map((name, i) => names[pos[i]].indexOf(name[0])) };
  if(!cached){cached=new Map();REMAP_CACHE.set(map,cached);}cached.set(names,result);return result;
}
function rotate(s, map) {
  const out = identity();
  for (const [names, perm, ori, targetP, targetO] of [[CC, s.cp, s.co, out.cp, out.co], [EC, s.ep, s.eo, out.ep, out.eo]]) {
    const { mapped, pos } = remapping(names, map), width = names[0].length;
    for (let i = 0; i < names.length; i++) {
      const j = pos[i], p = pos[perm[i]]; targetP[j] = p;
      targetO[j] = (names[j].indexOf(mapped[i][ori[i]]) - names[p].indexOf(mapped[perm[i]][0]) + width) % width;
    }
  }
  return out;
}
function symmetryPruning() {
  const maps = [], sides = [1, 2, 4, 5];
  for (let ud = 0; ud < 2; ud++) for (let r = 0; r < 4; r++) for (let mirror = 0; mirror < 2; mirror++) {
    const map = [ud ? 3 : 0, 0, 0, ud ? 0 : 3, 0, 0];
    for (let i = 0; i < 4; i++) map[sides[i]] = sides[(r + (mirror ? -i : i) + 4) % 4];
    maps.push(map);
  }
  const inv = maps.map((map) => maps.findIndex((other) => map.every((f, i) => other[f] === i)));
  const sf = new Uint16Array(16 * 2048), ss = new Uint16Array(16 * 495), delta = new Uint16Array(16 * 495), st = alloc(Uint16Array,2187 * 16);
  const state = identity();
  for (let y = 0; y < 16; y++) {
    const edge = remapping(EC, maps[y]), corner = remapping(CC, maps[y]);
    for (let f = 0; f < 2048; f++) {
      setFlip(f, state); let n = 0;
      for (let i = 0; i < 12; i++) if (edge.pos[i] < 11) n |= state.eo[i] << (10 - edge.pos[i]);
      sf[y * 2048 + f] = n;
    }
    for (let s = 0; s < 495; s++) {
      let mask = 0, n = 0;
      for (let i = 0; i < 12; i++) {
        const isSlice = (MASKS[s] >>> i) & 1, j = edge.pos[i]; mask |= isSlice << j;
        if (j < 11) n |= (edge.ori[i] ^ edge.ori[isSlice ? 8 : 0]) << (10 - j);
      }
      ss[y * 495 + s] = MASK_RANK[mask]; delta[y * 495 + s] = n;
    }
    const co = new Int8Array(8);
    for (let t = 0; t < 2187; t++) {
      setTwist(t, state);
      for (let i = 0; i < 8; i++) co[corner.pos[i]] = state.co[i] * CC[corner.pos[i]].indexOf(corner.mapped[i][1]) % 3;
      let n = 0; for (let i = 0; i < 7; i++) n = n * 3 + co[i]; st[t * 16 + y] = n;
    }
  }
  const index = alloc(Uint32Array,2048 * 495).fill(0xffffffff), representatives = [], stabilizers = [];
  for (let raw = 0; raw < index.length; raw++) {
    if (index[raw] !== 0xffffffff) continue;
    const c = representatives.length, f = (raw / 495) | 0, s = raw % 495; representatives.push(raw);
    let stabilizer = 0;
    for (let y = 0; y < 16; y++) {
      const n = (sf[y * 2048 + f] ^ delta[y * 495 + s]) * 495 + ss[y * 495 + s];
      if (index[n] === 0xffffffff) index[n] = c * 16 + inv[y];
      if (n === raw) stabilizer |= 1 << y;
    }
    stabilizers.push(stabilizer);
  }
  const moves = alloc(Uint32Array,representatives.length * 18), nextBase = alloc(Uint32Array,moves.length), nextSym = alloc(Uint16Array,moves.length);
  for (let c = 0; c < representatives.length; c++) {
    const f = (representatives[c] / 495) | 0, s = representatives[c] % 495;
    for (let m = 0; m < 18; m++) {
      const j = c * 18 + m, n = index[FLIP[f * 18 + m] * 495 + SLICE[s * 18 + m]];
      moves[j] = n; nextBase[j] = (n >>> 4) * 2187; nextSym[j] = (n & 15) * 18;
    }
  }
  const tm = alloc(Uint16Array,2187 * 288);
  for (let t = 0; t < 2187; t++) for (let y = 0; y < 16; y++) for (let m = 0; m < 18; m++) tm[t * 288 + y * 18 + m] = st[TWIST[t * 18 + m] * 16 + y];
  const table = alloc(Uint8Array,representatives.length * 2187).fill(SYM_DEPTH + 1), queue = new Uint32Array(1_000_000);
  const start = (index[SLICE_GOAL] >>> 4) * 2187; table[start] = 0; queue[0] = start;
  for (let head = 0, tail = 1; head < tail; head++) {
    const at = queue[head], d = table[at] + 1, c = (at / 2187) | 0, tb = (at - c * 2187) * 288, mb = c * 18;
    for (let m = 0; m < 18; m++) {
      const j = mb + m, base = nextBase[j], t = tm[tb + nextSym[j] + m], n = base + t;
      if (table[n] !== SYM_DEPTH + 1) continue;
      table[n] = d;
      if (d < SYM_DEPTH) { if (tail === queue.length) throw new Error('BFS capacity'); queue[tail++] = n; }
      const stabilizer = stabilizers[moves[j] >>> 4];
      if (stabilizer !== 1) for (let y = 1; y < 16; y++) if (stabilizer & (1 << y)) {
        const equivalent = base + st[t * 16 + y];
        if (table[equivalent] === SYM_DEPTH + 1) table[equivalent] = d;
      }
    }
  }
  const cm = alloc(Uint8Array,16 * 18), sm = alloc(Uint8Array,16 * 16);
  for (let y = 0; y < 16; y++) {
    for (let m = 0; m < 18; m++) {
      const r = rotate(TURNS[m], maps[y]);
      const at = TURNS.findIndex((t) => ['cp', 'co', 'ep', 'eo'].every((k) => t[k].every((v, i) => v === r[k][i])));
      if (at < 0) throw new Error('invalid move conjugation'); cm[y * 18 + m] = at;
    }
    for (let z = 0; z < 16; z++) sm[y * 16 + z] = maps.findIndex((r) => r.every((v, i) => v === maps[y][maps[z][i]]));
  }

  const packedLength=Math.ceil(table.length/2);
  for(let i=0;i<packedLength;i++)table[i]=table[i*2]|((table[i*2+1]??0)<<4);
  return { index, st, table:table.subarray(0,packedLength), moves, nextBase, nextSym, tm, cm, sm };

}
const SYM = symmetryPruning();
function phaseBound(code){const at=(code>>>16)*2187+((code>>>4)&4095);return (SYM.table[at>>>1]>>>((at&1)*4))&15;}
function codeOf(s) {
  const e = SYM.index[flip(s) * 495 + slice(s)], y = e & 15;
  return ((e>>>4)<<16)|(SYM.st[twist(s)*16+y]<<4)|y;
}
function advance(code, m) {
  const c=code>>>16,t=(code>>>4)&4095,y=code&15;
  m = SYM.cm[y * 18 + m];
  const j = c * 18 + m, e = SYM.moves[j];
  return ((e>>>4)<<16)|(SYM.tm[t*288+(e&15)*18+m]<<4)|SYM.sm[(e&15)*16+y];
}
function variants(s) {
  const views = [];
  for (const map of AXES) {
    const state = rotate(s, map), mapBack = map.map((_, face) => map.indexOf(face));
    views.push({ state, mapBack, reversed: false, pre: [] }, { state: inverse(state), mapBack, reversed: true, pre: [] });
  }
  return views;
}
function normalize(moves) {
  const out = [];
  for (const m of moves) {
    let at = out.length;
    while (at > 0 && FACE[out[at - 1]] % 3 === FACE[m] % 3 && FACE[out[at - 1]] !== FACE[m]) at--;
    if (at > 0 && FACE[out[at - 1]] === FACE[m]) {
      const power = (out[at - 1] % 3 + m % 3 + 2) % 4;
      if (power) out[at - 1] = FACE[m] * 3 + power - 1; else out.splice(at - 1, 1);
    } else out.push(m);
  }
  return out;
}
function originalMoves(moves, view) {
  let out = (view.prefix??[]).concat(moves,view.pre).map((m) => view.mapBack[FACE[m]] * 3 + m % 3);
  if (view.reversed) out = out.reverse().map((m) => FACE[m] * 3 + 2 - m % 3);
  return normalize(out);
}
const AXIS_MOVE=AXES.map(map=>ALL.map(m=>map[FACE[m]]*3+m%3));
let axisRejects=0,cornerRejects=0;

const endpointStates = Array.from({ length: 26 }, identity);
function makeKernel(memory, tables, options = {}) {
  const flatten = (x) => x.flat(Infinity);
  const uleb = (n) => { const out = []; do { const b = n & 127; n >>>= 7; out.push(b | (n ? 128 : 0)); } while (n); return out; };
  const sleb = (n) => { const out = []; let more; do { const b = n & 127; n >>= 7; more = !((n === 0 && !(b & 64)) || (n === -1 && (b & 64))); out.push(b | (more ? 128 : 0)); } while (more); return out; };
  const text = (s) => [uleb(s.length), Array.from(s, (c) => c.charCodeAt(0))];
  const vector = (xs) => [uleb(xs.length), xs];
  const section = (id, body) => { body = flatten(body); return [id, uleb(body.length), body]; };
  const get = (i) => [0x20, uleb(i)], set = (i, value) => [value, 0x21, uleb(i)];
  const k = (n) => [0x41, sleb(n | 0)];
  const op = (code, a, b) => [a, b, code];
  const add = (a, b) => op(0x6a, a, b), sub = (a, b) => op(0x6b, a, b), mul = (a, b) => op(0x6c, a, b);
  const and = (a, b) => op(0x71, a, b), or = (a, b) => op(0x72, a, b), shl = (a, b) => op(0x74, a, k(b)), shr = (a, b) => op(0x76, a, k(b));
  const eq = (a, b) => op(0x46, a, b), lt = (a, b) => op(0x48, a, b), gt = (a, b) => op(0x4a, a, b), ge = (a, b) => op(0x4e, a, b);
  const load = (addr) => [addr, 0x28, 2, 0], byte = (addr) => [addr, 0x2d, 0, 0], half = (addr) => [addr, 0x2f, 1, 0];
  const store = (addr, value) => [addr, value, 0x36, 2, 0], storeByte = (addr, value) => [addr, value, 0x3a, 0, 0];
  const iff = (condition, body, other) => [condition, 0x04, 0x40, body, other ? [0x05, other] : [], 0x0b];
  const branch = (level) => [0x0c, uleb(level)], branchIf = (level, condition) => [condition, 0x0d, uleb(level)];
  const call = (index, ...args) => [args, 0x10, uleb(index)];
  const offset = (name) => k(tables[name]?.byteOffset ?? 0);
  const at = (name, index, width = 1) => add(offset(name), width === 1 ? index : mul(index, k(width)));
  const functionBody = (locals, code) => {
    const body = flatten([locals ? [1, uleb(locals), 0x7f] : [0], code, 0x0b]);
    return [uleb(body.length), body];
  };

  // advance(code, move): exact same conjugating symmetry and representative.
  // Parameters 0,1; locals at=2,c=3,t=4,y=5,j=6,e=7.
  const advance = functionBody(6, [
    options.split ? [set(3,shr(get(0),16)),set(4,and(shr(get(0),4),k(4095)))] : [set(2, shr(get(0), 4)), set(3, op(0x6e, get(2), k(2187))), set(4, sub(get(2), mul(get(3), k(2187))))],
    set(5, and(get(0), k(15))),
    set(1, byte(at('cm', add(mul(get(5), k(18)), get(1))))),
    set(6, add(mul(get(3), k(18)), get(1))), set(7, load(at('moves', get(6), 4))),
    options.split ? or(or(shl(shr(get(7),4),16),shl(half(at('tm',add(add(mul(get(4),k(288)),mul(and(get(7),k(15)),k(18))),get(1)),2)),4)),byte(at('sm',add(shl(and(get(7),k(15)),4),get(5))))) : add(shl(add(load(at('nextBase', get(6), 4)), half(at('tm', add(add(mul(get(4), k(288)), mul(and(get(7), k(15)), k(18))), get(1)), 2))), 4), byte(at('sm', add(shl(and(get(7), k(15)), 4), get(5))))),
  ]);

  // Frontier memory: three 26-word coordinate stacks; cursor/last/path bytes;
  // depth at 392, target at 396, and returned endpoint length at 400.
  // scan(ptr, limit, cap, maximum) returns candidate moves tested in this slice.
  const field = (off) => add(get(0), k(off));
  const stack = (off, d) => add(field(off), shl(d, 2));
  const tableIndex = (code) => options.split ? add(mul(shr(code,16),k(2187)),and(shr(code,4),k(4095))) : shr(code,4);
  const pruning = (code) => {
    const index = tableIndex(code);
    return options.pack4 ? and(op(0x76,byte(at('table',shr(index,1))),shl(and(index,k(1)),2)),k(15)) : byte(at('table',index));
  };
  const finish = [store(field(392), get(5)), store(field(396), get(6)), get(4), 0x0f];
  const axes = [
    set(13, call(0, load(stack(104, get(5))), byte(at('axis1', get(8))))),
    set(24,pruning(get(13))),
    iff(gt(get(24),get(12)),[iff(gt(get(24),add(get(12),k(1))),[
        set(11,sub(k(2),op(0x70,get(7),k(3)))),
        iff(gt(get(11),sub(get(1),get(4))),set(11,sub(get(1),get(4)))),set(4,add(get(4),get(11))),
        storeByte(add(field(312),get(5)),add(add(get(7),k(1)),get(11))),
      ]),branch(options.lazyAxes ? 2 : 1)]),
    set(14, call(0, load(stack(208, get(5))), byte(at('axis2', get(8))))),
    set(24,pruning(get(14))),
    iff(gt(get(24),get(12)),[iff(gt(get(24),add(get(12),k(1))),[
        set(11,sub(k(2),op(0x70,get(7),k(3)))),
        iff(gt(get(11),sub(get(1),get(4))),set(11,sub(get(1),get(4)))),set(4,add(get(4),get(11))),
        storeByte(add(field(312),get(5)),add(add(get(7),k(1)),get(11))),
      ]),branch(options.lazyAxes ? 2 : 1)]),
    store(stack(104, add(get(5), k(1))), get(13)), store(stack(208, add(get(5), k(1))), get(14)),
  ];
  const axesLogic = options.lazyAxes ? [
    set(17, load(field(404))), iff(gt(get(17), get(5)), set(17, get(5))), store(field(404), get(17)),
    iff(lt(get(12), k(options.maxBound ?? 9)), [
      0x02, 0x40, 0x03, 0x40,
      branchIf(1, ge(get(17), get(5))),
      set(18, byte(add(field(364), get(17)))),
      store(stack(104, add(get(17), k(1))), call(0, load(stack(104, get(17))), byte(at('axis1', get(18))))),
      store(stack(208, add(get(17), k(1))), call(0, load(stack(208, get(17))), byte(at('axis2', get(18))))),
      set(17, add(get(17), k(1))), branch(0), 0x0b, 0x0b,
      store(field(404), get(17)), axes, store(field(404), add(get(5), k(1))),
    ]),
  ] : axes;
  const deferSym = options.deferSym && options.cache && options.split;
  const primary = options.cache ? [
    iff(op(0x47,get(19),get(5)), [
      set(19,get(5)),set(20,load(stack(0,get(5)))),set(22,and(get(20),k(15))),
      options.split ? [set(21,mul(and(shr(get(20),4),k(4095)),k(288))),set(20,mul(shr(get(20),16),k(18)))] : [
        set(20,shr(get(20),4)),set(21,op(0x6e,get(20),k(2187))),
        set(20,sub(get(20),mul(get(21),k(2187)))),set(20,mul(get(20),k(288))),
        set(24,get(20)),set(20,mul(get(21),k(18))),set(21,get(24)),
      ],
    ]),
    set(23,byte(at('cm',add(mul(get(22),k(18)),get(8))))),
    set(23,add(get(20),get(23))),set(24,load(at('moves',get(23),4))),
    set(10,half(at('tm',add(add(get(21),half(at('nextSym',get(23),2))),sub(get(23),get(20))),2))),
    set(10,options.split ? or(or(shl(shr(get(24),4),16),shl(get(10),4)),deferSym ? k(0) : byte(at('sm',add(shl(and(get(24),k(15)),4),get(22))))) : add(shl(add(load(at('nextBase',get(23),4)),get(10)),4),byte(at('sm',add(shl(and(get(24),k(15)),4),get(22)))))),
  ] : set(10, call(0, load(stack(0, get(5))), get(8)));
  const scan = functionBody(21, [
    set(4, k(0)), set(5, load(field(392))), set(6, load(field(396))), store(field(400), k(-1)),set(19,k(-1)),
    0x02, 0x40, // exit block
    0x03, 0x40, // candidate loop
    branchIf(1, or(ge(get(4), get(1)), gt(get(6), get(2)))),
    set(16, byte(add(field(338), get(5)))), set(7, byte(add(field(312), get(5)))),
    iff(ge(get(7), byte(at('nextLen', get(16)))), [
      set(5, sub(get(5), k(1))),
      iff(lt(get(5), k(0)), [set(6, add(get(6), k(1))), set(5, k(0)), storeByte(field(312), k(0))]),
      branch(1),
    ]),
    set(8, byte(at(options.guide ? 'headNext' : 'nextMoves', add(mul(options.guide ? add(mul(get(5),k(7)),get(16)) : get(16), k(18)), get(7))))),
    storeByte(add(field(312), get(5)), add(get(7), k(1))), set(4, add(get(4), k(1))),
    set(9, sub(sub(get(6), get(5)), k(1))),
    // A phase-one endpoint reached by a phase-two move is never emitted.
    // Reject it before fetching the large primary coordinate table.
    options.fullHead ? [] : iff(and(eq(get(9),k(0)),byte(at('inP2',get(8)))),branch(1)),
    primary, set(11, pruning(get(10))),
    iff(gt(get(11), get(9)), [
      iff(gt(get(11),add(get(9),k(1))),[
        set(11,sub(k(2),op(0x70,get(7),k(3)))),
        iff(gt(get(11),sub(get(1),get(4))),set(11,sub(get(1),get(4)))),
        set(4,add(get(4),get(11))),
        storeByte(add(field(312),get(5)),add(add(get(7),k(1)),get(11))),
      ]),branch(1),
    ]),
    deferSym ? set(10,or(get(10),byte(at('sm',add(shl(and(get(24),k(15)),4),get(22)))))) : [],
    set(12, sub(sub(get(3), get(5)), k(1))),
    axesLogic,
    storeByte(add(field(364), get(5)), get(8)),
    iff(options.fullHead ? or(eq(get(9),k(0)),and(eq(get(11),k(0)),and(lt(get(12),k(options.maxBound??9)),and(eq(pruning(get(13)),k(0)),eq(pruning(get(14)),k(0)))))) : eq(get(9), k(0)), [
      iff(options.fullHead ? eq(get(11),k(0)) : and(eq(get(11), k(0)), eq(byte(at('inP2', get(8))), k(0))), [
        store(field(400), add(get(5), k(1))),
        options.fullHead ? iff(gt(get(9),k(0)),[
          store(stack(0,add(get(5),k(1))),get(10)),storeByte(add(field(312),add(get(5),k(1))),k(0)),
          storeByte(add(field(338),add(get(5),k(1))),op(0x6e,get(8),k(3))),set(5,add(get(5),k(1))),
        ]) : [],
        finish,
      ]),
      branch(1),
    ]),
    options.fullHead ? [] : iff(and(eq(get(11), k(0)), lt(get(9), k(5))), branch(1)),
    store(stack(0, add(get(5), k(1))), get(10)), storeByte(add(field(312), add(get(5), k(1))), k(0)),
    storeByte(add(field(338), add(get(5), k(1))), op(0x6e, get(8), k(3))),
    set(5, add(get(5), k(1))), branch(0),
    0x0b, 0x0b, finish,
  ]);

  // Pull one complete distance layer without keeping a large BFS frontier.
  // Only neighbors at distance-1 can fill a sentinel entry, so scan order
  // cannot affect distances. Parameters: distance, classes, sentinel.
  const pull = functionBody(9, [
    set(3,k(0)),set(9,k(0)),
    0x02,0x40,0x03,0x40,
    branchIf(1,ge(get(3),get(1))),
    set(5,mul(get(3),k(2187))),set(6,mul(get(3),k(18))),set(4,k(0)),
    0x02,0x40,0x03,0x40,
    branchIf(1,ge(get(4),k(2187))),
    iff(eq(byte(at('table',add(get(5),get(4)))),get(2)),[
      set(7,mul(get(4),k(288))),set(8,k(0)),
      0x02,0x40,0x03,0x40,
      branchIf(1,ge(get(8),k(18))),set(10,add(get(6),get(8))),
      set(11,add(load(at('nextBase',get(10),4)),half(at('tm',add(add(get(7),half(at('nextSym',get(10),2))),get(8)),2)))),
      iff(eq(byte(at('table',get(11))),sub(get(0),k(1))),[
        storeByte(at('table',add(get(5),get(4))),get(0)),set(9,add(get(9),k(1))),branch(2),
      ]),
      set(8,add(get(8),k(1))),branch(0),0x0b,0x0b,
    ]),
    set(4,add(get(4),k(1))),branch(0),0x0b,0x0b,
    set(3,add(get(3),k(1))),branch(0),0x0b,0x0b,get(9),
  ]);

  const bytes = Uint8Array.from(flatten([
    [0, 97, 115, 109, 1, 0, 0, 0],
    section(1, vector([
      [0x60, vector([0x7f, 0x7f]), vector([0x7f])],
      [0x60, vector([0x7f, 0x7f, 0x7f, 0x7f]), vector([0x7f])],
      [0x60, vector([0x7f, 0x7f, 0x7f]), vector([0x7f])],
    ])),
    section(2, vector([[text('env'), text('memory'), 0x02, 0, 0]])),
    section(3, vector([0, 1, 2])),
    section(7, vector([[text('advance'), 0, 0], [text('scan'), 0, 1], [text('pull'), 0, 2]])),
    section(10, vector([advance, scan, pull])),
  ]));
  const module = new WebAssembly.Module(bytes);
  return new WebAssembly.Instance(module, { env: { memory } }).exports;
}
const kernelTables = { ...SYM };
for(const [name,values] of Object.entries({nextLen:NEXT.map(a=>a.length),nextMoves:NEXT.flatMap(a=>Array.from({length:18},(_,i)=>a[i]??0)),axis1:AXIS_MOVE[1],axis2:AXIS_MOVE[2],inP2:IN_P2})) {
  const a=alloc(Uint8Array,values.length);a.set(values);kernelTables[name]=a;
}
const kernel = makeKernel(memory,kernelTables,{lazyAxes:true,split:true,cache:true,pack4:true,deferSym:true,maxBound:SYM_DEPTH+1});

class Frontier {
  constructor(initial) {
    const storage = alloc(Uint8Array,408); this.ptr = storage.byteOffset;
    this.code = new Uint32Array(memory.buffer,this.ptr,26);
    this.axisB = new Uint32Array(memory.buffer,this.ptr+104,26);
    this.axisC = new Uint32Array(memory.buffer,this.ptr+208,26);
    this.cursor = new Uint8Array(memory.buffer,this.ptr+312,26);
    this.last = new Uint8Array(memory.buffer,this.ptr+338,26);
    this.path = new Uint8Array(memory.buffer,this.ptr+364,26);
    this.meta = new Int32Array(memory.buffer,this.ptr+392,3);
    this.initial = initial; this.code[0] = codeOf(initial); this.last[0] = 6;
    this.axisB[0] = codeOf(rotate(initial,AXES[1])); this.axisC[0] = codeOf(rotate(initial,AXES[2]));
    this.target = phaseBound(this.code[0]); this.rootPending = this.target === 0;
  }
  get target() { return this.meta[1]; }
  set target(n) { this.meta[1] = n; }
  get depth() { return this.meta[0]; }
  collect(limit,cap,maximum) {
    let spent = 0; const endpoints = [];
    if (this.rootPending && limit > 0) {
      this.rootPending = false; this.target = 1; spent++;
      const cp = rank(this.initial.cp), ep = rank(this.initial.ep,8), sp = slicePerm(this.initial);
      const lower = Math.max(CS[cp*24+sp],ES[ep*24+sp]);
      if(lower <= maximum)endpoints.push({cp,ep,sp,lower,path:[]});
    }
    while(spent < limit && this.target <= cap && endpoints.length < 64) {
      spent += kernel.scan(this.ptr,limit-spent,cap,maximum);
      const length = this.meta[2];
      if(length < 0)break;
      endpointStates[0] = this.initial;
      for(let i=0;i<length;i++)multiply(endpointStates[i],TURNS[this.path[i]],endpointStates[i+1]);
      const state=endpointStates[length],cp=rank(state.cp),sp=slicePerm(state);
      if(length+CS[cp*24+sp]>maximum)continue;
      const ep=rank(state.ep,8),lower=Math.max(CS[cp*24+sp],ES[ep*24+sp]);
      if(length+lower<=maximum)endpoints.push({cp,ep,sp,lower,path:Array.from(this.path.subarray(0,length))});
    }
    return {endpoints,spent};
  }
}
function searchEndpoints(endpoints, maximum, limit, first = false) {
  let spent = 0, stop = false, leafStop = false, leafLimit = limit;
  let answerLength = 0;
  const path = new Uint8Array(32);
  function dfs(depth, left, cp, ep, sp, last) {
    if (++spent > limit) { stop = true; return false; }
    if (spent > leafLimit) { leafStop = true; return false; }
    const h = Math.max(CS[cp * 24 + sp], ES[ep * 24 + sp]);
    if (h > left) return false;
    if (left <= TAIL_DEPTH) {
      const at = tailSlot(cp, ep, sp);
      if (at < 0 || (TAIL.high[at] >>> 4) > left) return false;
      let code = TAIL.path[at], n = TAIL.high[at] >>> 4;
      answerLength = depth + n;
      for (let i = 0; i < n; i++) { const m = P2[(code & 15) - 1]; path[depth + i] = FACE[m] * 3 + 2 - m % 3; code >>>= 4; }
      return true;
    }
    for (const m of NEXT2[last]) {
      path[depth] = P2[m];
      if (dfs(depth + 1, left - 1, CP[cp * 10 + m], EP[ep * 10 + m], SP[sp * 10 + m], FACE[P2[m]])) return true;
      if (stop || leafStop) return false;
    }
    return false;
  }
  endpoints.sort((a, b) => b.path.length + b.lower - a.path.length - a.lower || b.lower - a.lower);
  let lower = maximum + 1;
  for (const e of endpoints) lower = Math.min(lower, e.path.length + e.lower);
  for (let total = first ? maximum : lower; total <= maximum && !stop; total++) {
    for (const e of endpoints) {
      const d1 = e.path.length, max2 = total - d1;
      if (max2 < e.lower) continue;
      path.set(e.path); leafStop = false; leafLimit = first ? spent + 2000 : limit;
      for (let d2 = first ? e.lower : max2; d2 <= max2 && !leafStop && !stop; d2++) {
        if (dfs(d1, d2, e.cp, e.ep, e.sp, d1 ? FACE[e.path[d1 - 1]] : 6)) return { moves: Array.from(path.subarray(0, answerLength)), spent: Math.min(spent, limit) };
      }
      if (stop) break;
    }
  }
  return { moves: null, spent: Math.min(spent, limit) };
}
const records = [];
let remaining = NODE_BUDGET;
let p1Nodes = 0, p2Nodes = 0;
function work(record, job, allowance, cap, first = false) {
  let used = 0;
  while (used < allowance && remaining > 0) {
    const maximum = (record.moves ? record.moves.length - 1 : 27) - job.view.pre.length - (job.view.prefix?.length??0);
    if (maximum < 0) break;
    const batch = job.frontier.collect(Math.min(10000, allowance - used, remaining), Math.min(cap, maximum), maximum);
    used += batch.spent; remaining -= batch.spent; p1Nodes += batch.spent;
    const pass = searchEndpoints(batch.endpoints, maximum, Math.min(first ? 20000 : 100000, remaining), first);
    used += pass.spent; remaining -= pass.spent; p2Nodes += pass.spent;
    if (pass.moves) {
      const moves = originalMoves(pass.moves, job.view);
      if (!record.moves || moves.length < record.moves.length) record.moves = moves;
      if (first) return used;
    }
    if (!batch.spent) break;
  }
  return used;
}
for (const id of readdirSync(INPUT).filter((id) => /^i\d{3}$/.test(id)).sort()) {
  const cube = Cube.fromFacelets(readFileSync(join(INPUT, id, 'cube.txt'), 'utf8').trim());
  if (!cube) throw new Error('invalid cube ' + id);
  const state = { cp: Int8Array.from(cube.cp), co: Int8Array.from(cube.co), ep: Int8Array.from(cube.ep), eo: Int8Array.from(cube.eo) };
  const views = variants(state), jobs = views.map((view) => ({ view, frontier: new Frontier(view.state) }));
  const record = { id, state, views, jobs, moves: null };
  for (const job of jobs) { work(record, job, 50000, 12, true); if (record.moves) break; }
  if (!record.moves) for (const job of jobs) { work(record, job, 1000000, 12, true); if (record.moves) break; }
  if (!record.moves) throw new Error('first-solution budget exhausted ' + id);
  // Keep polishing independent from the initial incumbent search.
  record.jobs = views.map((view) => ({ view, frontier: new Frontier(view.state) }));
  record.firstLength=record.moves.length;
  records.push(record);
}
function addPremoves(record, count) {
  for (const view of record.views) for (const a of ALL) {
    if (IN_P2[a]) continue;
    for (const b of count === 1 ? [-1] : NEXT[FACE[a]]) {
      const pre = b < 0 ? [a] : [a, b], p = identity(), state = identity();
      multiply(TURNS[a], b < 0 ? identity() : TURNS[b], p); multiply(p, view.state, state);
      const v = { ...view, pre, state };
      record.jobs.push({ view: v, frontier: new Frontier(state) });
    }
  }
}
function order() { return records.slice().sort((a, b) => b.moves.length - a.moves.length || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)); }
// Fixed stages expose the original family before purchasing more tail freedom.
for (let round = 0; round < 10 && remaining > 105000000; round++) {
  for (const r of order()) {
    if (r.moves.length <= 16) continue;
    for (let k = 0; k < 6; k++) { work(r, r.jobs[k], Math.min(200000, Math.max(0, remaining - 105000000)), 16); if (remaining <= 105000000) break; }
    if (remaining <= 105000000) break;
  }
}
for (const r of records) if (r.moves.length > 16) addPremoves(r, 1);
for (let round = 0; round < 2 && remaining > 65000000; round++) {
  for (const r of records) {
    if (r.moves.length <= 16) continue;
    for (const job of r.jobs) { work(r, job, Math.min(50000, Math.max(0, remaining - 65000000)), job.view.pre.length ? 12 : 16); if (remaining <= 65000000 || r.moves.length <= 16) break; }
    if (remaining <= 65000000) break;
  }
}
for (const r of records) if (r.moves.length > 16) addPremoves(r, 2);
for (const r of records) {
  if (r.moves.length <= 16) continue;
  for (const job of r.jobs) { work(r, job, Math.min(5000, Math.max(0, remaining - 25000000)), job.view.pre.length === 2 ? 12 : 16); if (remaining <= 25000000 || r.moves.length <= 16) break; }
  if (remaining <= 25000000) break;
}
for (let round = 0; round < 1000 && remaining > 0; round++) {
  const before = remaining;
  for (const r of order()) {
    if (r.moves.length <= 16) continue;
    for (let k = 0; k < 6; k++) { work(r, r.jobs[k], Math.min(300000, remaining), 16); if (remaining <= 0 || r.moves.length <= 16) break; }
    if (remaining <= 0) break;
  }
  if (remaining === before) break;
}

remaining=12000000;
function additionalJobs(record) {
  const jobs=[];
  for(const view of record.views) {
    const candidates=[],path=[],states=Array.from({length:4},identity),temporary=identity();
    function visit(depth,last) {
      if(depth===3) {
        multiply(states[depth],view.state,temporary);
        const lower=phaseBound(codeOf(temporary));
        candidates.push({pre:path.slice(),lower,index:candidates.length});return;
      }
      for(const m of NEXT[last]) {
        if(depth===0 && IN_P2[m])continue;
        path[depth]=m;multiply(states[depth],TURNS[m],states[depth+1]);visit(depth+1,FACE[m]);
      }
    }
    visit(0,6);
    candidates.sort((a,b)=>a.lower-b.lower || a.index-b.index);
    for(const candidate of candidates.slice(0,96)) {
      let p=identity(),next=identity();
      for(const m of candidate.pre){multiply(p,TURNS[m],next);[p,next]=[next,p];}
      const state=identity();multiply(p,view.state,state);
      const v={...view,state,pre:candidate.pre};
      jobs.push({view:v,frontier:new Frontier(state),lower:candidate.lower});
    }
  }
  jobs.sort((a,b)=>a.lower-b.lower);
  return jobs;
}
const polishTargets=order().filter(r=>r.moves.length>16),polishQuota=Math.floor(remaining/Math.max(1,polishTargets.length));
for(const record of polishTargets) {
  const jobs=additionalJobs(record);record.polishJobs=jobs;let used=0;
  for(let round=0;round<1000 && used<polishQuota && record.moves.length>16 && remaining>0;round++) {
    const previous=remaining;
    for(const job of jobs) {
      const start=remaining;
      work(record,job,Math.min(round===0?5000:50000,polishQuota-used,remaining),16);
      used+=start-remaining;
      if(used>=polishQuota || record.moves.length<=16 || remaining<=0)break;
    }
    if(previous===remaining)break;
  }
  console.error('PREMOVE-POLISH',record.id,record.moves.length,used,jobs.length);
}

remaining=46000000;
for(const r of order()) {
  let used=0;
  while(remaining>0 && used<20000000 && r.moves.length>16) {
    const before=remaining;
    for(let k=0;k<6 && remaining>0;k++)work(r,r.jobs[k],Math.min(300000,remaining,20000000-used),16);
    used+=before-remaining;if(before===remaining)break;
  }
}

// Complete corner distances: 984 permutation classes, 2187 orientations each.
// Every associated orientation is transformed by the representative's symmetry.
function buildCorners() {
  const maps = [], normals = [[0,1,0],[1,0,0],[0,0,1],[0,-1,0],[-1,0,0],[0,0,-1]];
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  for (let u=0;u<6;u++) for(let f=0;f<6;f++) {
    if(f===u || f===(u+3)%6) continue;
    const v=cross(normals[u],normals[f]);
    const r=normals.findIndex((a)=>a.every((x,i)=>x===v[i]));
    for(let mirror=0;mirror<2;mirror++) {
      const q=mirror?(r+3)%6:r;
      maps.push([u,q,f,(u+3)%6,(q+3)%6,(f+3)%6]);
    }
  }
  maps.sort((a,b)=>Number(b.every((v,i)=>v===i))-Number(a.every((v,i)=>v===i)));
  const positions=maps.map((m)=>remapping(CC,m));
  const inv=maps.map((m)=>maps.findIndex((n)=>m.every((v,i)=>n[v]===i)));
  const compose=new Uint8Array(48*48), cm=new Uint8Array(48*18);
  for(let y=0;y<48;y++) {
    for(let z=0;z<48;z++) compose[y*48+z]=maps.findIndex((m)=>m.every((v,i)=>v===maps[y][maps[z][i]]));
    for(let m=0;m<18;m++) {
      const s=rotate(TURNS[m],maps[y]);
      const n=TURNS.findIndex((t)=>['cp','co'].every((k)=>t[k].every((v,i)=>v===s[k][i])));
      if(n<0) throw new Error('corner symmetry move');
      cm[y*18+m]=n;
    }
  }
  const c18=moveTable(40320,(n,s)=>unrank(n,8,s.cp),(s)=>rank(s.cp));
  const index=new Uint32Array(40320).fill(0xffffffff), reps=[], stabilizers=[];
  const a=new Int8Array(8), b=new Int8Array(8);
  for(let cp=0;cp<40320;cp++) {
    if(index[cp]!==0xffffffff) continue;
    const c=reps.length, stable=[]; reps.push(cp); unrank(cp,8,a);
    for(let y=0;y<48;y++) {
      const p=positions[y].pos;
      for(let i=0;i<8;i++) b[p[i]]=p[a[i]];
      const n=rank(b);
      if(index[n]===0xffffffff) index[n]=c*64+inv[y];
      if(n===cp) stable.push(y);
    }
    stabilizers.push(stable);
  }
  const packedRank=new Uint16Array(65536), perm=new Uint16Array(48*2187);
  const state=identity();
  for(let t=0;t<2187;t++) {
    setTwist(t,state);
    let pack=0;
    for(let i=0;i<8;i++) pack|=(state.co[i]===1?1<<i:state.co[i]===2?1<<(i+8):0);
    packedRank[pack]=t;
    for(let y=0;y<48;y++) {
      const {pos,mapped,ori}=positions[y];
      const sign=(CC[pos[0]].indexOf(mapped[0][1])-ori[0]+3)%3;
      let out=0;
      for(let i=0;i<8;i++) {
        const o=state.co[i]*sign%3;
        if(o) out|=1<<(pos[i]+(o===2?8:0));
      }
      perm[y*2187+t]=out;
    }
  }
  function delta(cp,y) {
    unrank(cp,8,a);
    const {pos,ori}=positions[y]; let out=0;
    for(let i=0;i<8;i++) {
      const o=(ori[i]-ori[a[i]]+3)%3;
      if(o) out|=1<<(pos[i]+(o===2?8:0));
    }
    return out;
  }
  const moves=new Uint32Array(reps.length*18), ds=new Uint16Array(moves.length);
  const stableDelta=stabilizers.map((ys,c)=>ys.map((y)=>delta(reps[c],y)));
  for(let c=0;c<reps.length;c++) for(let m=0;m<18;m++) {
    const j=c*18+m, n=c18[reps[c]*18+m], e=index[n];
    moves[j]=e; ds[j]=delta(n,e&63);
  }
  const table=new Uint8Array(reps.length*2187).fill(255), queue=new Uint32Array(table.length);
  const start=(index[0]>>>6)*2187; table[start]=0; queue[0]=start;
  let tail=1;
  for(let head=0;head<tail;head++) {
    const at=queue[head], c=(at/2187)|0, t=at-c*2187, d=table[at]+1;
    for(let m=0;m<18;m++) {
      const j=c*18+m,e=moves[j], nc=e>>>6;
      const nt=packedRank[addCornerOrientations(perm[(e&63)*2187+TWIST[t*18+m]],ds[j])];
      const n=nc*2187+nt;
      if(table[n]!==255) continue;
      table[n]=d; queue[tail++]=n;
      const ys=stabilizers[nc], dd=stableDelta[nc];
      for(let k=1;k<ys.length;k++) {
        const eq=nc*2187+packedRank[addCornerOrientations(perm[ys[k]*2187+nt],dd[k])];
        if(table[eq]===255) table[eq]=d;
      }
    }
  }
  let missing=0, max=0; for(const d of table) { if(d===255) missing++; else max=Math.max(max,d); }
  if(missing) throw new Error('incomplete corner PDB '+missing);
  console.error('corners',JSON.stringify({classes:reps.length,entries:table.length,queued:tail,max}));
  return {maps,positions,index,perm,packedRank,compose,cm,c18,moves,ds,table,delta,reps,stabilizers,stableDelta,inv};
}
function addCornerOrientations(a,b) {
  const lo=(a^b)&255, carry=a&b&255, ah=a>>>8, bh=b>>>8;
  const hi=ah^bh^carry, over=(ah&bh)|(carry&(ah^bh));
  return ((lo&~hi)|over)|((hi&~lo&~over)<<8);
}
const CORN=buildCorners();
function cornerCode(s) {
  const e=CORN.index[rank(s.cp)], y=e&63;
  const out=rotate(s,CORN.maps[y]);
  return ((e>>>6)*2187+twist(out))*48+y;
}
function cornerAdvance(code,m) {
  const at=(code/48)|0, c=(at/2187)|0, t=at-c*2187, y=code-at*48;
  m=CORN.cm[y*18+m];
  const j=c*18+m, e=CORN.moves[j], z=e&63;
  const nt=CORN.packedRank[addCornerOrientations(CORN.perm[z*2187+TWIST[t*18+m]],CORN.ds[j])];
  return ((e>>>6)*2187+nt)*48+CORN.compose[z*48+y];
}
{
  let s=identity(), code=cornerCode(s);
  for(let i=0;i<2000;i++) {
    const m=(Math.imul(i+37,1664525)>>>8)%18, next=identity();
    multiply(s,TURNS[m],next); s=next; code=cornerAdvance(code,m);
    if(CORN.table[(code/48)|0]!==CORN.table[(cornerCode(s)/48)|0]) throw new Error('corner transition mismatch '+i);
    if(i<11 && CORN.table[(code/48)|0]>i+1) throw new Error('corner distance inadmissible');
  }
  console.error('corner coordinate checks passed');
}

const CORNER_PRE_CACHE=new WeakMap();
const compareJoint=(a,b)=>Math.max(a.lower,a.hc)-Math.max(b.lower,b.hc) || a.hc-b.hc || a.lower-b.lower;
const compareCorner=(a,b)=>a.hc-b.hc || a.lower-b.lower;
function cornerPremoveJobs(record,secondary) {
  const jobs=[];
  for(const view of record.views) {
    let candidates=CORNER_PRE_CACHE.get(view);
    if(!candidates) {
      candidates=[];
      const path=[],states=Array.from({length:4},identity),temporary=identity();
      const cornerRoot=cornerCode(inverse(view.state));
      function visit(depth,last) {
        if(depth===3) {
          multiply(states[depth],view.state,temporary);
          const lower=phaseBound(codeOf(temporary));let c=cornerRoot;
          for(let i=2;i>=0;i--)c=cornerAdvance(c,FACE[path[i]]*3+2-path[i]%3);
          const hc=CORN.table[(c/48)|0];
          candidates.push({pre:path.slice(),lower,hc,index:candidates.length});return;
        }
        for(const m of NEXT[last]) {
          if(depth===0 && IN_P2[m])continue;
          path[depth]=m;multiply(states[depth],TURNS[m],states[depth+1]);visit(depth+1,FACE[m]);
        }
      }
      visit(0,6);CORNER_PRE_CACHE.set(view,candidates);
    }
    candidates=candidates.slice();
    candidates.sort((a,b)=>a.lower-b.lower || a.index-b.index);
    const seen=new Set(candidates.slice(0,96).map(c=>c.index));
    candidates.sort((a,b)=>compareJoint(a,b) || a.index-b.index);
    if(secondary) {
      for(const c of candidates.filter(c=>!seen.has(c.index)).slice(0,96))seen.add(c.index);
      candidates.sort((a,b)=>compareCorner(a,b) || a.index-b.index);
    }
    for(const candidate of candidates.filter(c=>!seen.has(c.index)).slice(0,96)) {
      let p=identity(),next=identity();
      for(const m of candidate.pre){multiply(p,TURNS[m],next);[p,next]=[next,p];}
      const state=identity();multiply(p,view.state,state);
      const v={...view,state,pre:candidate.pre};
      jobs.push({view:v,frontier:new Frontier(state),lower:candidate.lower,hc:candidate.hc});
    }
  }
  jobs.sort(secondary?compareCorner:compareJoint);
  return jobs;
}
for(const [budget,secondary] of [[16000000,false],[12000000,true]]) {
  remaining=budget;
  const targets=order().filter(r=>r.moves.length>16),quota=Math.floor(remaining/Math.max(1,targets.length));
  for(const record of targets) {
    const jobs=cornerPremoveJobs(record,secondary);(record.cornerJobs??=[]).push(...jobs);let used=0;
    for(let round=0;round<1000 && used<quota && record.moves.length>16 && remaining>0;round++) {
      const previous=remaining;
      for(const job of jobs) {
        const start=remaining,before=record.moves.length;
        work(record,job,Math.min(round===0?5000:50000,quota-used,remaining),16);used+=start-remaining;
        if(record.moves.length<before)console.error('CORNER-HIT',record.id,record.moves.length,used,job.view.pre,secondary);
        if(used>=quota || record.moves.length<=16 || remaining<=0)break;
      }
      if(previous===remaining)break;
    }
    console.error('CORNER-PREMOVE',record.id,record.moves.length,used,jobs.length,secondary);
  }
}

remaining=24000000;
const focusLongest=Math.max(...records.map(r=>r.moves.length));
const focusTargets=records.filter(r=>r.moves.length===focusLongest && r.moves.length>16)
  .sort((a,b)=>b.firstLength-a.firstLength || (a.id<b.id?-1:a.id>b.id?1:0));
// Deep continuation needs a full quantum; divided reserves measured no gains.
// The rule depends only on the computed incumbents, never elapsed time.
const focusQuota=focusTargets.length===1?remaining:0;
if(!focusQuota)remaining=0;
for(const record of focusTargets) {
  let used=0;
  while(remaining>0 && used<focusQuota && record.moves.length>16) {
    const previous=remaining;
    for(let k=0;k<6 && remaining>0 && used<focusQuota;k++) {
      const start=remaining,before=record.moves.length;
      work(record,record.jobs[k],Math.min(300000,focusQuota-used,remaining),16);
      used+=start-remaining;
      if(record.moves.length<before)console.error('FOCUS-HIT',record.id,record.moves.length,used);
    }
    if(previous===remaining)break;
  }
  console.error('FOCUS',record.id,record.moves.length,used);
}

// Packing leaves the upper half of the builder's allocation unused. These
// stacks are created only after every frozen-stage table has been built.
let partitionArena=(SYM.table.byteOffset+SYM.table.byteLength+7)&~7;
const partitionArenaEnd=SYM.table.byteOffset+SYM.moves.length/18*2187;
function partitionStorage() {
  if(partitionArena+408>partitionArenaEnd)return alloc(Uint8Array,408);
  const storage=new Uint8Array(memory.buffer,partitionArena,408);partitionArena+=408;
  return storage.fill(0);
}


const partitionWords=new Int32Array(memory.buffer),partitionBytes=new Uint8Array(memory.buffer);
const partitionPrototype=Object.create(Frontier.prototype);
Object.defineProperties(partitionPrototype,{
  initial:{get(){
    let state=this.baseState,next=identity();
    for(const m of this.prefix){multiply(state,TURNS[m],next);state=next;next=identity();}
    return state;
  }},
  target:{get(){return partitionWords[(this.ptr+396)>>>2];},set(n){partitionWords[(this.ptr+396)>>>2]=n;}},
  depth:{get(){return partitionWords[(this.ptr+392)>>>2];}}
});
partitionPrototype.collect=function(limit,cap,maximum){
  let spent=0;const endpoints=[];
  if(this.rootPending && limit>0){
    this.rootPending=false;this.target=1;spent++;
    const cp=rank(this.initial.cp),ep=rank(this.initial.ep,8),sp=slicePerm(this.initial);
    const lower=Math.max(CS[cp*24+sp],ES[ep*24+sp]);
    if(lower<=maximum)endpoints.push({cp,ep,sp,lower,path:[]});
  }
  while(spent<limit && this.target<=cap && endpoints.length<64){
    spent+=(this.nativeKernel??kernel).scan(this.ptr,limit-spent,cap,maximum);
    const length=partitionWords[(this.ptr+400)>>>2];
    if(length<0)break;
    endpointStates[0]=this.initial;
    const path=this.ptr+364;
    for(let i=0;i<length;i++)multiply(endpointStates[i],TURNS[partitionBytes[path+i]],endpointStates[i+1]);
    const state=endpointStates[length],cp=rank(state.cp),sp=slicePerm(state);
    if(length+CS[cp*24+sp]>maximum)continue;
    const ep=rank(state.ep,8),lower=Math.max(CS[cp*24+sp],ES[ep*24+sp]);
    if(length+lower<=maximum)endpoints.push({cp,ep,sp,lower,path:Array.from(partitionBytes.subarray(path,path+length))});
  }
  return {endpoints,spent};
};
function partitionFrontier(old,prefix,codes,last){
  const frontier=Object.create(partitionPrototype),storage=partitionStorage();frontier.ptr=storage.byteOffset;
  for(let axis=0;axis<3;axis++)partitionWords[(frontier.ptr+axis*104)>>>2]=codes[axis];
  partitionBytes[frontier.ptr+338]=last;
  frontier.target=phaseBound(codes[0]);frontier.rootPending=frontier.target===0;
  frontier.baseState=old.view.state;frontier.prefix=prefix;
  return frontier;
}
function partitionRoots(old) {
  return Array.from({length:3},(_,axis)=>new Uint32Array(memory.buffer,old.frontier.ptr+axis*104,26)[0]);
}

remaining=48000000;
for(const r of records)if(r.moves.length>16) {
  const jobs=[];
  for(const old of r.jobs.concat(r.polishJobs??[],r.cornerJobs??[])) {
    const roots=partitionRoots(old);
    for(const m of [9,10,11]) {
      const prefix=[m],codes=roots.map((code,axis)=>advance(code,AXIS_MOVE[axis][m]));
      const view={...old.view,prefix},frontier=partitionFrontier(old,prefix,codes,6),lower=phaseBound(codes[0]);
      jobs.push({view,frontier,lower});
    }
  }
  jobs.sort((a,b)=>a.lower+a.view.pre.length-b.lower-b.view.pre.length || a.view.pre.length-b.view.pre.length);
  r.rootJobs=jobs;r.rootCursor=0;r.rootUsed=0;
}
for(let round=0;round<1000 && remaining>0;round++) {
  const previous=remaining;
  const targets=records.filter(r=>r.moves.length>16).sort((a,b)=>b.moves.length-a.moves.length || a.rootUsed-b.rootUsed || (a.id<b.id?-1:1));
  for(const r of targets) {
    const initial=remaining,quota=Math.min(24000000,remaining),jobs=r.rootJobs;let visited=0;
    while(remaining>0 && initial-remaining<quota && r.moves.length>16 && visited<jobs.length) {
      const job=jobs[r.rootCursor++%jobs.length],before=r.moves.length;visited++;
      work(r,job,Math.min(r.rootCursor<=jobs.length?5000:50000,remaining,quota-(initial-remaining)),16);
      if(r.moves.length<before)console.error('ROOT-RAW-HIT',r.id,before,r.moves.length,p1Nodes+p2Nodes,'pre',job.view.pre,'prefix',job.view.prefix);
    }
    r.rootUsed+=initial-remaining;
    console.error('ROOT-RAW-ROUND',round,r.id,r.moves.length,initial-remaining,remaining);
    if(remaining<=0)break;
  }
  if(previous===remaining)break;
}


// The D-prefix pass is complete; these stacks will never be resumed.
for(const r of records)r.rootJobs=null;
partitionArena=(SYM.table.byteOffset+SYM.table.byteLength+7)&~7;
remaining=210000000;
for(const r of records)if(r.moves.length>16) {
  const jobs=[];
  for(const old of r.jobs.filter(j=>j.view.pre.length<=1)) {
    const roots=partitionRoots(old);
    const path=[],levels=[roots];
    function visit(depth,last) {
      if(depth===2) {
        const prefix=path.slice(),codes=levels[depth],lower=phaseBound(codes[0]);
        const view={...old.view,prefix},frontier=partitionFrontier(old,prefix,codes,last);
        jobs.push({view,frontier,lower});return;
      }
      for(const m of depth===0?ALL:NEXT[last]) {
        path[depth]=m;levels[depth+1]=levels[depth].map((code,axis)=>advance(code,AXIS_MOVE[axis][m]));visit(depth+1,FACE[m]);
      }
    }
    visit(0,6);
  }
  jobs.sort((a,b)=>a.lower+a.view.pre.length-b.lower-b.view.pre.length || a.view.pre.length-b.view.pre.length);
  r.partitionJobs=jobs;r.partitionCursor=0;r.partitionUsed=0;
}
for(let round=0;round<1000 && remaining>0;round++) {
  const previous=remaining;
  const targets=records.filter(r=>r.moves.length>16).sort((a,b)=>b.moves.length-a.moves.length || a.partitionUsed-b.partitionUsed || (a.id<b.id?-1:1));
  for(const r of targets) {
    const initial=remaining,quota=Math.min(8000000,remaining),jobs=r.partitionJobs;let visited=0;
    while(remaining>0 && initial-remaining<quota && r.moves.length>16 && visited<jobs.length) {
      const job=jobs[r.partitionCursor++%jobs.length],before=r.moves.length;visited++;
      work(r,job,Math.min(r.partitionCursor<=jobs.length?5000:50000,remaining,quota-(initial-remaining)),16);
      if(r.moves.length<before)console.error('PARTITION-HIT',r.id,before,r.moves.length,p1Nodes+p2Nodes,'pre',job.view.pre,'prefix',job.view.prefix);
    }
    r.partitionUsed+=initial-remaining;
    console.error('PARTITION-ROUND',round,r.id,r.moves.length,initial-remaining,remaining);
    if(remaining<=0)break;
  }
  if(previous===remaining)break;
}


NEXT[6]=ALL.slice();kernelTables.nextLen[6]=18;kernelTables.nextMoves.set(ALL,6*18);

function leftProductMaps(state){
  const tmap=new Uint16Array(2187),fmap=new Uint16Array(2048),smap=new Uint16Array(495),p=identity();
  for(let t=0;t<2187;t++){
    setTwist(t,p);let out=0;
    for(let i=0;i<7;i++)out=out*3+(p.co[state.cp[i]]+state.co[i])%3;
    tmap[t]=out;
  }
  for(let f=0;f<2048;f++){
    setFlip(f,p);let out=0;
    for(let i=0;i<11;i++)out=(out<<1)|(p.eo[state.ep[i]]^state.eo[i]);
    fmap[f]=out;
  }
  for(let s=0;s<495;s++){
    let mask=0;
    for(let i=0;i<12;i++)mask|=((MASKS[s]>>>state.ep[i])&1)<<i;
    smap[s]=MASK_RANK[mask];
  }
  return {t:tmap,f:fmap,s:smap};
}
function leftProductBound(maps,t,f,s){
  const e=SYM.index[maps.f[f]*495+maps.s[s]];
  const at=(e>>>4)*2187+SYM.st[maps.t[t]*16+(e&15)];
  return (SYM.table[at>>>1]>>>((at&1)*4))&15;
}
const COORDINATE_PREMOVES=new Map();
function coordinatePremoves(count){
  if(COORDINATE_PREMOVES.has(count))return COORDINATE_PREMOVES.get(count);
  function tally(depth,last){
    if(depth===count)return 1;
    let n=0;
    for(const m of NEXT[last])if(depth||!IN_P2[m])n+=tally(depth+1,FACE[m]);
    return n;
  }
  const size=tally(0,6),t=new Uint16Array(size),f=new Uint16Array(size),s=new Uint16Array(size),path=new Uint32Array(size);
  let at=0;
  function visit(depth,last,tw,fl,sl,word){
    if(depth===count){t[at]=tw;f[at]=fl;s[at]=sl;path[at++]=word;return;}
    for(const m of NEXT[last]){
      if(depth===0&&IN_P2[m])continue;
      visit(depth+1,FACE[m],TWIST[tw*18+m],FLIP[fl*18+m],SLICE[sl*18+m],word|(m<<(depth*5)));
    }
  }
  visit(0,6,0,0,SLICE_GOAL,0);
  if(at!==size)throw new Error('coordinate premove count');
  const out={t,f,s,path,count,size};COORDINATE_PREMOVES.set(count,out);return out;
}
function coordinateShortlist(view,count,take){
  const pool=coordinatePremoves(count),maps=leftProductMaps(view.state),bins=Array.from({length:10},()=>[]);
  let cutoff=9,kept=0;
  for(let i=0;i<pool.size;i++){
    const lower=leftProductBound(maps,pool.t[i],pool.f[i],pool.s[i]);
    if(lower>cutoff||bins[lower].length>=take)continue;
    bins[lower].push(i);
    if(++kept>=take){
      let total=0;
      for(let d=0;d<=cutoff;d++){total+=bins[d].length;if(total>=take){cutoff=d;break;}}
    }
  }
  const candidates=[];
  for(let lower=0;lower<10&&candidates.length<take;lower++)for(const index of bins[lower]){
    if(candidates.length===take)break;
    const word=pool.path[index],pre=Array.from({length:count},(_,d)=>(word>>>(d*5))&31);
    candidates.push({pre,lower,index});
  }
  return candidates;
}

function fiveJobs(record){
  const jobs=[];
  for(const view of record.views){
    const candidates=coordinateShortlist(view,5,192);
    for(const candidate of candidates){
      let p=identity(),next=identity();for(const m of candidate.pre){multiply(p,TURNS[m],next);[p,next]=[next,p];}
      const state=identity();multiply(p,view.state,state);const v={...view,state,pre:candidate.pre};
      jobs.push({view:v,frontier:new Frontier(state),lower:candidate.lower});
    }
    console.error('FIVE-SHORTLIST',record.id,view.reversed,view.mapBack,coordinatePremoves(5).size,candidates.length,candidates[0]?.lower,candidates.at(-1)?.lower);
  }
  jobs.sort((a,b)=>a.lower-b.lower);return jobs;
}

remaining=24000000;
for(const r of records){r.fiveUsed=0;r.fiveCursor=0;}
for(let round=0;round<1000&&remaining>0;round++){
  const previous=remaining;
  const targets=records.filter(r=>r.moves.length>16).sort((a,b)=>b.moves.length-a.moves.length||a.fiveUsed-b.fiveUsed||(a.id<b.id?-1:1));
  for(const r of targets){
    if(!r.fiveJobs)r.fiveJobs=fiveJobs(r);
    const initial=remaining,quota=Math.min(8000000,remaining),jobs=r.fiveJobs;let visited=0;
    while(remaining>0&&initial-remaining<quota&&r.moves.length>16&&visited<jobs.length){
      const job=jobs[r.fiveCursor++%jobs.length],before=r.moves.length;visited++;
      work(r,job,Math.min(r.fiveCursor<=jobs.length?5000:50000,remaining,quota-(initial-remaining)),16);
      if(r.moves.length<before)console.error('FIVE-HIT',r.id,before,r.moves.length,p1Nodes+p2Nodes,job.view.pre);
    }
    r.fiveUsed+=initial-remaining;console.error('FIVE-ROUND',round,r.id,r.moves.length,initial-remaining,remaining);
    if(remaining<=0)break;
  }
  if(previous===remaining)break;
}

for (const r of records) {
  if (!new Cube(r.state).apply(r.moves).isSolved()) throw new Error('solution replay failed ' + r.id);
  mkdirSync(join(OUTPUT, r.id), { recursive: true });
  writeFileSync(join(OUTPUT, r.id, 'solution.txt'), r.moves.map((m) => FACES[FACE[m]] + ['', '2', "'"][m % 3]).join(' ') + '\n');
  console.error(r.id, r.moves.length);
}
console.error('nodes', p1Nodes+p2Nodes);
console.error('work', JSON.stringify({ p1Nodes, p2Nodes, tailQueries, tailHits }));
console.error('tables',JSON.stringify({phaseClasses:SYM.moves.length/18,phaseEntries:SYM.moves.length/18*2187,packedPhaseBytes:SYM.table.length,wasmHeapBytes:heap,wasmCapacityBytes:memory.buffer.byteLength}));
