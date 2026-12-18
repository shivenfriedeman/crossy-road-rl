// Lane Hopper rules: world generation, movement, traffic and deaths.
// No graphics, sound or DOM in here, so it runs the same in a browser or in Node.
//
//   const { Game } = require('./game.js');
//   const game = new Game({ seed: 1 });
//   game.start();
//   game.move('up');      // up | down | left | right (queued if already mid-hop)
//   game.step(1 / 60);    // advance by dt seconds; keep dt at 0.05 or below
//   game.status           // ready | play | over
//   game.maxRow           // the score
//
// The seed is required: an integer in [0, 2^32). The same seed, moves and dt values
// always replay the same run. Nothing in here reads the clock or Math's random numbers.
//
// onEvent(type, data) is optional and fires synchronously:
//   hop, bump, land, pad, coin {row, col}, train {row}, die {cause}
// Causes of death: squash | train | drown | drift | eagle
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LaneHopper = factory();
})(typeof self !== 'undefined' ? self : this, function () {
'use strict';

const COLS = 11;
const XMIN = -13, XMAX = COLS + 13, SPAN = XMAX - XMIN;   // traffic wraps around within this range
const ROWS_BEHIND = 7, ROWS_AHEAD = 20;                   // rows simulated around the camera
const HOP_TIME = 0.11;
const TRAIN_SPEED = 26;
const EAGLE_DIST = 4.3;                                   // rows behind the camera before the hawk strikes
const MOVES = { up: [0, 1], down: [0, -1], left: [-1, 0], right: [1, 0] };

const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const lerp = (a, b, t) => a + (b - a) * t;
const diff = r => Math.min(1, Math.max(0, r) / 220);      // difficulty ramps from 0 to 1 over 220 rows

// Returned for rows that no longer exist: solid trees.
const WALL = { type: 'grass', trees: new Set(Array.from({ length: COLS }, (_, c) => c)), coins: new Set() };

// Seeded random numbers in [0, 1) (mulberry32)
function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Game {
  constructor({ seed, onEvent } = {}) {
    this.onEvent = onEvent || null;
    this.reset(seed);
  }

  // Builds a new world from a seed, kept in this.seed.
  reset(seed) {
    if (!Number.isInteger(seed) || seed < 0 || seed >= 4294967296) throw new TypeError('seed must be an integer in [0, 2^32), got ' + seed);
    this.seed = seed;
    this.rnd = makeRng(seed);
    this.status = 'ready';
    this.deathCause = null;
    this.rows = new Map();
    this.genRow = -30;
    this.plan = [];
    this.pathCol = 5;            // column kept clear of trees, so grass is always passable
    this.lastRiverDir = 1;
    this.lastSeg = 'grass';
    this.ensureRows(30);
    this.player = { x: 5, row: 0, fromX: 5, fromRow: 0, toX: 5, t: 1, hopping: false, facing: 'up', log: null, logOff: 0 };
    this.camRow = 0;
    this.maxRow = 0;
    this.coins = 0;
    this.started = false;        // the camera only creeps forward after the first hop
    this.queued = null;
  }

  start() { if (this.status === 'ready') this.status = 'play'; }

  move(dir) {
    if (this.status !== 'play') return;
    if (this.player.hopping) this.queued = dir; else this.tryMove(dir);
  }

  step(dt) {
    this.moveTraffic(dt);
    const p = this.player;
    if (this.status === 'play' && p.hopping) { p.t += dt / HOP_TIME; if (p.t >= 1) this.land(); }
    if (this.status === 'play') this.checkHazards();
    if (this.status === 'play') {
      const v = this.visRow();
      if (v > this.camRow) this.camRow += (v - this.camRow) * Math.min(1, dt * 3.2);
      if (this.started) this.camRow += (0.4 + 0.24 * diff(this.maxRow)) * dt;
    }
    // One extra row, so a renderer can look at a row's neighbour without generating it.
    this.ensureRows(Math.ceil(this.camRow) + ROWS_AHEAD + 1);
  }

  // Player position, part-way between cells during a hop
  visRow() { const p = this.player; return p.hopping ? lerp(p.fromRow, p.row, p.t) : p.row; }
  visX() { const p = this.player; return p.hopping ? lerp(p.fromX, p.toX, p.t) : p.x; }

  row(r) { if (r >= this.genRow) this.ensureRows(r + 10); return this.rows.get(r) || WALL; }

  emit(type, data) { if (this.onEvent) this.onEvent(type, data); }

  // ---------------- player ----------------
  tryMove(dir) {
    const p = this.player, v = MOVES[dir];
    p.facing = dir;
    const base = clamp(Math.round(p.x), 0, COLS - 1), tx = base + v[0], tr = p.row + v[1];
    if (tx < 0 || tx >= COLS) { this.emit('bump'); return; }
    const tRow = this.row(tr);
    if (tRow.type === 'grass' && tRow.trees.has(tx)) { this.emit('bump'); return; }
    p.fromX = p.x; p.fromRow = p.row; p.toX = tx; p.row = tr; p.t = 0; p.hopping = true; p.log = null;
    this.started = true;
    this.emit('hop');
  }

  land() {
    const p = this.player;
    p.hopping = false; p.t = 1; p.x = p.toX;
    this.emit('land');
    const R = this.row(p.row);
    if (R.type === 'river') {
      if (R.mode === 'pads') { if (!R.pads.has(p.x)) return this.die('drown'); this.emit('pad'); }
      else {
        const c = p.x + 0.5, lg = R.logs.find(l => c >= l.x - 0.3 && c <= l.x + l.len + 0.3);
        if (!lg) return this.die('drown');
        p.log = lg; p.logOff = clamp(Math.floor(c - lg.x), 0, lg.len - 1); p.x = lg.x + p.logOff;
      }
    }
    if (R.coins && R.coins.has(p.x)) {
      R.coins.delete(p.x); this.coins++;
      this.emit('coin', { row: p.row, col: p.x });
    }
    if (p.row > this.maxRow) this.maxRow = p.row;
    if (this.queued) { const q = this.queued; this.queued = null; this.tryMove(q); }
  }

  checkHazards() {
    const p = this.player, R = this.row(p.row), x = this.visX();
    if (R.type === 'road') {
      for (const c of R.cars) if (x + 0.8 > c.x + 0.07 && x + 0.2 < c.x + c.len - 0.07) return this.die('squash');
    } else if (R.type === 'rail' && R.train) {
      const t = R.train; if (x + 0.8 > t.x && x + 0.2 < t.x + t.len) return this.die('train');
    } else if (R.type === 'river' && !p.hopping && p.log) {
      p.x = p.log.x + p.logOff;
      if (p.x + 0.5 < 0 || p.x + 0.5 > COLS) return this.die('drift');
    }
    if (this.visRow() < this.camRow - EAGLE_DIST) return this.die('eagle');
  }

  die(cause) {
    this.status = 'over'; this.deathCause = cause; this.queued = null;
    this.emit('die', { cause });
  }

  // ---------------- traffic ----------------
  moveTraffic(dt) {
    const r0 = Math.floor(this.camRow) - ROWS_BEHIND, r1 = Math.ceil(this.camRow) + ROWS_AHEAD;
    for (let r = r0; r <= r1; r++) {
      const R = this.row(r);
      if (R.type === 'road' || (R.type === 'river' && R.mode === 'logs')) {
        const v = R.dir * R.speed * dt;
        for (const o of R.type === 'road' ? R.cars : R.logs) {
          o.x += v;
          if (R.dir > 0 && o.x > XMAX) o.x -= SPAN; else if (R.dir < 0 && o.x + o.len < XMIN) o.x += SPAN;
        }
      } else if (R.type === 'rail') {
        if (!R.train) {
          R.timer -= dt; R.warn = R.timer < 1.4;
          if (R.timer <= 0) {
            const len = this.ri(10, 16);
            R.train = { x: R.dir > 0 ? XMIN - len : XMAX, len };
            this.emit('train', { row: r });
          }
        } else {
          R.train.x += R.dir * TRAIN_SPEED * dt; R.warn = true;
          if (R.dir > 0 ? R.train.x > XMAX : R.train.x + R.train.len < XMIN) {
            R.train = null; R.timer = 2.5 + this.rnd() * 4.5; R.warn = false;
          }
        }
      }
    }
    if (this.rows.size > 400) for (const k of this.rows.keys()) if (k < this.camRow - 30) this.rows.delete(k);
  }

  // ---------------- world generation ----------------
  ri(a, b) { return a + Math.floor(this.rnd() * (b - a + 1)); }   // random integer, both ends included

  ensureRows(r) { while (this.genRow <= r) { this.rows.set(this.genRow, this.makeRow(this.genRow)); this.genRow++; } }

  makeRow(r) {
    if (r < -3) return this.makeGrass(r, 'wall');
    if (r <= 4) return this.makeGrass(r, 'start');
    if (!this.plan.length) this.planSegment(r);
    const p = this.plan.shift();
    if (p.type === 'road') return this.makeRoad(r);
    if (p.type === 'river') return this.makeRiver(r, p.mode);
    if (p.type === 'rail') return this.makeRail();
    return this.makeGrass(r, 'normal');
  }

  planSegment(r) {
    const d = diff(r), plan = this.plan;
    const a = 0.42, b = a + 0.24 + 0.06 * d, c = b + 0.13 + 0.05 * d;
    let type;
    for (let i = 0; i < 3; i++) {
      const x = this.rnd(); type = x < a ? 'road' : x < b ? 'river' : x < c ? 'rail' : 'grass';
      if (type !== this.lastSeg) break;
    }
    this.lastSeg = type;
    if (type === 'grass') { for (let i = this.ri(1, 3); i > 0; i--) plan.push({ type: 'grass' }); return; }
    if (type === 'road') for (let i = this.ri(1, 2 + Math.round(3 * d)); i > 0; i--) plan.push({ type: 'road' });
    if (type === 'rail') for (let i = this.ri(1, 2); i > 0; i--) plan.push({ type: 'rail' });
    if (type === 'river') {
      const n = this.ri(1, 2 + Math.round(2 * d)); let prev = null;
      for (let i = 0; i < n; i++) {
        let mode = 'logs';
        if (prev !== 'pads' && this.rnd() < (i === 0 ? 0.2 : 0.35)) mode = 'pads';
        plan.push({ type: 'river', mode }); prev = mode;
      }
    }
    if (this.rnd() < 0.8) for (let i = this.ri(1, 2); i > 0; i--) plan.push({ type: 'grass' });
  }

  makeGrass(r, kind) {
    const trees = new Set(), coins = new Set();   // "trees" are any obstacle; the renderer draws some as rocks
    if (kind === 'wall') for (let c = 0; c < COLS; c++) trees.add(c);
    else if (kind === 'start') { for (let c = 0; c < COLS; c++) if ((c < 3 || c > 7) && this.rnd() < 0.3) trees.add(c); }
    else {
      const pc = this.pathCol, npc = clamp(pc + this.ri(-1, 1), 1, COLS - 2), p = 0.16 + 0.12 * diff(r);
      for (let c = 0; c < COLS; c++) {
        if (c !== pc && c !== npc && this.rnd() < p) trees.add(c);
        else if (this.rnd() < 0.035) coins.add(c);
      }
      this.pathCol = npc;
    }
    return { type: 'grass', trees, coins };
  }

  // Cars or logs spread along a row. makeLen gives each one's length.
  fillMovers(gapMin, gapMax, makeLen) {
    const list = [], first = XMIN + this.rnd() * 4; let x = first;
    while (true) {
      const len = makeLen();
      if (x + len + gapMin > first + SPAN) break;
      list.push({ x, len });
      x += len + gapMin + this.rnd() * (gapMax - gapMin);
    }
    return list;
  }

  makeRoad(r) {
    const d = diff(r), dir = this.rnd() < 0.5 ? 1 : -1, speed = 1.3 + this.rnd() * 1.3 + d * 2.4, truckP = 0.22 + 0.15 * d;
    const cars = this.fillMovers(2.2 - d * 0.6, 7 - 2.2 * d, () => this.rnd() < truckP ? this.ri(2, 3) : 1);   // length 2+ is a truck
    const coins = new Set();
    for (let c = 0; c < COLS; c++) if (this.rnd() < 0.025) coins.add(c);
    return { type: 'road', dir, speed, cars, coins };
  }

  makeRiver(r, mode) {
    const d = diff(r);
    if (mode === 'pads') {
      const pads = new Set();
      for (let c = 0; c < COLS; c++) if (this.rnd() < 0.4) pads.add(c);
      while (pads.size < 3) pads.add(this.ri(0, COLS - 1));
      return { type: 'river', mode, pads, dir: 1 };
    }
    const dir = -this.lastRiverDir; this.lastRiverDir = dir;
    const speed = 0.9 + this.rnd() * 1.1 + d * 1.2;
    const logs = this.fillMovers(1.2, 3.2 + d, () => this.ri(2, d > 0.6 ? 3 : 4));
    return { type: 'river', mode, logs, dir, speed };
  }

  makeRail() { return { type: 'rail', dir: this.rnd() < 0.5 ? 1 : -1, train: null, timer: 1.5 + this.rnd() * 5, warn: false }; }
}

return { Game, COLS, ROWS_BEHIND, ROWS_AHEAD, EAGLE_DIST, HOP_TIME };
});
