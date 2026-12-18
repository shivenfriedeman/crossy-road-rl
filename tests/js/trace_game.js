// Plays Lane Hopper runs headless and prints a hash of the full game state after every tick.
// Used by tests/test_determinism.py.
//
//   echo '{"cases": [...]}' | node tests/js/trace_game.js
//
// Each case: { seed, ticks, dt, policy, policySeed, moveProb, warmup? }
//   policy      'random' | 'peek' | 'wait' (see choose below)
//   policySeed  seeds the scripted player (its own RNG, separate from the game's)
//   moveProb    chance of pressing (random) or of considering a hop (peek) on each tick
//   warmup      { seed, ticks }: play another world first, then reset(seed) on the same Game
//
// The clock and Math.random are replaced with functions that throw, so any use of them
// by the game rules fails the run.
'use strict';
const crypto = require('crypto');
const path = require('path');

const forbid = name => () => { throw new Error(name + ' was called: game rules must not use it'); };
Math.random = forbid('Math.random');
Date.now = forbid('Date.now');
globalThis.performance.now = forbid('performance.now');
globalThis.requestAnimationFrame = forbid('requestAnimationFrame');

const { Game } = require(path.join(__dirname, '..', '..', 'lane-hopper', 'game.js'));

// mulberry32, copied so the scripted player never touches the game's RNG
function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Everything the rules keep between ticks. Set and array order is kept as is, since it is state too.
function snapshot(g) {
  const p = g.player;
  const rows = [];
  for (const [r, R] of g.rows) {
    rows.push([r, R.type, R.mode, R.dir, R.speed, R.timer, R.warn,
      R.cars ? R.cars.map(o => [o.x, o.len]) : null,
      R.logs ? R.logs.map(o => [o.x, o.len]) : null,
      R.train ? [R.train.x, R.train.len] : null,
      R.trees ? [...R.trees] : null, R.coins ? [...R.coins] : null, R.pads ? [...R.pads] : null]);
  }
  const player = Object.assign({}, p, { log: p.log ? [p.log.x, p.log.len] : null });
  return JSON.stringify([g.seed, g.status, g.deathCause, g.camRow, g.maxRow, g.coins, g.started, g.queued,
    g.genRow, g.pathCol, g.lastRiverDir, g.lastSeg, g.plan, player, rows]);
}

const DIRS = ['up', 'up', 'up', 'left', 'right', 'down'];   // leans forward so runs get somewhere
const STEP = { up: [0, 1], down: [0, -1], left: [-1, 0], right: [1, 0], stay: [0, 0] };
const COLS = 11, HOP = 0.11;

// Is cell (col, row) safe to be in from now until `until` seconds from now? Looks at traffic only.
function safe(game, col, row, until) {
  if (col < 0 || col >= COLS) return false;
  const R = game.row(row);
  if (R.type === 'grass') return !R.trees.has(col);
  if (R.type === 'rail') return !R.train && !R.warn;
  if (R.type === 'river') {
    if (R.mode === 'pads') return R.pads.has(col);
    const c = col + 0.5, land = R.dir * R.speed * HOP;
    return R.logs.some(l => c >= l.x + land + 0.2 && c <= l.x + land + l.len - 0.2 &&
      col + R.dir * R.speed * until >= 0.5 && col + R.dir * R.speed * until <= COLS - 1.5);
  }
  for (let t = 0; t <= until; t += 1 / 30) {
    for (const o of R.cars) {
      const x = o.x + R.dir * R.speed * t;
      if (col + 1.1 > x && col - 0.1 < x + o.len) return false;
    }
  }
  return true;
}

// Scripted players. 'random' presses random keys; 'peek' looks at traffic and hops when it is
// clear, so runs go much further; 'wait' hops once and then stands still until the eagle comes.
function choose(game, policy, rng, moveProb) {
  if (policy === 'random') return rng() < moveProb ? DIRS[Math.floor(rng() * DIRS.length)] : null;
  const p = game.player;
  if (policy === 'wait') return game.started ? null : 'up';
  if (p.hopping || game.queued || rng() >= moveProb) return null;
  const x = Math.round(p.x), horizon = HOP + 0.35;
  const order = rng() < 0.15 ? ['left', 'right', 'up', 'stay', 'down'] : ['up', 'stay', 'left', 'right', 'down'];
  if (rng() < 0.5) { const i = order.indexOf('left'), j = order.indexOf('right'); order[i] = 'right'; order[j] = 'left'; }
  for (const d of order) {
    const [dx, dr] = STEP[d];
    if (safe(game, x + dx, p.row + dr, horizon)) return d === 'stay' ? null : d;
  }
  return null;
}

function play(game, ticks, dt, rng, moveProb, hashes, policy = 'random') {
  game.start();
  for (let i = 0; i < ticks && game.status === 'play'; i++) {
    const d = choose(game, policy, rng, moveProb);
    if (d) game.move(d);
    game.step(dt);
    if (hashes) hashes.push(crypto.createHash('sha1').update(snapshot(game)).digest('hex').slice(0, 16));
  }
}

function runCase(c) {
  const events = [];
  const onEvent = (type, data) => events.push(data ? type + ':' + JSON.stringify(data) : type);
  let game;
  if (c.warmup) {
    game = new Game({ seed: c.warmup.seed, onEvent: () => {} });
    play(game, c.warmup.ticks, c.dt, makeRng(c.warmup.seed + 1), c.moveProb, null);
    game.onEvent = onEvent;
    game.reset(c.seed);
  } else {
    game = new Game({ seed: c.seed, onEvent });
  }
  const hashes = [crypto.createHash('sha1').update(snapshot(game)).digest('hex').slice(0, 16)];
  play(game, c.ticks, c.dt, makeRng(c.policySeed), c.moveProb, hashes, c.policy);
  return { seed: c.seed, ticks: hashes.length - 1, status: game.status, deathCause: game.deathCause,
    maxRow: game.maxRow, coins: game.coins, events, hashes };
}

let input = '';
process.stdin.on('data', d => { input += d; });
process.stdin.on('end', () => {
  const { cases } = JSON.parse(input);
  process.stdout.write(JSON.stringify(cases.map(runCase)));
});
