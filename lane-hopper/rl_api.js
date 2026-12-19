// The RL interface to Lane Hopper: actions in, observations and rewards out.
// Wraps game.js only (no graphics), so it runs the same in a browser page (rl.html) or in Node.
//
//   rlEnv.config(opts)        // set options (below); returns the full config
//   rlEnv.reset(seed)         // -> obs. Env 0 only; obs is a flat array of bytes (0-255)
//   rlEnv.step(action)        // -> { obs, reward, terminated, truncated, done, info }. Env 0 only
//   rlEnv.resetBatch(seeds)   // -> { obs: base64 bytes of every env's obs, info: [...] }
//   rlEnv.stepBatch(actions, resetSeeds?)
//                             // -> { obs: base64, reward: [], terminated: [], truncated: [], info: [],
//                             //      terminal_obs: { i: base64 } }
//
// In the batch calls a null seed or action leaves that env untouched (its info comes back null).
// With resetSeeds, an env whose episode ends is reset at once with resetSeeds[i]: obs then holds the
// new episode's first observation, terminal_obs[i] the last one of the old episode, and
// info[i].reset_info the new episode's info.
//
// Actions: 0 = no-op, 1 = forward, 2 = back, 3 = left, 4 = right.
// One step applies the action, then runs ticksPerStep ticks of dt seconds (default 12 x 1/60 s = 0.2 s,
// so a hop, which takes 0.11 s, always lands within its step).
//
// Grid observation: uint8, shape [CHANNELS.length, OBS_ROWS, OBS_COLS], values 0-255 meaning 0-1.
// Rows run from 10 ahead of the player (top) to 4 behind (bottom). Columns cover the 11 play columns
// plus 5 on each side, so traffic is visible before it arrives. Channels are listed in CHANNELS.
//
// Reward terms (each one set to 0 turns it off):
//   progress  per new maximum row reached (never for re-reaching an old row, so no forward-back farming)
//   death     once, on the step the player dies (not on timeout)
//   idle      every step once idleAfter steps have passed without a new maximum row
//   coin      per coin picked up
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./game.js'));
  else root.LaneHopperRL = factory(root.LaneHopper);
})(typeof self !== 'undefined' ? self : this, function (LH) {
'use strict';

const { Game, COLS, EAGLE_DIST } = LH;
const ACTIONS = [null, 'up', 'down', 'left', 'right'];
const CHANNELS = ['grass', 'road', 'river', 'rail', 'blocked', 'hazard', 'platform',
  'flow_right', 'flow_left', 'rail_warning', 'coin', 'player', 'eagle'];
const CH = Object.fromEntries(CHANNELS.map((n, i) => [n, i]));
const ROWS_BACK = 4, ROWS_FWD = 10, OBS_ROWS = ROWS_BACK + 1 + ROWS_FWD;
const MARGIN = 5, OBS_COLS = COLS + 2 * MARGIN;
const OBS_SIZE = CHANNELS.length * OBS_ROWS * OBS_COLS;
const MAX_SPEED = 5;   // fastest car; logs are slower. Trains are shown as full speed.

const DEFAULTS = {
  ticksPerStep: 12,
  dt: 1 / 60,
  maxSteps: 2000,
  obsMode: 'grid',
  numEnvs: 1,
  reward: { progress: 1, death: -1, idle: -0.02, idleAfter: 10, coin: 0 },
};

const clamp01 = v => v < 0 ? 0 : v > 1 ? 1 : v;

// Writes a fraction of each cell covered by the span [x0, x1) into channel ch of row y.
function paintSpan(out, base, ch, y, x0, x1) {
  const rowBase = base + (ch * OBS_ROWS + y) * OBS_COLS;
  const j0 = Math.max(0, Math.floor(x0) + MARGIN), j1 = Math.min(OBS_COLS - 1, Math.ceil(x1) - 1 + MARGIN);
  for (let j = j0; j <= j1; j++) {
    const c = j - MARGIN, cover = Math.min(x1, c + 1) - Math.max(x0, c);
    if (cover > 0) out[rowBase + j] = Math.min(255, out[rowBase + j] + Math.round(cover * 255));
  }
}

function fillRow(out, base, ch, y, v) {
  const rowBase = base + (ch * OBS_ROWS + y) * OBS_COLS, b = Math.round(clamp01(v) * 255);
  for (let j = 0; j < OBS_COLS; j++) out[rowBase + j] = b;
}

// Encodes the game around the player into out[base ... base + OBS_SIZE). Reads state only:
// it must never call game.row(), which would generate rows early and change the world.
function encodeGrid(game, out, base) {
  out.fill(0, base, base + OBS_SIZE);
  const p = game.player, px = game.visX(), pr = p.row;
  const eagleLine = game.camRow - EAGLE_DIST - pr;      // rows (relative to the player) the eagle has reached
  for (let k = -ROWS_BACK; k <= ROWS_FWD; k++) {
    const y = ROWS_FWD - k, r = pr + k;
    let R = game.rows.get(r);
    if (!R && r < game.genRow) R = null;                  // dropped or never-built rows behind: solid wall
    // eagle: reaches 1 when this row is taken; the fraction before that shows it coming
    fillRow(out, base, CH.eagle, y, eagleLine - k + 1);
    for (let j = 0; j < OBS_COLS; j++) {
      const c = j - MARGIN, off = (y * OBS_COLS) + j;
      const blocked = c < 0 || c >= COLS || !R || (R.type === 'grass' && R.trees.has(c));
      if (blocked) out[base + CH.blocked * OBS_ROWS * OBS_COLS + off] = 255;
      if (R && R.coins && R.coins.has(c)) out[base + CH.coin * OBS_ROWS * OBS_COLS + off] = 255;
      if (R && R.type === 'river' && R.mode === 'pads' && R.pads.has(c)) out[base + CH.platform * OBS_ROWS * OBS_COLS + off] = 255;
    }
    if (!R) { fillRow(out, base, CH.grass, y, 1); continue; }
    fillRow(out, base, CH[R.type], y, 1);
    const flow = R.dir > 0 ? CH.flow_right : CH.flow_left;
    if (R.type === 'road') {
      fillRow(out, base, flow, y, R.speed / MAX_SPEED);
      for (const o of R.cars) paintSpan(out, base, CH.hazard, y, o.x, o.x + o.len);
    } else if (R.type === 'river' && R.mode === 'logs') {
      fillRow(out, base, flow, y, R.speed / MAX_SPEED);
      for (const o of R.logs) paintSpan(out, base, CH.platform, y, o.x, o.x + o.len);
    } else if (R.type === 'rail') {
      if (R.warn) fillRow(out, base, CH.rail_warning, y, 1);
      if (R.train) { fillRow(out, base, flow, y, 1); paintSpan(out, base, CH.hazard, y, R.train.x, R.train.x + R.train.len); }
    }
    if (k === 0) paintSpan(out, base, CH.player, y, px, px + 1);
  }
}

// One game plus the bookkeeping for rewards and episode length.
class Env {
  constructor(cfg) { this.cfg = cfg; this.game = new Game({ seed: 0 }); this.done = true; }

  reset(seed) {
    this.game.reset(seed);
    this.game.start();
    this.steps = 0;
    this.sinceProgress = 0;
    this.done = false;
    return this.info(false);
  }

  step(action) {
    if (this.done) throw new Error('step() called on a finished episode; call reset() first');
    if (!Number.isInteger(action) || action < 0 || action >= ACTIONS.length) throw new RangeError('bad action ' + action);
    const g = this.game, { ticksPerStep, dt, maxSteps } = this.cfg, w = this.cfg.reward;
    const prevMax = g.maxRow, prevCoins = g.coins;
    if (ACTIONS[action]) g.move(ACTIONS[action]);
    for (let t = 0; t < ticksPerStep && g.status === 'play'; t++) g.step(dt);
    this.steps++;
    const gained = g.maxRow - prevMax;
    this.sinceProgress = gained > 0 ? 0 : this.sinceProgress + 1;
    const terminated = g.status === 'over';
    const truncated = !terminated && this.steps >= maxSteps;
    const terms = {
      progress: w.progress * gained,
      death: terminated ? w.death : 0,
      idle: !terminated && this.sinceProgress >= w.idleAfter ? w.idle : 0,
      coin: w.coin * (g.coins - prevCoins),
    };
    this.done = terminated || truncated;
    const info = this.info(truncated);
    info.reward_terms = terms;
    return { reward: terms.progress + terms.death + terms.idle + terms.coin, terminated, truncated, info };
  }

  info(truncated) {
    const g = this.game;
    return { score: g.maxRow, max_row: g.maxRow, coins: g.coins, steps: this.steps, seed: g.seed,
      death_cause: g.deathCause || (truncated ? 'timeout' : null) };
  }
}

function toBase64(bytes) {
  if (bytes.toBase64) return bytes.toBase64();   // built in to recent Chromium; much faster than btoa
  if (typeof Buffer !== 'undefined') return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

class RlApi {
  constructor() { this.config(DEFAULTS); }

  config(opts = {}) {
    const prev = this.cfg || DEFAULTS;
    const cfg = Object.assign({}, prev, opts, { reward: Object.assign({}, prev.reward, opts.reward) });
    for (const k of Object.keys(opts)) if (!(k in DEFAULTS)) throw new Error('unknown config option ' + k);
    for (const k of Object.keys(opts.reward || {})) if (!(k in DEFAULTS.reward)) throw new Error('unknown reward term ' + k);
    if (cfg.obsMode !== 'grid') throw new Error("obsMode '" + cfg.obsMode + "' is not built yet; only 'grid'");
    if (!Number.isInteger(cfg.ticksPerStep) || cfg.ticksPerStep < 1) throw new Error('ticksPerStep must be a positive integer');
    if (!(cfg.dt > 0 && cfg.dt <= 0.05)) throw new Error('dt must be in (0, 0.05]');
    this.cfg = cfg;
    if (!this.envs || this.envs.length !== cfg.numEnvs) {
      this.envs = Array.from({ length: cfg.numEnvs }, () => new Env(cfg));
      this.obs = new Uint8Array(OBS_SIZE * cfg.numEnvs);
    }
    for (const e of this.envs) e.cfg = cfg;
    return JSON.parse(JSON.stringify(cfg));
  }

  spec() { return { channels: CHANNELS, shape: [CHANNELS.length, OBS_ROWS, OBS_COLS], numActions: ACTIONS.length }; }

  // single env (env 0), as in the contract
  reset(seed) { this.envs[0].reset(seed); return Array.from(this.encode(0)); }
  step(action) {
    const r = this.envs[0].step(action);
    return Object.assign({ obs: Array.from(this.encode(0)), done: r.terminated || r.truncated }, r);
  }

  // many envs in one call; observations come back as one base64 byte string
  resetBatch(seeds) {
    this.checkCount(seeds, 'seeds');
    const info = seeds.map((s, i) => {
      if (s === null || s === undefined) return null;
      const inf = this.envs[i].reset(s); this.encode(i); return inf;
    });
    return { obs: toBase64(this.obs), info };
  }
  stepBatch(actions, resetSeeds = null) {
    this.checkCount(actions, 'actions');
    if (resetSeeds !== null) this.checkCount(resetSeeds, 'resetSeeds');
    const n = this.envs.length, reward = new Array(n).fill(0), terminated = new Array(n).fill(false);
    const truncated = new Array(n).fill(false), info = new Array(n).fill(null), terminal_obs = {};
    for (let i = 0; i < n; i++) {
      if (actions[i] === null || actions[i] === undefined) continue;
      const r = this.envs[i].step(actions[i]);
      reward[i] = r.reward; terminated[i] = r.terminated; truncated[i] = r.truncated; info[i] = r.info;
      const seed = resetSeeds && resetSeeds[i];
      if ((r.terminated || r.truncated) && seed !== null && seed !== undefined) {
        terminal_obs[i] = toBase64(this.encode(i));
        info[i].reset_info = this.envs[i].reset(seed);
      }
      this.encode(i);
    }
    return { obs: toBase64(this.obs), reward, terminated, truncated, info, terminal_obs };
  }

  checkCount(list, name) {
    if (!Array.isArray(list) || list.length !== this.envs.length) throw new Error(`expected ${this.envs.length} ${name}`);
  }
  encode(i) { encodeGrid(this.envs[i].game, this.obs, i * OBS_SIZE); return this.obs.subarray(i * OBS_SIZE, (i + 1) * OBS_SIZE); }
}

return { RlApi, CHANNELS, OBS_ROWS, OBS_COLS, OBS_SIZE, ACTIONS, DEFAULTS, encodeGrid };
});
