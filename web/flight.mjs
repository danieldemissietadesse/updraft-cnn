import {ConvDQN, GRID_H, GRID_W} from './dqn.js';

export const RINGS = 12;
export const INTERVAL = 16;
export const RADIUS = 0.148;
export const STEP_MS = 100;
export const SETTINGS = Object.freeze({
  batch: 16, minReplay: 320, replayCap: 6000, targetSync: 200,
  epsStart: 0.85, epsEnd: 0.025, epsDecay: 16000, gamma: 0.95, lr: 0.001
});

export function randomStream(seed) {
  let x = seed >>> 0;
  return () => {
    x = (Math.imul(1664525, x) + 1013904223) >>> 0;
    return x / 4294967296;
  };
}

export function course(seed) {
  const random = randomStream(seed ^ 0x7d8ab31f);
  let y = 0.5;
  random(); random();
  return Array.from({length: RINGS}, () => {
    const next = 0.235 + 0.53 * random();
    y += Math.max(-0.23, Math.min(0.23, next - y));
    return y;
  });
}

export function launch() {
  return {tick:0, y:0.5, vy:0, hits:0, points:0, boundary:false, done:false};
}

// One tick = 100 ms. Lift applies an upward impulse. Coasting lets gravity act.
// A missed ring loses its points but never cuts a run short.
export function advance(state, route, lift) {
  if (state.done) throw Error('Flight already finished');
  let vy = lift ? -0.035 : Math.min(0.062, state.vy + 0.0075);
  let y = state.y + vy;
  const boundary = y < 0.045 || y > 0.955;
  if (boundary) {
    y = Math.max(0.045, Math.min(0.955, y));
    vy = 0;
  }
  const tick = state.tick + 1;
  const target = route[Math.floor(state.tick / INTERVAL)];
  const d = Math.abs(y - target);
  const crossing = tick % INTERVAL === 0;
  const hit = crossing && d <= RADIUS;
  const earned = hit ? 50 + Math.round(50 * (1 - d / RADIUS)) : 0;
  const reward = 0.04 - d * 0.65 - (boundary ? 0.8 : 0) +
    (crossing ? (hit ? earned / 100 : -0.7) : 0);
  return {
    tick, y, vy, hits: state.hits + Number(hit), points: state.points + earned,
    boundary, crossing, hit, earned, reward, done: tick === route.length * INTERVAL
  };
}

export function observe(s, route) {
  if (s.done) return null;
  const next = Math.floor(s.tick / INTERVAL);
  const remaining = INTERVAL - s.tick % INTERVAL;
  const grid = new Float32Array(GRID_H * GRID_W + 4);
  // Each column covers four ticks of travel. A lit cell is inside a ring.
  for (let i = next; i < route.length; i++) {
    const column = Math.floor(((i + 1) * INTERVAL - s.tick - 1) / 4);
    if (column >= GRID_W) break;
    for (let r = 0; r < GRID_H; r++) {
      if (Math.abs((r + 0.5) / GRID_H - route[i]) <= RADIUS) grid[r * GRID_W + column] = 1;
    }
  }
  grid.set([2 * s.y - 1, s.vy * 16, remaining / INTERVAL, 3 * (route[next] - s.y)], GRID_H * GRID_W);
  return grid;
}

export function network(seed = 41) {
  return new ConvDQN(SETTINGS, randomStream(seed));
}

export class Trainer {
  model = network();
  episode = 0;
  route = course(this.episode);
  state = launch();
  last = null;

  step() {
    const obs = observe(this.state, this.route);
    const action = this.model.act(obs);
    this.state = advance(this.state, this.route, action);
    this.model.observe(obs, action, this.state.reward, observe(this.state, this.route));
    if (this.state.done) {
      this.last = this.state;
      this.route = course(++this.episode);
      this.state = launch();
    }
  }
}

export function evaluate(model, start, n) {
  const scores = [];
  for (let seed = start; seed < start + n; seed++) {
    const route = course(seed);
    let s = launch();
    while (!s.done) s = advance(s, route, model.act(observe(s, route), true));
    scores.push({seed, hits:s.hits, points:s.points});
  }
  const average = key => scores.reduce((a,b) => a + b[key], 0) / scores.length;
  return {rings:average('hits'), points:average('points'), scores};
}
