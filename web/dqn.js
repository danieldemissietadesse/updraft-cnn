// ─────────────────────────────────────────────────────────────────────────────
// A tiny convolutional Deep-Q-Network adapted for Updraft, implemented from scratch
// in plain TypeScript (no ML library). Runs entirely in the browser.
//
//   Input  : a GRID_H×GRID_W occupancy grid of the ring apertures ahead (1 channel)
//            + SCALARS extra state features (glider y, vy, range, ring offset)
//   Conv   : F filters of K×K, valid stride-1  → ReLU  → flatten
//   Concat : [conv features , scalars]
//   Dense  : → HH ReLU → 2 linear outputs (Q[coast], Q[lift])
//
// Trained with Double-DQN: ε-greedy behaviour, experience replay, a periodically
// synced target network, Huber-clipped TD error, and the Adam optimiser. Real
// forward + backprop — the weights genuinely change as it plays and fails.
// ─────────────────────────────────────────────────────────────────────────────
export const GRID_H = 10;
export const GRID_W = 6;
export const SCALARS = 4;
export const K = 3; // conv kernel
export const F = 6; // conv filters
export const OH = GRID_H - K + 1; // 8
export const OW = GRID_W - K + 1; // 4
export const CONV_OUT = F * OH * OW; // 192
export const FC_IN = CONV_OUT + SCALARS; // 196
export const HH = 32; // dense hidden units
export const ACTIONS = 2;
export const OBS_LEN = GRID_H * GRID_W + SCALARS; // 64
const adamFor = (n) => ({ m: new Float32Array(n), v: new Float32Array(n) });
const newCache = () => ({
    grid: new Float32Array(GRID_H * GRID_W),
    scal: new Float32Array(SCALARS),
    convPre: new Float32Array(CONV_OUT),
    convPost: new Float32Array(CONV_OUT),
    fc: new Float32Array(FC_IN),
    hPre: new Float32Array(HH),
    h: new Float32Array(HH),
    q: new Float32Array(ACTIONS),
});
// Box–Muller normal sample from a caller-supplied random stream.
function randn(random) {
    let u = 0;
    let v = 0;
    while (u === 0)
        u = random();
    while (v === 0)
        v = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
export class ConvDQN {
    // online params
    cw; // conv weights F*K*K
    cb; // conv bias F
    w1; // HH*FC_IN
    b1; // HH
    w2; // ACTIONS*HH
    b2; // ACTIONS
    // target params
    tcw;
    tcb;
    tw1;
    tb1;
    tw2;
    tb2;
    // adam state
    aCw;
    aCb;
    aW1;
    aB1;
    aW2;
    aB2;
    adamT = 0;
    cfg;
    replay = [];
    head = 0;
    epsilon;
    envSteps = 0; // observations seen
    trainSteps = 0;
    lastLoss = 0;
    // live viz (filled on each act())
    vizConv = new Float32Array(CONV_OUT);
    vizHidden = new Float32Array(HH);
    vizQ = new Float32Array(ACTIONS);
    vizAction = 0;
    random;
    constructor(cfg = {}, random = Math.random) {
        this.random = random;
        this.cfg = {
            gamma: cfg.gamma ?? 0.99,
            lr: cfg.lr ?? 1e-3,
            batch: cfg.batch ?? 32,
            replayCap: cfg.replayCap ?? 10000,
            minReplay: cfg.minReplay ?? 400,
            targetSync: cfg.targetSync ?? 300,
            epsStart: cfg.epsStart ?? 1.0,
            epsEnd: cfg.epsEnd ?? 0.05,
            epsDecay: cfg.epsDecay ?? 12000,
            updates: cfg.updates ?? 1,
        };
        this.epsilon = this.cfg.epsStart;
        const convScale = Math.sqrt(2 / (K * K));
        const w1Scale = Math.sqrt(2 / FC_IN);
        const w2Scale = Math.sqrt(1 / HH);
        this.cw = new Float32Array(F * K * K).map(() => randn(random) * convScale);
        this.cb = new Float32Array(F);
        this.w1 = new Float32Array(HH * FC_IN).map(() => randn(random) * w1Scale);
        this.b1 = new Float32Array(HH);
        this.w2 = new Float32Array(ACTIONS * HH).map(() => randn(random) * w2Scale);
        this.b2 = new Float32Array(ACTIONS);
        this.tcw = this.cw.slice();
        this.tcb = this.cb.slice();
        this.tw1 = this.w1.slice();
        this.tb1 = this.b1.slice();
        this.tw2 = this.w2.slice();
        this.tb2 = this.b2.slice();
        this.aCw = adamFor(this.cw.length);
        this.aCb = adamFor(this.cb.length);
        this.aW1 = adamFor(this.w1.length);
        this.aB1 = adamFor(this.b1.length);
        this.aW2 = adamFor(this.w2.length);
        this.aB2 = adamFor(this.b2.length);
    }
    // forward pass; writes into `c`. If target=true uses target params.
    forward(obs, c, target = false) {
        const cw = target ? this.tcw : this.cw;
        const cb = target ? this.tcb : this.cb;
        const w1 = target ? this.tw1 : this.w1;
        const b1 = target ? this.tb1 : this.b1;
        const w2 = target ? this.tw2 : this.w2;
        const b2 = target ? this.tb2 : this.b2;
        for (let i = 0; i < GRID_H * GRID_W; i++)
            c.grid[i] = obs[i];
        for (let i = 0; i < SCALARS; i++)
            c.scal[i] = obs[GRID_H * GRID_W + i];
        // conv (valid)
        for (let f = 0; f < F; f++) {
            const wOff = f * K * K;
            for (let oy = 0; oy < OH; oy++) {
                for (let ox = 0; ox < OW; ox++) {
                    let sum = cb[f];
                    for (let ky = 0; ky < K; ky++) {
                        const row = (oy + ky) * GRID_W;
                        const kr = wOff + ky * K;
                        for (let kx = 0; kx < K; kx++) {
                            sum += cw[kr + kx] * c.grid[row + (ox + kx)];
                        }
                    }
                    const oi = f * OH * OW + oy * OW + ox;
                    c.convPre[oi] = sum;
                    c.convPost[oi] = sum > 0 ? sum : 0;
                }
            }
        }
        // fc input = convPost ++ scalars
        for (let i = 0; i < CONV_OUT; i++)
            c.fc[i] = c.convPost[i];
        for (let i = 0; i < SCALARS; i++)
            c.fc[CONV_OUT + i] = c.scal[i];
        // dense1
        for (let j = 0; j < HH; j++) {
            let sum = b1[j];
            const off = j * FC_IN;
            for (let i = 0; i < FC_IN; i++)
                sum += w1[off + i] * c.fc[i];
            c.hPre[j] = sum;
            c.h[j] = sum > 0 ? sum : 0;
        }
        // dense2 (linear)
        for (let k = 0; k < ACTIONS; k++) {
            let sum = b2[k];
            const off = k * HH;
            for (let j = 0; j < HH; j++)
                sum += w2[off + j] * c.h[j];
            c.q[k] = sum;
        }
    }
    _c = newCache();
    /** ε-greedy action. Also records activations for visualization. */
    act(obs, greedy = false) {
        this.forward(obs, this._c, false);
        this.vizConv.set(this._c.convPost);
        this.vizHidden.set(this._c.h);
        this.vizQ.set(this._c.q);
        let a;
        if (!greedy && this.random() < this.epsilon) {
            a = this.random() < 0.5 ? 1 : 0;
        }
        else {
            a = this._c.q[1] > this._c.q[0] ? 1 : 0;
        }
        this.vizAction = a;
        return a;
    }
    /** Store a transition, anneal ε, and run one training step. */
    observe(obs, a, r, next) {
        const t = { obs, a, r, next };
        if (this.replay.length < this.cfg.replayCap)
            this.replay.push(t);
        else {
            this.replay[this.head] = t;
            this.head = (this.head + 1) % this.cfg.replayCap;
        }
        this.envSteps++;
        const { epsStart, epsEnd, epsDecay } = this.cfg;
        this.epsilon = Math.max(epsEnd, epsStart - (epsStart - epsEnd) * (this.envSteps / epsDecay));
        if (this.replay.length >= this.cfg.minReplay) {
            for (let u = 0; u < this.cfg.updates; u++)
                this.trainStep();
        }
    }
    gCw = new Float32Array(F * K * K);
    gCb = new Float32Array(F);
    gW1 = new Float32Array(HH * FC_IN);
    gB1 = new Float32Array(HH);
    gW2 = new Float32Array(ACTIONS * HH);
    gB2 = new Float32Array(ACTIONS);
    cTrain = newCache();
    cTarget = newCache();
    cOnlineNext = newCache();
    sDh = new Float32Array(HH);
    sDfc = new Float32Array(FC_IN);
    trainStep() {
        this.gCw.fill(0);
        this.gCb.fill(0);
        this.gW1.fill(0);
        this.gB1.fill(0);
        this.gW2.fill(0);
        this.gB2.fill(0);
        const { batch, gamma } = this.cfg;
        const n = this.replay.length;
        let lossSum = 0;
        for (let b = 0; b < batch; b++) {
            const tr = this.replay[(this.random() * n) | 0];
            // target: Double-DQN — pick argmax action with online net, value with target net
            let target = tr.r;
            if (tr.next) {
                this.forward(tr.next, this.cOnlineNext, false);
                const aStar = this.cOnlineNext.q[1] > this.cOnlineNext.q[0] ? 1 : 0;
                this.forward(tr.next, this.cTarget, true);
                target = tr.r + gamma * this.cTarget.q[aStar];
            }
            // forward online on current obs
            const c = this.cTrain;
            this.forward(tr.obs, c, false);
            // TD error on taken action; Huber loss, gradient clipped to [-1,1]
            let dq = c.q[tr.a] - target;
            const ad = Math.abs(dq);
            lossSum += ad <= 1 ? 0.5 * dq * dq : ad - 0.5;
            if (dq > 1)
                dq = 1;
            else if (dq < -1)
                dq = -1;
            // ── backward ──
            // dense2
            const dh = this.sDh;
            for (let j = 0; j < HH; j++)
                dh[j] = 0;
            const off2 = tr.a * HH;
            for (let j = 0; j < HH; j++) {
                this.gW2[off2 + j] += dq * c.h[j];
                dh[j] += dq * this.w2[off2 + j];
            }
            this.gB2[tr.a] += dq;
            // dense1
            const dfc = this.sDfc;
            for (let i = 0; i < FC_IN; i++)
                dfc[i] = 0;
            for (let j = 0; j < HH; j++) {
                const g = c.hPre[j] > 0 ? dh[j] : 0;
                if (g === 0)
                    continue;
                this.gB1[j] += g;
                const off = j * FC_IN;
                for (let i = 0; i < FC_IN; i++) {
                    this.gW1[off + i] += g * c.fc[i];
                    dfc[i] += g * this.w1[off + i];
                }
            }
            // conv (only first CONV_OUT entries of dfc matter; scalars are inputs)
            for (let f = 0; f < F; f++) {
                const wOff = f * K * K;
                for (let oy = 0; oy < OH; oy++) {
                    for (let ox = 0; ox < OW; ox++) {
                        const oi = f * OH * OW + oy * OW + ox;
                        const g = c.convPre[oi] > 0 ? dfc[oi] : 0;
                        if (g === 0)
                            continue;
                        this.gCb[f] += g;
                        for (let ky = 0; ky < K; ky++) {
                            const row = (oy + ky) * GRID_W;
                            const kr = wOff + ky * K;
                            for (let kx = 0; kx < K; kx++) {
                                this.gCw[kr + kx] += g * c.grid[row + (ox + kx)];
                            }
                        }
                    }
                }
            }
        }
        this.lastLoss = lossSum / batch;
        const inv = 1 / batch;
        this.adamT++;
        this.adamUpdate(this.cw, this.gCw, this.aCw, inv);
        this.adamUpdate(this.cb, this.gCb, this.aCb, inv);
        this.adamUpdate(this.w1, this.gW1, this.aW1, inv);
        this.adamUpdate(this.b1, this.gB1, this.aB1, inv);
        this.adamUpdate(this.w2, this.gW2, this.aW2, inv);
        this.adamUpdate(this.b2, this.gB2, this.aB2, inv);
        this.trainSteps++;
        if (this.trainSteps % this.cfg.targetSync === 0)
            this.syncTarget();
    }
    adamUpdate(p, g, a, scale) {
        const b1 = 0.9;
        const b2 = 0.999;
        const eps = 1e-8;
        const lr = this.cfg.lr;
        const bc1 = 1 - Math.pow(b1, this.adamT);
        const bc2 = 1 - Math.pow(b2, this.adamT);
        for (let i = 0; i < p.length; i++) {
            const grad = g[i] * scale;
            a.m[i] = b1 * a.m[i] + (1 - b1) * grad;
            a.v[i] = b2 * a.v[i] + (1 - b2) * grad * grad;
            const mh = a.m[i] / bc1;
            const vh = a.v[i] / bc2;
            p[i] -= (lr * mh) / (Math.sqrt(vh) + eps);
        }
    }
    syncTarget() {
        this.tcw.set(this.cw);
        this.tcb.set(this.cb);
        this.tw1.set(this.w1);
        this.tb1.set(this.b1);
        this.tw2.set(this.w2);
        this.tb2.set(this.b2);
    }
    // ── persistence ──
    serialize() {
        const w = [];
        const push = (arr) => {
            for (let i = 0; i < arr.length; i++)
                w.push(arr[i]);
        };
        push(this.cw);
        push(this.cb);
        push(this.w1);
        push(this.b1);
        push(this.w2);
        push(this.b2);
        return { w, envSteps: this.envSteps, trainSteps: this.trainSteps, epsilon: this.epsilon };
    }
    load(data) {
        const expected = this.cw.length + this.cb.length + this.w1.length + this.b1.length + this.w2.length + this.b2.length;
        if (!data || !Array.isArray(data.w) || data.w.length !== expected || !data.w.every(Number.isFinite))
            return false;
        let o = 0;
        const pull = (arr) => {
            for (let i = 0; i < arr.length; i++)
                arr[i] = data.w[o++];
        };
        pull(this.cw);
        pull(this.cb);
        pull(this.w1);
        pull(this.b1);
        pull(this.w2);
        pull(this.b2);
        this.syncTarget();
        this.envSteps = data.envSteps ?? 0;
        this.trainSteps = data.trainSteps ?? 0;
        this.epsilon = data.epsilon ?? this.cfg.epsEnd;
        return true;
    }
}
