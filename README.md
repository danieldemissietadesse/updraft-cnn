# Updraft · Race a neural network

[Fly the alpine circuit](https://danieldemissie.com/showcase/updraft-cnn/) · [Read the TypeScript CNN](src/dqn.ts) · [Inspect every held-out flight](web/report.json)

Fly an orange glider through 12 luminous rings while a convolutional neural network pilots the cyan glider on the same course. A pass earns 50–100 points, with the best score at the center. Missing a ring costs its points and the flight continues.

![Two gliders in Updraft over a sunset lake and alpine peaks](docs/preview.png)

## Fly or train

- **Tap the sky or press Space** to lift. Each press gives one impulse. Coast between presses. Use **Pause** or Escape to stop the clock.
- **Watch CNN** runs the pilot by itself. The pilot lab shows its input, six convolutional activation maps and both action values. Each decision selects the action with higher predicted discounted reward.
- **New course** cycles through 100 generated routes. A flight lasts 192 simulation steps, or 19.2 seconds at normal speed.
- **Train your own** starts with random weights in a local Web Worker. The worker reports training loss, progress and the previous training flight. Select **Fly local pilot** after the first update to copy the latest weights into a new flight. The active pilot stays fixed during a race. Use **Restore benchmark** to switch back. Local training state lives in the current tab.

## What changed with training?

| Pilot | Mean rings out of 12 | Mean score out of 1,200 |
| --- | ---: | ---: |
| Initial weights | 1.59 | 124.77 |
| Selected checkpoint | 11.97 | 1,050.38 |

These are paired runs on the same 64 previously unseen simulator courses. One training seed and one course generator limit the conclusion. The benchmark measures the complete network including its four scalar inputs. A separate ablation would be needed to isolate how much the convolutional features contribute.

### Provenance

Daniel Demissie's July 2026 Flappy Bird CNN experiment included a from-scratch TypeScript convolutional Double DQN. This project adapts his network implementation, including the forward pass, backpropagation, replay buffer, target synchronization, Huber loss and Adam updates. It adds a seedable random stream and validation when loading weights.

Updraft is a new game with its own gliders, alpine landscape, flight physics, ring courses, scoring, training environment and benchmark. The browser draws the scenery and aircraft procedurally in [Canvas](web/landscape.mjs). No assets or gameplay code from the earlier game are distributed. All published scores come from Updraft. The new work was developed with AI coding assistance.

## How the pilot learns

[The simulator](web/flight.mjs) advances both gliders every 100 ms. A 10 × 6 occupancy grid marks upcoming ring openings across 24 ticks. Six 3 × 3 filters produce 192 rectified activations. The model concatenates altitude, vertical speed, time to the next ring and signed vertical offset, then applies a 32-unit ReLU layer and two linear action outputs. That gives **6,430 learned parameters**. The network receives no rendered scenery.

Training rewards progress near the next opening and adds the score divided by 100 on a successful pass. A missed ring subtracts 0.7 and touching a boundary subtracts 0.8. The exact reward per step is 0.04 minus 0.65 times normalized vertical error plus those crossing and boundary terms. Replay holds 6,000 transitions and draws batches of 16 after 320 observations. The online network chooses the next action, the target network values it, and targets synchronize every 200 updates. Adam uses a learning rate of 0.001, the discount is 0.95 and exploration falls from 0.85 to 0.025 over 16,000 steps.

[The training script](train.mjs) runs 36,000 steps with model seed 41 and sequential course seeds starting at zero. Every 3,000 steps it evaluates average points on validation seeds 10000–10019. The highest validation score selected the 24,000-step checkpoint. Frozen greedy policies use test seeds 20000–20063 exactly once per evaluation. The browser's playable courses start at seed 31002. Exploratory training flights and greedy benchmark flights have different policies.

## Reproduce

The static game has no runtime package dependencies. Serve it over HTTP to load the worker and checkpoint.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open [localhost](http://127.0.0.1:8000/). To rebuild and verify with Node 22 and TypeScript 5.9.2, run the following from the repository root.

```sh
npm ci
npm run build
npm test
node train.mjs output/replay
diff web/report.json output/replay/report.json
diff web/pilot.json output/replay/pilot.json
```

Two training runs on the same machine produced byte-identical reports and weights. Other runtimes can differ in floating-point behavior. The [Node tests](tests/pilot.test.mjs) check course generation, score boundaries, feature visibility, real weight updates, target synchronization, checkpoint loading and replay of both policies on all held-out courses.

The optional [browser smoke test](tests/smoke.js) uses Chrome and Playwright CLI with the server running.

```sh
npx --yes @playwright/cli -s=updraft open http://127.0.0.1:8000/ --browser=chrome
npx --yes @playwright/cli -s=updraft run-code --filename=tests/smoke.js
npx --yes @playwright/cli -s=updraft close
```
