# crossy-road-rl

A reinforcement learning agent that learns to play **Lane Hopper**, a Crossy Road-style browser game I built
in JavaScript. The game runs in headless Chromium behind a Gymnasium environment, and PPO agents learn from
a grid view of the world.

The best agent averages 2.22 times my own score over the same 100 games.

## Results

Scores are the furthest row reached, over 100 games on fixed evaluation seeds that are never used for
training or for choosing a model. My own games were played on the same seeds.

| Player | Training steps | Mean ± std | Median | Max | Run |
|---|---|---|---|---|---|
| Random | – | 2.19 ± 2.01 | 2 | 9 | `baselines-20261217-195709-868793d` |
| Always forward | – | 8.55 ± 4.39 | 7 | 24 | `baselines-20261217-195709-868793d` |
| PPO, MLP | 3M | 14.57 ± 8.55 | 12.5 | 61 | `ppo-grid-mlp-20261217-200946-7795310` |
| PPO, CNN | 3M | 30.16 ± 20.01 | 25 | 93 | `ppo-grid-cnn-20261217-202442-7795310` |
| PPO, CNN in float16 | 3M | 33.59 ± 22.24 | 30 | 125 | `ppo-grid-cnn-half-20261219-133736-fa4af98` |
| PPO, CNN, longer run | 10M | 61.92 ± 40.72 | 53 | 190 | `ppo-grid-cnn-long-20261217-211127-d35ae68` |
| **PPO, CNN in float16, longest run** | 30M | **132.21 ± 58.40** | 143 | 278 | `ppo-grid-cnn-30m-20261221-134920-2478545` |
| Me | – | 59.53 ± 53.12 | 41.5 | 215 | `baselines-20261217-195709-868793d` |

- **The 30M-step agent beats me.** Compared seed by seed it scores 72.7 rows more (95% bootstrap interval
  +57.7 to +87.1) and wins on 83 of the 100 seeds (`compare-20261221-150513-2478545`). Its mean is 2.22 times
  mine, but the interval's low end is just short of the +59.5 rows that doubling my score needs, so "at least
  twice my average" isn't established at 95% confidence.
- **It also beats the 10M-step agent**, by 70.3 rows (+56.1 to +84.3; `compare-20261221-150525-2478545`).
- **The 10M-step agent and I are tied.** The interval of the difference is −11.8 to +16.3 rows, which includes
  zero (`compare-20261219-150220-22dbbba`).
- **Float16 showed no sign of costing score** against float32 (interval −1.6 to +8.4), and isn't evidence of a gain
  (`compare-20261219-150222-22dbbba`).
- Each PPO row above is a single training run, so luck in training isn't measured there.
- No game reached the 2,000-step limit.

Every number comes from `results/<run>/summary.json`, which records the config, git commit and every game's
score. The intervals are computed from those per-game scores by
`eval/compare.py`.

### Reward ablation

The float16 CNN trained for 3M steps with one reward term switched off, three training seeds each
(`ablation-reward-20261225-145302-566713f`). Scores are the mean ± std of the three runs' evaluation means.

| Reward | Score | Difference from full (95% interval) | Mean steps to validate at 15 | At 25 |
|---|---|---|---|---|
| Full | 30.11 ± 3.36 | – | 0.75M | 2.17M |
| No idle penalty | 35.74 ± 3.27 | +5.6 (−1.9 to +13.2) | 0.83M | 2.33M |
| No death penalty | 35.59 ± 2.17 | +5.5 (−1.4 to +12.3) | 0.75M | 1.58M |
| No progress reward | 37.85 ± 5.77 | +7.7 (−4.1 to +19.6) | 2.00M | 2.33M |

- **No term is shown to matter for the final score.** Every interval includes zero, and all three ablated rewards
  averaged higher than the full one. With three runs each, the intervals are wide.
- **Without the progress reward, learning starts more slowly:** those runs took 1.5M to 2.25M steps to validate at 15,
  against 0.75M for every full-reward run. The idle penalty still favors new rows, because reaching one
  resets it, which is probably how these runs learn at all.
- **Early on, some no-progress agents just stood still.** The camera only starts moving after the first hop, so an agent that
  never hops is safe. With seed 2, 94% of validation games hit the step limit at 250k steps; by 3M none did.

### Speed

Env steps per second with a random policy, on an Apple M5 laptop running on battery
(`benchmark-20261219-132354-6d753a4`). One step is 0.2 s of play.

| Parallel games | Worker processes | Steps/s | × real time |
|---|---|---|---|
| 1 | none | 3,574 | 715 |
| 16 | 4 | 21,137 | 4,227 |
| 64 | 4 | 41,264 | 8,253 |

Training is slower than this because it also runs and updates the network. The float16 CNN trained 3M steps
in 586 s, validation games included, and the 30M-step run took 75.5 minutes (6,621 steps/s, plugged in).

## How it works

- **The game is deterministic.** The rules live in one file with no graphics, clock or unseeded randomness. The
  same seed and actions always replay the same game, and tests check this.
- **Observation:** a 13-channel grid, 15 rows by 21 columns, around the player. Channels include terrain, cars
  and trains, logs and lily pads, traffic direction and speed, and how close the eagle is.
- **Actions:** stay, forward, back, left, right, at 5 decisions a second, about a human pace.
- **Reward:** +1 for each new furthest row, −1 for dying, and −0.02 per step after 10 steps without progress. Only
  *new* rows count, so hopping back and forth earns nothing.
- **Training:** PPO from Stable-Baselines3. Checkpoints are chosen on separate validation seeds, and the chosen one
  plays the evaluation seeds once.
- **Parallel games:** games are split over worker processes, each with its own Chromium. The number of workers
  changes the speed but never the results, which is also tested.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Node 18 or later.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
playwright install chromium
pytest
```

Play the game yourself by opening `lane-hopper/index.html` in a browser. Move with the arrow keys or WASD.

Train an agent. The CNN configs use Apple's GPU (`device: mps`), so change `device` on other machines.

```bash
python train/ppo.py --config train/configs/grid_cnn_half.yaml --smoke   # 50k steps, to check the setup
python train/ppo.py --config train/configs/grid_cnn_half.yaml           # 3M steps
python train/ppo.py --config train/configs/grid_cnn_30m.yaml            # 30M steps, the best agent (about 76 min on an M5)
tensorboard --logdir results
```

Train with each reward term switched off in turn, over three training seeds, and write the comparison:

```bash
python train/ablate.py --smoke    # 50k steps per variant, to check the setup
python train/ablate.py            # 12 runs of 3M steps; run it again to resume if stopped
```

Measure the baselines and the speed:

```bash
python eval/baselines.py --episodes 100
python eval/benchmark.py --envs 1 16 64
```

Compare two logged players seed by seed, with a 95% interval:

```bash
python eval/compare.py --a ppo-grid-cnn-long-20261217-211127-d35ae68 --b baselines-20261217-195709-868793d:human
```

Watch an agent play, or save its games as videos. The model plays validation seeds, and each game must
replay exactly, both on the bare rules and in the 3D page, before it is shown:

```bash
python eval/replay.py --run <run> --death drown --count 10 --watch --last 5   # skip to each game's last 5 s
python eval/replay.py --run <run> --seed 1073741825 --video      # results/replays/<run>/seed-1073741825.webm
```

Or use the environment directly:

```python
import gymnasium as gym
import env  # registers LaneHopper-v0

e = gym.make("LaneHopper-v0")
obs, info = e.reset(seed=123)
obs, reward, terminated, truncated, info = e.step(1)  # 1 = forward
```

## Layout

| Folder | Contents |
|---|---|
| `lane-hopper/` | The game: rules (`game.js`), 3D version for people (`index.html`), RL interface (`rl_api.js`) |
| `env/` | Gymnasium environment, parallel games, seed sets |
| `train/` | PPO training, networks, configs |
| `eval/` | Evaluation, baselines, comparisons, recording human games, replays and videos, benchmarks |
| `results/` | One summary per logged run, plus my recorded games |
| `tests/` | Determinism, environment, workers, configs, replays |

Run names end in the git commit they ran from. The history has since been rewritten, so
[COMMIT_MAP.md](COMMIT_MAP.md) matches those hashes to the current ones.

## Next

- Watch how the best agent still dies (mostly cars, then water) with the replay tool
- Follow up the reward ablation: remove progress and idle together, and add training seeds
- Learning from pixels instead of the grid
- A demo video

## License

[MIT](LICENSE). The 3D version of the game includes [three.js](https://threejs.org), also under the MIT license.
