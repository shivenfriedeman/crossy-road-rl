# Commit map

The history was rewritten on 2026-12-19 to change commit messages and the author's email, and to drop
personal notes. No code, configs or results changed. Run IDs and `git_commit` values in `results/`
logged before then use the old hashes.

| Old | New | Commit |
|---|---|---|
| `410dc73` | `985e50d` | Initial commit: README and .gitignore |
| `667acde` | `4eb8f2c` | Add Lane Hopper, the browser game to train on |
| `3e71c26` | `a6eb8cd` | Separate the game rules from the graphics |
| `294fca2` | `9f0a460` | Add determinism tests and fixed-tick human play |
| `a6a6750` | `963277b` | Add the RL interface and the Gymnasium env |
| `516b371` | `10a6118` | Add baselines and a recording mode for human games |
| `a0a7e32` | `d79c870` | Log the random and always-forward baselines |
| `a1f1777` | `eed3990` | Add my first 40 recorded games and the updated baselines |
| `868793d` | `5ec9ff8` | Add my remaining 60 recorded games |
| `832e202` | `ef6328f` | Log the full human baseline on all 100 eval seeds |
| `7795310` | `1f0ac35` | Add PPO training on the grid with CNN and MLP policies |
| `2a9cf94` | `c78b951` | Log the first PPO runs |
| `d35ae68` | `413fcff` | Add a longer, steadier CNN config |
| `8b4286f` | `b5fd5dc` | Log the 10M-step CNN run: it ties the human average |
| `d47828b` | `b5fd5dc` | Log the 10M-step CNN run: it ties the human average (dropped commit; this is the one before it, same code) |
| `10403fc` | `c3b1c40` | Split games over worker processes and add a throughput benchmark |
| `eeeae11` | `9eaf0b6` | Log a trial benchmark run (on battery, uncommitted code) |
| `6d753a4` | `fc096bf` | Benchmark: record battery power separately from throttling |
| `62ca041` | `a5b71fb` | Log the throughput benchmark and mark step 5 done |
| `fa4af98` | `9e30c24` | Add an optional half-precision CNN and a config to test it |
| `c60701f` | `ed99b4f` | Log the half-precision run and update the docs |
