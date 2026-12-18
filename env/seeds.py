"""Game seeds. Training and evaluation never share a seed.

Training draws seeds from [0, 2**31). Evaluation uses a fixed list from the upper half,
so a training episode can never land on an evaluation world.
"""
TRAIN_SEED_LIMIT = 2**31
EVAL_SEEDS = tuple(range(2**31, 2**31 + 100))


def is_eval_seed(seed: int) -> bool:
    return seed >= TRAIN_SEED_LIMIT
