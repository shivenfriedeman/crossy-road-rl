"""Game seeds. Training, validation and evaluation never share a seed.

    [0, 2**30)              training: every training episode draws its seed from here
    2**30 ... 2**30 + 99    validation: picking checkpoints during training
    2**31 ... 2**31 + 99    evaluation: the reported scores and the human baseline; never used to choose anything
"""
TRAIN_SEED_LIMIT = 2**30
VALIDATION_SEEDS = tuple(range(2**30, 2**30 + 100))
EVAL_SEEDS = tuple(range(2**31, 2**31 + 100))


def is_eval_seed(seed: int) -> bool:
    return seed >= 2**31
