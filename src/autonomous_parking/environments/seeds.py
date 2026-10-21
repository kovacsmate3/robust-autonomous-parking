"""Disjoint reset seeds for training and testing, so evaluation uses unseen scenarios."""

TRAIN_SEEDS = range(0, 1_000_000)
TEST_SEEDS = range(1_000_000, 1_010_000)
