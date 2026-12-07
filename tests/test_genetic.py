import math
import random

from byte_llm.genetic import (
    SPACE,
    crowding_distance,
    dominates,
    genome_key,
    mutate,
    non_dominated_sort,
    random_genome,
)


def test_dominates():
    assert dominates((1, 1), (2, 2))
    assert dominates((1, 2), (1, 3))
    assert not dominates((1, 2), (1, 2))  # equal is not domination
    assert not dominates((1, 3), (2, 2))  # trade-off: neither dominates


def test_three_objectives_dominance():
    # same losses, smaller model wins; a smaller model with worse loss is a trade-off
    assert dominates((1.0, 1.0, 3.0), (1.0, 1.0, 5.0))
    assert not dominates((0.9, 1.0, 9.0), (1.0, 1.0, 3.0))
    fronts = non_dominated_sort([(1.0, 1.0, 5.0), (1.0, 1.0, 3.0), (0.9, 1.2, 9.0)])
    assert sorted(fronts[0]) == [1, 2]


def test_val_trend_slope():
    from byte_llm.genetic import val_trend

    assert val_trend([3.0, 2.0, 1.0]) == -1.0   # still falling
    assert val_trend([1.0, 2.0, 3.0]) == 1.0    # rising (overfitting)
    assert val_trend([2.0, 2.0, 2.0]) == 0.0
    assert val_trend([5.0]) == 0.0              # not enough points


def test_count_params_grows_with_width():
    from byte_llm.genetic import count_params
    from byte_llm.model import ModelConfig

    small = count_params(ModelConfig(d_model=64, mlp_depth=1, block_size=32, conv_dilations=(1,)))
    large = count_params(ModelConfig(d_model=128, mlp_depth=1, block_size=32, conv_dilations=(1,)))
    assert 0 < small < large


def test_non_dominated_sort_fronts():
    objs = [(1, 5), (2, 4), (3, 3), (2, 6), (4, 4), (5, 5)]
    fronts = non_dominated_sort(objs)
    assert sorted(fronts[0]) == [0, 1, 2]  # the trade-off curve
    assert 3 in fronts[1] or 4 in fronts[1]
    assert sorted(sum(fronts, [])) == list(range(len(objs)))


def test_crowding_rewards_boundaries():
    objs = [(1, 3), (2, 2), (3, 1)]
    d = crowding_distance(objs, [0, 1, 2])
    assert d[0] == math.inf and d[2] == math.inf
    assert 0 < d[1] < math.inf


def test_genome_key_ignores_unused_genes():
    rng = random.Random(0)
    g = random_genome(rng)
    g_mlp = {**g, "body": "mlp", "lstm_layers": 1}
    g_mlp2 = {**g_mlp, "lstm_layers": 3}
    assert genome_key(g_mlp) == genome_key(g_mlp2)
    g_lstm = {**g, "body": "lstm", "mlp_depth": 1}
    g_lstm2 = {**g_lstm, "mlp_depth": 6}
    assert genome_key(g_lstm) == genome_key(g_lstm2)


def test_mutate_stays_in_space():
    rng = random.Random(1)
    g = random_genome(rng)
    for _ in range(50):
        g = mutate(g, 0.5, rng)
        for k, choices in SPACE.items():
            assert g[k] in choices
