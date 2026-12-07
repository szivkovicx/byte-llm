"""Genetic multi-objective hyperparameter search (NSGA-II style).

Objectives, all minimized:
  1. train_loss - mean of the last three logged training losses of a short run
  2. val_loss   - best validation loss reached during that run
  3. params     - number of model parameters (size of the architecture)
  4. val_trend  - least-squares slope of validation loss over the run's evaluations (per
                  evaluation). Negative means still improving; positive means the loss rose,
                  i.e. overfitting. Minimizing it favors curves that keep falling.

Each candidate is a genome of architecture and optimizer settings (see SPACE). It is
trained for `eval_steps` steps. Parameter count needs no training and is computed from the
model config. Selection follows NSGA-II: non-dominated sorting ranks candidates, crowding
distance keeps the front spread out, parents are picked by binary tournament, children come
from uniform crossover and per-gene mutation, and the next generation is the best
(rank, crowding) survivors of parents + children.

The output is the Pareto front: configurations where improving one objective costs another.
Pick one and train it fully with the normal trainer.

    python -m byte_llm.train --data corpus.txt --ga --ga-population 12 --ga-generations 5
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .model import ByteMultiTokenLM, ModelConfig
from .train import TrainConfig, train

# Search space. Genes that a body type does not use are masked out in `key()`,
# so equivalent configurations are not evaluated twice.
SPACE: dict[str, list] = {
    "d_model": [64, 128, 192, 256],
    "body": ["mlp", "lstm", "gru", "rnn", "transformer"],
    "mlp_depth": [1, 2, 3, 4, 6],
    "mlp_mult": [2, 4],
    "lstm_layers": [1, 2, 3],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "block_size": [128, 256, 512],
    "lr": [1e-4, 3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 0.01, 0.1],
}
# Objective value used for failed or non-finite runs. Finite so sorting stays well defined.
PENALTY = 1e9
OBJECTIVES = ("train_loss", "val_loss", "params", "val_trend")


@dataclass
class GAConfig:
    population: int = 12
    generations: int = 5
    eval_steps: int = 200
    mutation_rate: float = 0.2
    seed: int = 0


# ----------------------------------------------------------------------------- genome


def _masked(g: dict) -> dict:
    """Set genes that the chosen body does not use to None (for dedup keys only)."""
    m = dict(g)
    if g["body"] in ("lstm", "gru", "rnn"):  # recurrent bodies use lstm_layers only
        m["mlp_depth"] = None
        m["mlp_mult"] = None
    else:  # mlp and transformer use mlp_depth / mlp_mult, not lstm_layers
        m["lstm_layers"] = None
    return m


def genome_key(g: dict) -> tuple:
    return tuple(sorted(_masked(g).items(), key=lambda kv: kv[0]))


def random_genome(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in SPACE.items()}


def crossover(a: dict, b: dict, rng: random.Random) -> dict:
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in SPACE}


def mutate(g: dict, rate: float, rng: random.Random) -> dict:
    out = dict(g)
    for k, choices in SPACE.items():
        if rng.random() < rate:
            out[k] = rng.choice(choices)
    return out


def to_model_cfg(base: ModelConfig, g: dict) -> ModelConfig:
    return replace(
        base,
        d_model=g["d_model"],
        body=g["body"],
        mlp_depth=g["mlp_depth"],
        mlp_mult=g["mlp_mult"],
        lstm_layers=g["lstm_layers"],
        dropout=g["dropout"],
        block_size=g["block_size"],
    )


def to_train_cfg(base: TrainConfig, g: dict, ga: GAConfig, idx: int) -> TrainConfig:
    steps = ga.eval_steps
    return replace(
        base,
        max_steps=steps,
        warmup_steps=max(1, steps // 10),
        eval_interval=max(1, steps // 4),
        eval_iters=min(base.eval_iters, 20),
        log_interval=max(1, steps // 8),
        lr=g["lr"],
        weight_decay=g["weight_decay"],
        resume=None,
        seed=base.seed + idx,
    )


def count_params(model_cfg: ModelConfig) -> int:
    """Parameter count of the architecture. Builds the model on CPU, but does not train it."""
    model = ByteMultiTokenLM(model_cfg)
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- NSGA-II


def dominates(a: tuple, b: tuple) -> bool:
    """a dominates b if it is no worse in every objective and strictly better in one."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_sort(objs: list[tuple]) -> list[list[int]]:
    n = len(objs)
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                dominated_by[p].append(q)
            elif dominates(objs[q], objs[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs: list[tuple], front: list[int]) -> dict[int, float]:
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: math.inf for i in front}
    for m in range(len(objs[front[0]])):
        order = sorted(front, key=lambda i: objs[i][m])
        dist[order[0]] = dist[order[-1]] = math.inf
        span = objs[order[-1]][m] - objs[order[0]][m]
        if span <= 0:
            continue
        for j in range(1, len(order) - 1):
            dist[order[j]] += (objs[order[j + 1]][m] - objs[order[j - 1]][m]) / span
    return dist


def _sanitize(x: float) -> float:
    return x if math.isfinite(x) else PENALTY


def val_trend(history: list[float]) -> float:
    """Least-squares slope of the validation history against evaluation index.

    Fewer than two points gives 0.0 (no trend to measure).
    """
    n = len(history)
    if n < 2:
        return 0.0
    xs = range(n)
    mx = (n - 1) / 2
    my = sum(history) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, history))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den


# ----------------------------------------------------------------------------- search


def run_genetic_search(
    data_path: str,
    base_model: ModelConfig,
    base_train: TrainConfig,
    ga: GAConfig,
) -> list[dict]:
    """Runs NSGA-II over (train_loss, val_loss, params) and returns the final Pareto front."""
    import os

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("--ga runs on a single process; do not launch it with torchrun")

    out = Path(base_train.out_dir) / "ga"
    out.mkdir(parents=True, exist_ok=True)
    history_path = out / "history.jsonl"
    history_path.write_text("")  # fresh log for this search

    rng = random.Random(ga.seed)
    cache: dict[tuple, tuple[float, ...]] = {}
    counter = {"evals": 0}

    def evaluate(g: dict, gen: int) -> tuple[float, ...]:
        k = genome_key(g)
        if k in cache:
            return cache[k]
        counter["evals"] += 1
        idx = counter["evals"]
        t0 = time.perf_counter()
        model_cfg = to_model_cfg(base_model, g)
        error = None
        params = PENALTY
        trend = PENALTY
        try:
            params = float(count_params(model_cfg))
            res = train(
                data_path,
                model_cfg,
                to_train_cfg(base_train, g, ga, idx),
                verbose=False,
                save=False,
            )
            tl, vl = res["train_loss"], res["best_val"]
            trend = val_trend(res["val_history"])
        except Exception as e:  # e.g. out of memory or an unsupported combination
            tl, vl, error = math.inf, math.inf, repr(e)
        objs = (_sanitize(tl), _sanitize(vl), params, _sanitize(trend))
        cache[k] = objs
        record = {
            "eval": idx, "generation": gen, "genome": _masked(g),
            "train_loss": objs[0], "val_loss": objs[1], "params": int(params),
            "val_trend": objs[3],
            "seconds": round(time.perf_counter() - t0, 1), "error": error,
        }
        with open(history_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[gen {gen:2d}] eval {idx:3d} | train {objs[0]:.4f} | val {objs[1]:.4f} "
            f"| {int(params):>9,} params | trend {objs[3]:+.4f} | {record['seconds']:.1f}s | {_describe(g)}"
            + (f" | ERROR {error}" if error else ""),
            flush=True,
        )
        return objs

    P = ga.population
    pop = [random_genome(rng) for _ in range(P)]
    objs = [evaluate(g, 0) for g in pop]

    for gen in range(1, ga.generations + 1):
        fronts = non_dominated_sort(objs)
        rank = {i: r for r, f in enumerate(fronts) for i in f}
        crowd: dict[int, float] = {}
        for f in fronts:
            crowd.update(crowding_distance(objs, f))

        def tournament() -> int:
            a, b = rng.randrange(len(pop)), rng.randrange(len(pop))
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            return a if crowd[a] >= crowd[b] else b

        children = []
        for _ in range(P):
            pa, pb = pop[tournament()], pop[tournament()]
            children.append(mutate(crossover(pa, pb, rng), ga.mutation_rate, rng))
        child_objs = [evaluate(c, gen) for c in children]

        # environmental selection: fill by front, break the last front by crowding
        all_pop = pop + children
        all_objs = objs + child_objs
        next_idx: list[int] = []
        for f in non_dominated_sort(all_objs):
            if len(next_idx) + len(f) <= P:
                next_idx.extend(f)
            else:
                cd = crowding_distance(all_objs, f)
                f_sorted = sorted(f, key=lambda i: cd[i], reverse=True)
                next_idx.extend(f_sorted[: P - len(next_idx)])
                break
        pop = [all_pop[i] for i in next_idx]
        objs = [all_objs[i] for i in next_idx]
        front_size = len(non_dominated_sort(objs)[0])
        print(f"== generation {gen} done: {counter['evals']} evaluations, "
              f"front size {front_size}", flush=True)

    # Pareto front of the final population, deduplicated
    front_idx = non_dominated_sort(objs)[0]
    seen: set[tuple] = set()
    pareto = []
    for i in front_idx:
        k = genome_key(pop[i])
        if k in seen:
            continue
        seen.add(k)
        pareto.append({
            "genome": _masked(pop[i]),
            "train_loss": objs[i][0],
            "val_loss": objs[i][1],
            "params": int(objs[i][2]),
            "val_trend": objs[i][3],
        })
    pareto.sort(key=lambda p: (p["train_loss"], p["val_loss"], p["params"], p["val_trend"]))

    (out / "pareto.json").write_text(json.dumps(pareto, indent=2))
    _print_front(pareto, data_path)
    return pareto


def _describe(g: dict) -> str:
    m = _masked(g)
    parts = [f"{k}={v}" for k, v in m.items() if v is not None]
    return " ".join(parts)


def _print_front(pareto: list[dict], data_path: str) -> None:
    print("\nPareto front (lower is better for all four):")
    print(f"{'train_loss':>10}  {'val_loss':>8}  {'params':>10}  {'trend':>8}  config")
    for p in pareto:
        print(f"{p['train_loss']:10.4f}  {p['val_loss']:8.4f}  {p['params']:>10,}  "
              f"{p['val_trend']:+8.4f}  "
              f"{_describe(p['genome'])}")
    print("\nTo train one of these fully, for example the first:")
    g = pareto[0]["genome"]
    flags = [
        f"--d-model {g['d_model']}", f"--body {g['body']}",
        *([f"--lstm-layers {g['lstm_layers']}"] if g["body"] in ("lstm", "gru", "rnn")
          else [f"--mlp-depth {g['mlp_depth']}", f"--mlp-mult {g['mlp_mult']}"]),
        f"--dropout {g['dropout']}", f"--block-size {g['block_size']}",
        f"--lr {g['lr']}", f"--weight-decay {g['weight_decay']}",
    ]
    print("  python -m byte_llm.train --data " + data_path + " " + " ".join(flags)
          + " --max-steps 3000")
