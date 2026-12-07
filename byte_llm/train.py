"""Training for ByteMultiTokenLM.

Features: AdamW (fused on CUDA), bf16 autocast on CUDA, TF32 matmuls, cuDNN autotuning,
gradient accumulation, DDP (launch with torchrun), optional torch.compile,
pinned memory + persistent multi-process data loading with prefetch, cosine LR with
warmup, grad clipping, best/last checkpoints and resume.

Single device:   python -m byte_llm.train --data corpus.txt
Multi-GPU DDP:   torchrun --standalone --nproc_per_node=8 -m byte_llm.train --data corpus.txt
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .data import build_datasets
from .model import ByteMultiTokenLM, ModelConfig


@dataclass
class TrainConfig:
    out_dir: str = "checkpoints"
    batch_size: int = 64  # per device
    grad_accum: int = 1  # micro-batches per optimizer step
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 200
    max_steps: int = 5000
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 25
    val_fraction: float = 0.01
    num_workers: int = 4
    prefetch_factor: int = 4
    amp: bool = True  # bf16 autocast on CUDA only
    compile: bool = False
    seed: int = 1337
    resume: str | None = None


# ----------------------------------------------------------------------------- setup


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_runtime() -> tuple[int, int, torch.device]:
    """Returns (rank, world_size, device). Initializes the process group under torchrun."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl")
        else:
            device = torch.device("cpu")
            dist.init_process_group("gloo")
    else:
        device = pick_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    return rank, world, device


def get_lr(step: int, cfg: TrainConfig) -> float:
    min_lr = cfg.lr * cfg.min_lr_ratio
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (cfg.lr - min_lr)


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig, device: torch.device):
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)  # no decay on biases / norms
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    # fused=True runs one CUDA kernel for the whole parameter set instead of one per tensor.
    return torch.optim.AdamW(
        groups, lr=cfg.lr, betas=cfg.betas, fused=(device.type == "cuda")
    )


def autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ----------------------------------------------------------------------------- loss / eval


def lm_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None):
    """logits: (B, T, N, 256), targets: (B, T, N), mask: (B, T, N) of 0/1 (None = all ones).

    Returns (masked mean loss over all heads/positions, per-head masked mean loss (N,)).
    """
    per_tok = F.cross_entropy(
        logits.float().permute(0, 3, 1, 2),  # (B, 256, T, N) -> classes in dim 1
        targets,
        reduction="none",
    )  # (B, T, N)
    if mask is None:
        mask = torch.ones_like(per_tok)
    w = mask.to(per_tok.dtype)
    weighted = per_tok * w
    loss = weighted.sum() / w.sum().clamp_min(1.0)
    per_head = weighted.detach().sum(dim=(0, 1)) / w.sum(dim=(0, 1)).clamp_min(1.0)
    return loss, per_head


def make_targets(batch: torch.Tensor, block_size: int, n_predict: int):
    """batch: (B, T+N) uint8 -> inputs (B, T) int64, targets (B, T, N) int64.

    targets[..., k] is the byte at offset k+1 after each input position (head k's label).
    """
    x = batch.long()
    inputs = x[:, :block_size]
    targets = torch.stack(
        [x[:, k + 1 : k + 1 + block_size] for k in range(n_predict)], dim=-1
    )
    return inputs, targets


def make_targets_masked(tokens: torch.Tensor, mask: torch.Tensor, block_size: int, n_predict: int):
    """tokens, mask: (B, T+N) -> inputs (B, T), targets (B, T, N), target mask (B, T, N).

    A target is trained only if its byte is marked as output (mask == 1).
    """
    inputs, targets = make_targets(tokens, block_size, n_predict)
    m = mask.long()
    tmask = torch.stack(
        [m[:, k + 1 : k + 1 + block_size] for k in range(n_predict)], dim=-1
    )
    return inputs, targets, tmask


@torch.no_grad()
def evaluate(model, loader, device, cfg_model: ModelConfig, amp: bool, iters: int):
    was_training = model.training
    model.eval()
    total = torch.zeros((), device=device)
    per_head = torch.zeros(cfg_model.n_predict, device=device)
    n = 0
    for tokens, mask in loader:
        inputs, targets, tmask = make_targets_masked(
            tokens.to(device, non_blocking=True), mask.to(device, non_blocking=True),
            cfg_model.block_size, cfg_model.n_predict,
        )
        with autocast_ctx(device, amp):
            logits = model(inputs)
        loss, ph = lm_loss(logits, targets, tmask)
        total += loss
        per_head += ph
        n += 1
        if n >= iters:
            break
    if was_training:
        model.train()
    n = max(n, 1)
    return (total / n).item(), (per_head / n).tolist()


# ----------------------------------------------------------------------------- checkpoint


def save_checkpoint(path: Path, model, optimizer, model_cfg, step, val_loss, train_cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_cfg": model_cfg.to_dict(),
            "train_cfg": asdict(train_cfg),
            "step": step,
            "val_loss": val_loss,
        },
        tmp,
    )
    os.replace(tmp, path)  # atomic


# ----------------------------------------------------------------------------- main


def train(
    data_path: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    verbose: bool = True,
    save: bool = True,
) -> dict:
    """Trains and returns {'train_loss', 'best_val', 'val_history', 'best_path'}.

    train_loss is the mean of the last three logged training losses.
    verbose=False silences output; save=False skips writing checkpoints.
    """
    rank, world, device = setup_runtime()
    is_main = rank == 0
    torch.manual_seed(train_cfg.seed + rank)  # distinct sampling per DDP rank
    amp = train_cfg.amp and device.type == "cuda"

    # ---- data: plain corpus -> random windows; supervised corpus -> masked example rows
    span = model_cfg.block_size + model_cfg.n_predict
    train_ds, val_ds, data_desc = build_datasets(
        data_path, span, train_cfg.val_fraction, train_cfg.batch_size, Path(train_cfg.out_dir)
    )
    if is_main and verbose:
        print(data_desc)

    loader_kwargs = dict(
        pin_memory=device.type == "cuda",
        num_workers=train_cfg.num_workers,
        persistent_workers=train_cfg.num_workers > 0,
        prefetch_factor=train_cfg.prefetch_factor if train_cfg.num_workers > 0 else None,
    )
    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size,
        drop_last=train_cfg.batch_size <= len(train_ds), shuffle=True, **loader_kwargs
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg.batch_size, drop_last=False, shuffle=False,
        pin_memory=loader_kwargs["pin_memory"], num_workers=0,
    )

    def infinite_batches():
        while True:
            yield from train_loader

    batches = infinite_batches()

    # ---- model / optimizer
    model = ByteMultiTokenLM(model_cfg).to(device)
    optimizer = build_optimizer(model, train_cfg, device)
    start_step = 0
    best_val = float("inf")
    val_history: list[float] = []  # validation loss at each evaluation, in order
    if train_cfg.resume:
        ckpt = torch.load(train_cfg.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("val_loss", best_val)
    raw_model = model
    if device.type == "cuda" and world > 1:
        model = DDP(model, device_ids=[device.index])
    elif world > 1:
        model = DDP(model)
    fwd = torch.compile(model) if train_cfg.compile else model

    n_params = sum(p.numel() for p in raw_model.parameters())
    if is_main and verbose:
        print(
            f"device={device} world={world} params={n_params/1e6:.2f}M "
            f"N={model_cfg.n_predict} block={model_cfg.block_size} "
            f"receptive_field={model_cfg.receptive_field} amp={amp} "
            f"eff_batch={train_cfg.batch_size * train_cfg.grad_accum * world}"
        )

    out_dir = Path(train_cfg.out_dir)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum * world * model_cfg.block_size
    recent_train: list[float] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(start_step, train_cfg.max_steps):
        lr = get_lr(step, train_cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_acc = torch.zeros((), device=device)
        for micro in range(train_cfg.grad_accum):
            tokens, mask = next(batches)
            inputs, targets, tmask = make_targets_masked(
                tokens.to(device, non_blocking=True), mask.to(device, non_blocking=True),
                model_cfg.block_size, model_cfg.n_predict,
            )
            # Skip the DDP all-reduce on all but the last micro-batch.
            sync_ctx = (
                model.no_sync()
                if isinstance(model, DDP) and micro < train_cfg.grad_accum - 1
                else contextlib.nullcontext()
            )
            with sync_ctx, autocast_ctx(device, amp):
                logits = fwd(inputs)
            loss, _ = lm_loss(logits, targets, tmask)
            (loss / train_cfg.grad_accum).backward()
            loss_acc += loss.detach()

        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        if done % train_cfg.log_interval == 0:
            # One sync per log interval only, to keep the GPU pipeline full.
            loss_val = (loss_acc / train_cfg.grad_accum).item()
            recent_train.append(loss_val)
            dt = time.perf_counter() - t0
            tps = tokens_per_step * train_cfg.log_interval / max(dt, 1e-9)
            if is_main and verbose:
                print(f"step {done:6d} | loss {loss_val:.4f} | lr {lr:.2e} | {tps:,.0f} bytes/s")
            t0 = time.perf_counter()

        if done % train_cfg.eval_interval == 0 or done == train_cfg.max_steps:
            if is_main:
                val_loss, per_head = evaluate(
                    raw_model, val_loader, device, model_cfg, amp, train_cfg.eval_iters
                )
                if verbose:
                    heads = " ".join(f"h{k}={v:.3f}" for k, v in enumerate(per_head))
                    print(f"  eval step {done}: val_loss {val_loss:.4f} ({heads})")
                if save:
                    save_checkpoint(last_path, raw_model, optimizer, model_cfg, done, val_loss, train_cfg)
                val_history.append(float(val_loss))
                if val_loss < best_val:
                    best_val = val_loss
                    if save:
                        save_checkpoint(best_path, raw_model, optimizer, model_cfg, done, val_loss, train_cfg)
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    recent = recent_train[-3:]
    result = {
        "train_loss": sum(recent) / len(recent) if recent else float("nan"),
        "best_val": best_val,
        "val_history": val_history,
        "best_path": str(best_path) if save else None,
    }
    if is_main and verbose:
        print(f"done. best val_loss={best_val:.4f} -> {best_path}")
    return result


# ----------------------------------------------------------------------------- CLI


def _parse_args():
    p = argparse.ArgumentParser(description="Train the byte-level multi-token LM")
    p.add_argument("--data", required=True, help="corpus file: plain text or supervised (### input / ### output)")
    p.add_argument("--out", default="checkpoints")
    # model
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--body", choices=["mlp", "lstm", "gru", "rnn", "transformer"], default="mlp",
                   help="sequence body after the conv: mlp, lstm, gru, rnn, or transformer")
    p.add_argument("--mlp-depth", type=int, default=4)
    p.add_argument("--mlp-mult", type=int, default=4)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4, help="attention heads (body transformer)")
    p.add_argument("--n-predict", type=int, default=4, help="N heads = bytes predicted per step")
    p.add_argument("--block-size", default="512",
                   help="context length in bytes, or 'auto' to fit the longest supervised example")
    p.add_argument("--dropout", type=float, default=0.1)
    # optimization
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--seed", type=int, default=1337)
    # genetic multi-objective search (minimizes train_loss and val_loss)
    p.add_argument("--ga", action="store_true",
                   help="run a genetic multi-objective hyperparameter search instead of training")
    p.add_argument("--ga-population", type=int, default=12)
    p.add_argument("--ga-generations", type=int, default=5)
    p.add_argument("--ga-eval-steps", type=int, default=200,
                   help="training steps per candidate")
    p.add_argument("--ga-mutation-rate", type=float, default=0.2)
    p.add_argument("--ga-seed", type=int, default=0)
    a = p.parse_args()

    n_predict = a.n_predict
    if a.block_size == "auto":
        from .corpus import load_corpus, suggest_block_size

        block_size = suggest_block_size(load_corpus(a.data), n_predict)
    else:
        block_size = int(a.block_size)
    model_cfg = ModelConfig(
        d_model=a.d_model,
        body=a.body,
        n_heads=a.n_heads,
        mlp_depth=a.mlp_depth,
        mlp_mult=a.mlp_mult,
        lstm_layers=a.lstm_layers,
        n_predict=a.n_predict,
        block_size=block_size,
        dropout=a.dropout,
    )
    train_cfg = TrainConfig(
        out_dir=a.out,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        lr=a.lr,
        weight_decay=a.weight_decay,
        warmup_steps=a.warmup_steps,
        max_steps=a.max_steps,
        eval_interval=a.eval_interval,
        num_workers=a.num_workers,
        amp=not a.no_amp,
        compile=a.compile,
        resume=a.resume,
        seed=a.seed,
    )
    return a.data, model_cfg, train_cfg, a


def main() -> None:
    data, model_cfg, train_cfg, a = _parse_args()
    if a.ga:
        from .genetic import GAConfig, run_genetic_search

        run_genetic_search(
            data, model_cfg, train_cfg,
            GAConfig(
                population=a.ga_population,
                generations=a.ga_generations,
                eval_steps=a.ga_eval_steps,
                mutation_rate=a.ga_mutation_rate,
                seed=a.ga_seed,
            ),
        )
    else:
        train(data, model_cfg, train_cfg)


if __name__ == "__main__":
    main()
