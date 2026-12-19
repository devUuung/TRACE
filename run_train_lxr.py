"""
Train an LXR (Learning to eXplain Recommendations) explainer for a frozen
TRACE recommender checkpoint using the score-preservation factual loss,
top-k target sampling with top-1 coverage, and held-out validation checkpoint
selection.

Usage:
    python run_train_lxr.py model.name=sasrec data.dataset=ml-1m
    python run_train_lxr.py model.name=bert4rec data.dataset=beauty lxr.epochs=40
    python run_train_lxr.py model.name=gru4rec data.dataset=ml-100k lxr.target_top_k=50 lxr.val_ratio=0.1
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from data.datasets import SequentialDataset
from explainers.lxr_model import (
    Explainer,
    LXRScorePreservingLoss,
    build_lxr_checkpoint_path,
    encode_sequence_and_item,
    gather_position_masks,
    save_lxr_checkpoint,
)
from utils.experiment_utils import (
    load_config,
    load_experiment_data,
    load_experiment_model,
    resolve_device,
    resolve_path,
    set_seed,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, 'config', 'default.yaml')


def _split_train_val_sequences(
    all_seqs: torch.Tensor,
    val_ratio: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Deterministically split pre-test user sequences (SequentialDataset
    mode='train', i.e. seq[:-2]) into disjoint train and validation subsets.

    Splitting at the sequence level avoids train/val overlap, and never
    touching the mode='test' sequences (seq[:-1], used by run_explain.py)
    avoids test-set leakage.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"lxr.val_ratio must be in [0.0, 1.0), got {val_ratio}")

    n_total = all_seqs.size(0)
    if val_ratio == 0.0 or n_total < 2:
        return all_seqs, all_seqs[:0]

    n_val = min(n_total - 1, max(1, round(n_total * val_ratio)))
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))
    return all_seqs[perm[n_val:]], all_seqs[perm[:n_val]]


@torch.no_grad()
def _precompute_topk_candidates(
    model: torch.nn.Module,
    seqs: torch.Tensor,
    target_top_k: int,
    num_items: int,
    batch_size: int,
    device: str,
) -> torch.Tensor:
    """
    Top-k recommended items (1-indexed) for each sequence, shape (N, k) with
    k = max(1, min(target_top_k, num_items - 1)). Column 0 is the top-1 item.
    """
    k = max(1, min(target_top_k, num_items - 1))
    if seqs.size(0) == 0:
        return torch.empty((0, k), dtype=torch.long)

    batches: List[torch.Tensor] = []
    for start in range(0, seqs.size(0), batch_size):
        topk = model.top_k(seqs[start:start + batch_size].to(device), k=k)

        # Replace any out-of-range ids with the (clamped) top-1 item.
        invalid = (topk <= 0) | (topk > num_items)
        if invalid.any():
            fallback = topk[:, :1].clamp(1, num_items).expand_as(topk)
            topk = torch.where(invalid, fallback, topk)
        batches.append(topk.cpu())
    return torch.cat(batches)


def _sample_targets(
    topk_candidates: torch.Tensor,
    top1_prob: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """
    Pick one target per row of the (B, k) candidate matrix: column 0 with
    probability `top1_prob`, otherwise a uniformly random column (which can
    also land on column 0).
    """
    bs, k = topk_candidates.shape
    if k == 1 or top1_prob >= 1.0:
        return topk_candidates[:, 0]

    cols = torch.randint(0, k, (bs,), generator=generator)
    use_top1 = torch.rand(bs, generator=generator) < top1_prob
    cols = cols.masked_fill(use_top1, 0)
    return topk_candidates[torch.arange(bs), cols]


def _batch_losses(explainer, model, loss_fn, seq_batch, target_batch, num_items):
    """Forward pass shared by training and evaluation: (combined, fact, neg, l1)."""
    user_vec, item_vec = encode_sequence_and_item(seq_batch, target_batch, num_items)
    pos_masks = gather_position_masks(explainer(user_vec, item_vec), seq_batch)
    return loss_fn(model, seq_batch, target_batch, pos_masks, num_items)


def _run_epoch(
    explainer: Explainer,
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: LXRScorePreservingLoss,
    num_items: int,
    device: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    pick_targets=None,
) -> Tuple[float, float, float, float]:
    """
    One pass over `loader`. Trains when an optimizer is given, otherwise just
    evaluates. If `pick_targets` is given, it maps the loader's second tensor
    (candidate matrix) to per-sequence targets; otherwise that tensor is
    already the target.

    Returns sample-weighted means of (combined, factual, negative, l1) loss.
    """
    training = optimizer is not None
    explainer.train(training)

    sums = torch.zeros(4)
    n_seen = 0
    with torch.set_grad_enabled(training):
        for seq_batch, second in loader:
            targets = pick_targets(second) if pick_targets else second
            seq_batch, targets = seq_batch.to(device), targets.to(device)

            losses = _batch_losses(explainer, model, loss_fn, seq_batch, targets, num_items)
            if training:
                optimizer.zero_grad()
                losses[0].backward()
                optimizer.step()

            bs = seq_batch.size(0)
            sums += torch.tensor([l.item() for l in losses]) * bs
            n_seen += bs

    return tuple((sums / max(1, n_seen)).tolist())


def _fmt(metrics: Tuple[float, ...]) -> str:
    loss, fact, neg, l1 = metrics
    return f"loss={loss:.4f} fact={fact:.4f} neg={neg:.4f} l1={l1:.4f}"


def train_lxr(cfg) -> str:
    device = resolve_device(str(cfg.training.device))
    cfg.training.device = device
    seed = int(cfg.seed)
    set_seed(seed)

    dataset = str(cfg.data.dataset)
    model_name = str(cfg.model.name)

    data_bundle = load_experiment_data(cfg, dataset)
    num_items = int(data_bundle['info']['num_items'])

    model, rec_ckpt_path = load_experiment_model(cfg)
    model.eval().requires_grad_(False)
    model_max_len = int(getattr(model, 'max_len', cfg.data.max_len))
    print(f"Loaded frozen {model_name} from {rec_ckpt_path} (num_items={num_items}, max_len={model_max_len})")

    train_ds = SequentialDataset(data_bundle['user_seqs'], max_len=model_max_len, num_items=num_items, mode='train')
    if len(train_ds) == 0:
        raise RuntimeError(f"No training sequences available for dataset={dataset}")

    # ---- Hyperparameters ----
    hidden_size = int(cfg.lxr.hidden_size)
    lr = float(cfg.lxr.lr)
    batch_size = int(cfg.lxr.batch_size)
    epochs = int(cfg.lxr.epochs)
    lambda_pos = float(cfg.lxr.lambda_pos)
    lambda_neg = float(cfg.lxr.lambda_neg)
    alpha = float(cfg.lxr.alpha)
    factual_epsilon = float(getattr(cfg.lxr, 'factual_epsilon', 0.1))
    target_top_k = int(getattr(cfg.lxr, 'target_top_k', 50))
    target_top1_prob = float(getattr(cfg.lxr, 'target_top1_prob', 0.2))
    val_ratio = float(getattr(cfg.lxr, 'val_ratio', 0.1))
    lr_decay_step = int(cfg.lxr.lr_decay_step)
    lr_decay_gamma = float(cfg.lxr.lr_decay_gamma)

    if epochs < 1:
        raise ValueError(f"lxr.epochs must be >= 1, got {epochs}")
    if target_top_k < 1:
        raise ValueError(f"lxr.target_top_k must be >= 1, got {target_top_k}")
    if not 0.0 <= target_top1_prob <= 1.0:
        raise ValueError(f"lxr.target_top1_prob must be in [0.0, 1.0], got {target_top1_prob}")

    all_seqs = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
    train_seqs, val_seqs = _split_train_val_sequences(all_seqs, val_ratio, seed)

    precompute_bs = max(64, batch_size)

    def topk_for(seqs: torch.Tensor) -> torch.Tensor:
        return _precompute_topk_candidates(model, seqs, target_top_k, num_items, precompute_bs, device)

    train_topk = topk_for(train_seqs)
    effective_k = train_topk.size(1)

    train_loader = DataLoader(
        TensorDataset(train_seqs, train_topk),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )
    train_target_gen = torch.Generator().manual_seed(seed + 2)

    val_loader: Optional[DataLoader] = None
    if val_seqs.size(0) > 0:
        # Validation targets are sampled once so every epoch is scored on the same ones.
        val_targets = _sample_targets(
            topk_for(val_seqs), target_top1_prob, torch.Generator().manual_seed(seed + 3)
        )
        val_loader = DataLoader(TensorDataset(val_seqs, val_targets), batch_size=precompute_bs, shuffle=False)

    print(
        f"LXR split: train_seqs={train_seqs.size(0)}, val_seqs={val_seqs.size(0)} "
        f"(val_ratio={val_ratio:.2f}), target_top_k={effective_k}, "
        f"target_top1_prob={target_top1_prob:.2f}, factual_epsilon={factual_epsilon}"
    )

    explainer = Explainer(num_items, num_items, hidden_size).to(device)
    optimizer = torch.optim.Adam(explainer.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_step, gamma=lr_decay_gamma)
        if lr_decay_step > 0
        else None
    )
    loss_fn = LXRScorePreservingLoss(
        lambda_pos=lambda_pos,
        lambda_neg=lambda_neg,
        alpha=alpha,
        epsilon=factual_epsilon,
    )

    ckpt_path = build_lxr_checkpoint_path(
        checkpoint_dir=str(cfg.lxr.checkpoint_dir),
        model_name=model_name,
        dataset=dataset,
        explicit_path=getattr(cfg.lxr, 'checkpoint_path', None),
    )

    metric_label = 'val_loss' if val_loader is not None else 'train_loss'
    base_hparams = {
        'lambda_pos': lambda_pos,
        'lambda_neg': lambda_neg,
        'alpha': alpha,
        'factual_epsilon': factual_epsilon,
        'factual_loss': 'score_preservation',
        'target_top_k': target_top_k,
        'effective_target_top_k': effective_k,
        'target_top1_prob': target_top1_prob,
        'val_ratio': val_ratio,
        'n_train_seqs': train_seqs.size(0),
        'n_val_seqs': val_seqs.size(0),
        'selection_metric': metric_label,
        'lr': lr,
        'batch_size': batch_size,
        'epochs': epochs,
    }

    def sample_train_targets(candidates: torch.Tensor) -> torch.Tensor:
        return _sample_targets(candidates, target_top1_prob, train_target_gen)

    best_loss = float('inf')
    best_epoch = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            explainer, model, train_loader, loss_fn, num_items, device,
            optimizer=optimizer, pick_targets=sample_train_targets,
        )
        if scheduler is not None:
            scheduler.step()

        val_metrics = (
            _run_epoch(explainer, model, val_loader, loss_fn, num_items, device)
            if val_loader is not None
            else None
        )

        if val_metrics is not None:
            print(f"Epoch {epoch}/{epochs} | train {_fmt(train_metrics)} | val {_fmt(val_metrics)}")
        else:
            print(f"Epoch {epoch}/{epochs} | {_fmt(train_metrics)}")

        monitored_loss = (val_metrics or train_metrics)[0]
        if monitored_loss < best_loss:
            best_loss, best_epoch = monitored_loss, epoch
            save_lxr_checkpoint(
                explainer,
                ckpt_path,
                num_items=num_items,
                hidden_size=hidden_size,
                model_name=model_name,
                dataset=dataset,
                epoch=epoch,
                loss=best_loss,
                hparams={
                    **base_hparams,
                    'train_loss': train_metrics[0],
                    'val_loss': val_metrics[0] if val_metrics is not None else None,
                },
            )

    if best_epoch == 0:
        raise RuntimeError("LXR training failed to produce a finite checkpoint loss")

    print(
        f"Saved best LXR checkpoint (epoch={best_epoch}, {metric_label}={best_loss:.4f}) "
        f"to {ckpt_path} in {time.time() - t0:.1f}s"
    )
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description='Train LXR explainer on frozen TRACE recommender')
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config, base_dir=SCRIPT_DIR), args.overrides)
    train_lxr(cfg)


if __name__ == '__main__':
    main()