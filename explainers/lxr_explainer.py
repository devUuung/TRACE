"""
LXR (Learning to eXplain Recommendations) counterfactual explainer for TRACE. It
uses a trained LXR explainer to score the importance of each interaction
position in the user's history, then replaces positions in ascending or descending
order forn bring in and push out respectively. The LXR only provides the
importance scores and TRACE's existing candidate retrieval and evaluation is
used.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from .base import BaseExplainer, RankConstraint, hamming_distance
from .lxr_model import (
    Explainer,
    build_lxr_checkpoint_path,
    encode_sequence_and_item,
    gather_position_masks,
    load_lxr_checkpoint,
)


class LXRExplainer(BaseExplainer):
    """
    LXR counterfactual explainer adapted to TRACE's sequential recommenders.
    The changes to the model design, to make it fit with TRACE's requirements,
    are described in lxr_model.py.
    """

    def __init__(
        self,
        model,
        num_items: int,
        max_edits: int = 5,
        query_budget: int = 5000,
        device: str = "cuda",
        checkpoint_path: Optional[str] = None,
        checkpoint_dir: str = "./checkpoints",
        dataset_name: Optional[str] = None,
        hidden_size: int = 64,
        k_candidates: int = 12,
        eval_batch_size: int = 256,
        explainer_model: Optional[Explainer] = None,
    ):
        super().__init__(
            model=model,
            num_items=num_items,
            max_edits=max_edits,
            query_budget=query_budget,
            device=device,
        )

        self.k_candidates = max(1, int(k_candidates))
        self.eval_batch_size = max(1, int(eval_batch_size))
        self._emb_norm: Optional[torch.Tensor] = None
        self._emb_norm_device: Optional[str] = None

        # The explainer needs to be trained separately, and the checkpoint
        # path must be provided.
        if explainer_model is not None:
            self.explainer = explainer_model.to(self.device)
            self.checkpoint_path = checkpoint_path
            self.checkpoint_meta: Dict[str, Any] = {}
        else:
            self.explainer, self.checkpoint_meta = self._load_explainer(
                checkpoint_path, checkpoint_dir, dataset_name, hidden_size
            )

        # We set here the explainer to eval mode, because this is an explainer
        # model, and TRACE orginally has none, this does not happen upstream.
        self.explainer.eval()

    def _load_explainer(
        self, checkpoint_path, checkpoint_dir, dataset_name, hidden_size
    ):
        model_name = self._model_name()
        self.checkpoint_path = build_lxr_checkpoint_path(
            checkpoint_dir=checkpoint_dir,
            model_name=model_name,
            dataset=dataset_name or "unknown",
            explicit_path=checkpoint_path,
        )
        try:
            return load_lxr_checkpoint(
                self.checkpoint_path,
                device=self.device,
                num_items=self.num_items,
                hidden_size=hidden_size,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"LXR checkpoint not found at '{self.checkpoint_path}'. "
                f"Train it first with: python run_train_lxr.py "
                f"model.name={model_name} data.dataset={dataset_name or '<dataset>'}"
            ) from exc

    @torch.no_grad()
    def compute_importance_scores(
        self, seq: List[int], conditioned_item: int
    ) -> torch.Tensor:
        """
        Per-position importance scores aligned with seq.
        Padding positions (seq[p] == 0) always get 0.0.
        """
        # Convert to tensors to be able to use it in the lxr explainer model.
        seq_tensor = torch.as_tensor(
            seq, dtype=torch.long, device=self.device
        ).unsqueeze(0)
        target_tensor = torch.as_tensor(
            [conditioned_item], dtype=torch.long, device=self.device
        )

        # Convert the TRACE sequence and target, shape (B, L) and (B) to the
        # LXR multi-hot and one-hot representations, shape (B, L, num_items)
        # and (B, num_items).
        user_vec, item_vec = encode_sequence_and_item(
            seq_tensor, target_tensor, self.num_items
        )
        item_masks = self.explainer(user_vec, item_vec)
        # Convert the LXR multi-hot representation back to the TRACE per-position
        # importance scores, shape (B, L).
        pos_masks = gather_position_masks(item_masks, seq_tensor)[0]

        non_pad = (seq_tensor[0] > 0) & (seq_tensor[0] <= self.num_items)
        return pos_masks.masked_fill(~non_pad, 0.0)

    def _ensure_similarity_index(self) -> None:
        """Cache L2-normalized item embeddings (1..num_items) like TRACE."""
        device_key = str(self.device)
        if self._emb_norm is not None and self._emb_norm_device == device_key:
            return
        with torch.no_grad():
            emb = self.model.item_emb.weight[1 : self.num_items + 1]
            self._emb_norm = F.normalize(emb.float(), dim=-1)
            self._emb_norm_device = device_key

    def _cosine_candidates(
        self,
        target_item: int,
        k: int,
        most_similar: bool,
        exclude_items: Set[int],
    ) -> List[int]:
        """
        Return up to k valid item IDs ordered by cosine similarity to target_item:
        most similar first (bring-in) or least similar first (push-out).
        """
        if k <= 0 or not (1 <= target_item <= self.num_items):
            return []

        self._ensure_similarity_index()
        assert self._emb_norm is not None

        sim = (self._emb_norm @ self._emb_norm[target_item - 1]).clone()
        exclude_indices = sorted(
            {item - 1 for item in exclude_items if 1 <= item <= self.num_items}
        )
        if exclude_indices:
            mask_val = -float("inf") if most_similar else float("inf")
            idx_tensor = torch.tensor(
                exclude_indices, dtype=torch.long, device=sim.device
            )
            sim[idx_tensor] = mask_val

        num_valid = self.num_items - len(exclude_indices)
        if num_valid <= 0:
            return []

        k_eff = min(k, num_valid)
        _, top_idx = sim.topk(k_eff, largest=most_similar)
        return [int(i) + 1 for i in top_idx.tolist()]

    def _best_candidate(
        self,
        seq: List[int],
        pos: int,
        constraint: RankConstraint,
        exclude_items: Set[int],
        k: Optional[int] = None,
    ) -> Tuple[Optional[int], Optional[torch.Tensor]]:
        """
        arguments:
            seq: the current working sequence
            pos: the position to replace
            constraint: the rank constraint to satisfy
            exclude_items: item IDs to exclude from candidate retrieval
            k: number of candidate items to retrieve and evaluate (defaults to self.k_candidates)

        returns:
            best_item: the item that produces the best score at pos
            best_scores: the scores produced by best_item at pos

        Retrieves up to k candidate items using cosine similarity in the
        recommender's item-embedding space (most similar to the target for
        bring-in, least similar for push-out), evaluates them at pos, and
        returns the candidate that best advances the rank constraint.
        """
        num_candidates = self.k_candidates if k is None else int(k)
        limit = min(num_candidates, self.budget_remaining())
        if limit <= 0:
            return None, None

        most_similar = constraint.kind == "bring_in"
        items = self._cosine_candidates(
            target_item=constraint.item,
            k=limit,
            most_similar=most_similar,
            exclude_items=exclude_items,
        )
        if not items:
            return None, None

        best_item, best_scores, best_key = None, None, None
        base = torch.tensor(seq, dtype=torch.long, device=self.device)

        for start in range(0, len(items), self.eval_batch_size):
            chunk_items = items[start : start + self.eval_batch_size]
            batch = base.repeat(len(chunk_items), 1)
            batch[:, pos] = torch.tensor(
                chunk_items, dtype=torch.long, device=self.device
            )

            scores = self.get_scores_batch(batch).float()
            self.mask_scores_batch_inplace(scores, batch)

            keys = [constraint.summarize(row).beam_sort_key for row in scores]
            idx = min(range(len(keys)), key=keys.__getitem__)
            key = keys[idx]

            if best_key is None or key < best_key:
                best_key, best_item, best_scores = (
                    key,
                    chunk_items[idx],
                    scores[idx],
                )

        return best_item, best_scores

    def explain(
        self,
        original_seq: List[int],
        original_rec: int,
        candidate_positions: List[int],
        candidate_items: Dict[int, List[int]],
        target_rec: Optional[int] = None,
        rank_constraint: Optional[RankConstraint] = None,
    ) -> Tuple[Optional[List[int]], Dict]:
        """
        arguments:
            original_seq: the original padded user interaction sequence
            original_rec: the item ID originally recommended at top-1
            candidate_positions: sequence positions eligible for replacement
            candidate_items: mapping from position index to candidate item IDs
            target_rec: optional target item ID for top-1 bring-in explanations
            rank_constraint: optional bring-in or push-out top-k constraint

        returns:
            cf_seq: the counterfactual sequence if valid, otherwise None
            info: dictionary containing explanation metadata and query usage

        This function generates a counterfactual explanation by combining LXR's
        learned importance scores with TRACE's greedy candidate replacement. The
        LXR explainer scores every position in the user history once with respect
        to the conditioned item, and those scores determine the order in which
        positions are edited until the rank constraint is satisfied or the edit
        or query budget runs out.
        """

        self.reset_query_count()
        constraint = self.resolve_rank_constraint(
            target_rec=target_rec, rank_constraint=rank_constraint
        )

        if constraint is None:
            # A bring-in or push-out constraint is required; if none is provided,
            # return early without generating a counterfactual.
            info: Dict[str, Any] = {
                "method": "lxr",
                "valid": False,
                "edit_distance": 0,
                "queries_used": 0,
                "target_rec": None,
            }
            return None, info

        conditioned_item = constraint.item
        # Boolean to determine whether to edit positions in descending or
        # ascending order of importance.
        most_important_first = constraint.kind != "bring_in"

        importance = self.compute_importance_scores(
            original_seq, conditioned_item
        )

        editable = dict.fromkeys(
            p
            for p in candidate_positions
            if 0 <= p < len(original_seq) and original_seq[p] != 0
        )
        ordered_positions = sorted(
            editable,
            key=lambda p: float(importance[p]),
            reverse=most_important_first,
        )

        # Greedily edit at most max_edits positions on a working copy of the
        # sequence, stopping if we run out of black-box query budget.
        s = list(original_seq)
        is_valid = False
        excluded: Set[int] = (
            {item for item in original_seq if item != 0}
            | {constraint.item}
            | set(self.forbidden_items)
        )

        for p in ordered_positions[: self.max_edits]:
            if self.budget_remaining() <= 0:
                break

            # Retrieve top-k cosine-similar (bring-in) or least-similar (push-out)
            # candidates and greedily commit the best replacement at position p.
            best_item, best_scores = self._best_candidate(
                s,
                p,
                constraint,
                k=self.k_candidates,
                exclude_items=excluded,
            )
            if best_item is None or best_scores is None:
                continue

            s[p] = best_item
            excluded.add(best_item)
            if self.forbid_constraint_items and constraint.kind == "bring_in":
                above = (
                    (best_scores > best_scores[constraint.item])
                    .nonzero()
                    .flatten()
                    .tolist()
                )
                excluded.update(above)

            # Check whether the edit satisfies the rank constraint and stop early
            # if so.
            is_valid = constraint.is_satisfied(best_scores)
            if is_valid:
                break

        info: Dict[str, Any] = {
            "method": "lxr",
            "valid": is_valid,
            "edit_distance": hamming_distance(original_seq, s),
            "queries_used": self.query_count,
            "target_rec": (
                constraint.item if constraint.kind == "bring_in" else None
            ),
            "rank_constraint": {
                "kind": constraint.kind,
                "top_k": constraint.top_k,
                "target_item": constraint.item,
            },
        }

        return (s if is_valid else None), info
