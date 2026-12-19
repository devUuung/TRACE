"""
LXR (Learning to eXplain Recommendations) neural explainer and loss.

Adapted from the original LXR implementation:
    https://github.com/DeltaLabTLV/LXR (code/LXR_training.ipynb)

We modified the LXR implementation to work with the TRACE codebase. We had
to create functions that can convert TRACE's input format to that
of LXR and vice versa. We also had to modify the loss function to align with
the bring-in task objective.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Explainer(nn.Module):
    """
    Original LXR explainer from https://github.com/DeltaLabTLV/LXR.

    Takes a multi-hot user history vector and a one-hot target item vector and
    outputs per-item importance weights in [0, 1].
    """

    def __init__(self, user_size: int, item_size: int, hidden_size: int):
        super().__init__()
        self.user_size = user_size
        self.item_size = item_size
        self.hidden_size = hidden_size

        self.users_fc = nn.Linear(
            in_features=user_size, out_features=hidden_size
        )
        self.items_fc = nn.Linear(
            in_features=item_size, out_features=hidden_size
        )
        self.bottleneck = nn.Sequential(
            nn.Tanh(),
            nn.Linear(in_features=hidden_size * 2, out_features=hidden_size),
            nn.Tanh(),
            nn.Linear(in_features=hidden_size, out_features=user_size),
            nn.Sigmoid(),
        )

    def forward(
        self, user_tensor: torch.Tensor, item_tensor: torch.Tensor
    ) -> torch.Tensor:
        user_output = self.users_fc(user_tensor.float())
        item_output = self.items_fc(item_tensor.float())
        combined_output = torch.cat((user_output, item_output), dim=-1)
        expl_scores = self.bottleneck(combined_output)
        return expl_scores


def encode_sequence_and_item(
    input_seq: torch.Tensor,
    target_items: torch.Tensor,
    num_items: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    arguments:
        input_seq: (B, L) tensor of item IDs in the user history, padded
        target_items: (B,) tensor of item IDs for the target items
        num_items: total number of items in the dataset

    returns:
        user: (B, num_items) multi-hot tensor of user history
        item: (B, num_items) one-hot tensor of target items

    This function turns TRACE's input format into the input format the LXR
    explainer expects. The TRACE format is and input_seq of size (B, L), where
    B is the number of batches and L is the length of the sequence. The LXR
    explainer returns a value between [0, 1] for every item in the dataset. So
    the LXR format is (B, num_items), where B is the number of batches and num_items
    the number of items in the dataset. The input of the explainer is a multi-hot
    encoded vector for the user history and one-hot encoded for the target
    item so that is what this function returns.

    """
    B = input_seq.size(0)
    user = torch.zeros(B, num_items, device=input_seq.device)
    item = torch.zeros(B, num_items, device=input_seq.device)

    # skip padding, which has value 0, and anything outside the item range
    # which can be special tokens like BERT4Rec's [MASK] token. The item IDs
    # are 1-indexed, so we subtract 1 to get the correct index in the multi-hot
    # vector.
    # shape valid_user_items: (B, L) boolean tensor, where true is for valid
    # item IDs
    valid_user_items = (input_seq > 0) & (input_seq <= num_items)
    # Rows contain the batch indices of the valid items, so we can use them
    # to index into the user tensor and set the corresponding positions to 1.0.
    rows = valid_user_items.nonzero(as_tuple=True)[0]
    user[rows, input_seq[valid_user_items] - 1] = 1.0

    # The same happens here for the target items
    valid_target_items = (target_items > 0) & (target_items <= num_items)
    rows = valid_target_items.nonzero(as_tuple=True)[0]
    item[rows, target_items[valid_target_items] - 1] = 1.0

    return user, item


def gather_position_masks(
    item_masks: torch.Tensor, input_seq: torch.Tensor
) -> torch.Tensor:
    """
    arguments:
        item_masks: (B, num_items) tensor of item-level masks
        input_seq: (B, L) tensor of item IDs in the user history which is padded

    returns:
        (B, L) tensor of sequence-level masks

    The function does the opposite of encode_sequence_and-item. This function
    shifts the item_masks back to the item id index and maps the explainer
    scores back to the items in the original input sequence. So it maps
    (B, num_items) -> (B, L). Padding (0) and out-of-range tokens receive 0.0.
    """
    num_items = item_masks.size(1)
    # Prepend a 0.0 column, meaning every item k shifts back from index k-1 to k.
    # This matchees the IDs in input_seq.
    padded_masks = F.pad(item_masks, (1, 0), value=0.0)
    # Here we are applying padding to items out of range, and also making the
    # conversion back to TRACE (B, L).
    valid = (input_seq > 0) & (input_seq <= num_items)
    safe_seq = input_seq.masked_fill(~valid, 0)

    # For every batch row b and sequence position p, this computes:
    # pos_masks[b, p] = padded_masks[b, safe_seq[b, p]]

    return torch.gather(padded_masks, dim=1, index=safe_seq)


def forward_recommender_with_mask(
    model: nn.Module, input_seq: torch.Tensor, pos_mask: torch.Tensor
) -> torch.Tensor:
    """
    arguments:
        model: the recommender model to run
        input_seq: (B, L) tensor of item IDs in the user history which is padded
        pos_mask: (B, L) tensor of item-level masks in [0, 1]

    returns:
        (B, num_items) tensor of scores for every item in the dataset

    This function runs the recommender on a masked version of the input sequence.
    To use the importance scores returned by the explainer, we multiply the
    embedding of every item by its score in pos_mask, so a score of 1 keeps the
    item, 0 removes it and anything in downscales the embedding in the embedding
    space. Because the masking happens on the embeddings, gradients can flow
    back to the LXR explainer, while the recommender itself stays frozen. SASRec,
    BERT4Rec and GRU4Rec each build their input embeddings slightly differently,
    so we have to account for each recommender individually. This means that the
    model-agnoistic argument of the original LXR paper no longer holds with
    sequential recommenders.
    """

    # Bert uses mask tokens
    if hasattr(model, "mask_token"):
        # BERT4Rec predicts the next item from a mask token at the end of the
        # sequence. Sequences without one are shifted one step to the left and
        # get a mask added at the end so that bert can make the prediction.

        has_mask = (input_seq == model.mask_token).any(dim=1)
        if has_mask.all():
            model_seq = input_seq
            effective_mask = pos_mask
        else:
            model_seq = model._prepare_prediction_input(input_seq)
            effective_mask = pos_mask.clone()
            rows = ~has_mask
            # Add the mask at the end of the sequence for rows where the mask
            # is not present.
            effective_mask[rows, :-1] = pos_mask[rows, 1:]
            effective_mask[rows, -1] = 1.0

        # Mask the item embeddings, add the position embeddings and apply the padding mask.
        seq_emb = model.item_emb(model_seq) * effective_mask.unsqueeze(-1)
        positions = torch.arange(
            model_seq.size(1), device=model_seq.device
        ).unsqueeze(0)
        seq_emb = seq_emb + model.pos_emb(positions)
        seq_emb = seq_emb.masked_fill((model_seq == 0).unsqueeze(-1), 0.0)

        return model.forward_from_emb(seq_emb, model_seq)

    # Same idea as with bert, but SASRec also scales the item embeddings by
    # hidden_dim ** 0.5, see https://github.com/kang205/SASRec/blob/master/modules.py
    # line 128 before adding position embeddings. Sasrec is unidirectional, so no
    # mask is needed at the end of the sequence because the model predicts the
    # next item based on the user history.
    if hasattr(model, "pos_emb"):
        seq_emb = model.item_emb(input_seq) * pos_mask.unsqueeze(-1)
        seq_emb = seq_emb * (model.hidden_dim**0.5)
        positions = torch.arange(
            input_seq.size(1), device=input_seq.device
        ).unsqueeze(0)
        seq_emb = seq_emb + model.pos_emb(positions)
        seq_emb = seq_emb.masked_fill((input_seq == 0).unsqueeze(-1), 0.0)
        return model.forward_from_emb(seq_emb, input_seq)

    # GRU4Rec works differently from the other two models. It does not use
    # position embeddings, instead it is a type of RNN that takes the item
    # embeddings and passes them through a GRU layer. So only the item
    # embeddings need to be masked. On the GPU, cuDNN can only do the backward pass
    # of a GRU in train mode, so we switch the GRU to train mode for this call
    # and back to eval afterwards.
    seq_emb = model.item_emb(input_seq) * pos_mask.unsqueeze(-1)
    if (
        seq_emb.is_cuda
        and torch.is_grad_enabled()
        and hasattr(model, "gru")
        and not model.gru.training
    ):
        model.gru.train()
        try:
            return model.forward_from_emb(seq_emb, input_seq)
        finally:
            model.gru.eval()
    return model.forward_from_emb(seq_emb, input_seq)


class LXRScorePreservingLoss(nn.Module):
    """
    The objective of this loss is to identify interactions that are important
    for a target recommendation. We achieve this using positive and negative
    masks applied to the user's interaction history.

    In the original LXR objective, the factual loss encourages the explainer
    to produce a mask that preserves the target item as the top recommendation.
    However, for the bring-in task, the target item is selected independently
    of the user's original top recommendation, resulting in a mismatch between
    training and inference.

    To address this, we replace the original factual objective with a new
    version. The positive mask must preserve the target item's original
    recommendation score, allowing a decrease of at most epsilon compared to
    the unmasked input. This encourages the explainer to identify interactions
    that are sufficient to maintain the target item's original recommendation
    score.

    Note that the negative loss converts the recommender output to probabilities,
    while the factual loss uses the logits. The negative mask and L1 sparsity
    regularisation remain unchanged. The negative loss encourages the opposite
    of the factual loss by penalizing the explainer when the target item is
    recommended when the negative loss is applied. The sparsity loss encourages
    the explanation mask to stay sparse, meaning that only the most relevant
    items in the user history contribute to the recommendation.

    The loss is defined as follows:

        L_factual = mean(max(0, s_y(x) - s_y(x_m) - epsilon))
        L_neg = mean(-log(1 - P(y | x * (1 - m))))
        L_l1 = mean(m[non_pad])

        L = lambda_pos * L_factual
          + lambda_neg * L_neg
          + alpha * L_l1
    """

    def __init__(
        self,
        lambda_pos: float,
        lambda_neg: float,
        alpha: float,
        epsilon: float = 0.1,
    ):
        super().__init__()
        self.lambda_pos = float(lambda_pos)
        self.lambda_neg = float(lambda_neg)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)

    def forward(
        self,
        model: nn.Module,
        input_seq: torch.Tensor,
        target_items: torch.Tensor,
        pos_masks: torch.Tensor,
        num_items: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        non_pad_positions = (input_seq > 0) & (input_seq <= num_items)
        non_pad_positions_mask = non_pad_positions.float()

        # The importance mask is applied here to the input sequence. The mask
        # contains the importance scores for every item in the user history, so we can use it
        # to create a positive and negative mask for the user history.
        masked_pos = pos_masks * non_pad_positions_mask
        masked_neg = (1.0 - pos_masks) * non_pad_positions_mask
        rows = torch.arange(target_items.size(0), device=target_items.device)

        with torch.no_grad():
            scores_original = forward_recommender_with_mask(
                model, input_seq, non_pad_positions_mask
            )

        scores_pos = forward_recommender_with_mask(model, input_seq, masked_pos)
        scores_neg = forward_recommender_with_mask(model, input_seq, masked_neg)

        s_original = scores_original[rows, target_items].float()
        s_pos = scores_pos[rows, target_items].float()
        factual_loss = torch.relu(s_original - s_pos - self.epsilon).mean()

        neg_probs = F.softmax(scores_neg[:, 1 : num_items + 1], dim=-1)
        target_probs = neg_probs[rows, target_items - 1]

        neg_loss = torch.mean(-torch.log(1.0 - target_probs))
        l1 = (
            masked_pos[non_pad_positions].mean()
            if non_pad_positions.any()
            else masked_pos.mean()
        )

        combined_loss = (
            self.lambda_pos * factual_loss
            + self.lambda_neg * neg_loss
            + self.alpha * l1
        )
        return combined_loss, factual_loss, neg_loss, l1


def build_lxr_checkpoint_path(
    checkpoint_dir: str,
    model_name: str,
    dataset: str,
    explicit_path: Optional[str] = None,
) -> str:
    if explicit_path:
        return explicit_path
    return os.path.join(checkpoint_dir, f"lxr_{model_name}_{dataset}.pt")


def save_lxr_checkpoint(
    explainer: Explainer,
    checkpoint_path: str,
    *,
    num_items: int,
    hidden_size: int,
    model_name: str,
    dataset: str,
    epoch: int,
    loss: float,
    hparams: Optional[Dict[str, Any]] = None,
) -> None:
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    torch.save(
        {
            "explainer_state_dict": explainer.state_dict(),
            "num_items": int(num_items),
            "hidden_size": int(hidden_size),
            "model_name": str(model_name),
            "dataset": str(dataset),
            "epoch": int(epoch),
            "loss": float(loss),
            "hparams": hparams or {},
        },
        checkpoint_path,
    )


def load_lxr_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
    num_items: Optional[int] = None,
    hidden_size: Optional[int] = None,
) -> Tuple[Explainer, Dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if isinstance(checkpoint, dict) and "explainer_state_dict" in checkpoint:
        ckpt_num_items = int(checkpoint["num_items"])
        ckpt_hidden_size = int(checkpoint["hidden_size"])
        if num_items is not None and ckpt_num_items != int(num_items):
            raise ValueError(
                f"LXR checkpoint num_items={ckpt_num_items} does not match expected num_items={num_items}"
            )
        explainer = Explainer(
            ckpt_num_items, ckpt_num_items, ckpt_hidden_size
        ).to(device)
        explainer.load_state_dict(checkpoint["explainer_state_dict"])
        meta = {
            k: v for k, v in checkpoint.items() if k != "explainer_state_dict"
        }
    else:
        if num_items is None or hidden_size is None:
            raise ValueError(
                "num_items and hidden_size are required for raw state_dict LXR checkpoints"
            )
        explainer = Explainer(
            int(num_items), int(num_items), int(hidden_size)
        ).to(device)
        explainer.load_state_dict(checkpoint)
        meta = {}
    explainer.eval()
    return explainer, meta
