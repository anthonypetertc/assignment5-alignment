import torch
import numpy as np
from typing import Literal

from cs336_alignment.sft_helpers import masked_normalize


def compute_group_normalized_rewards(
    reward_fn,
    rollout_responses,
    repeated_ground_truths,
    group_size,
    advantage_eps,
    normalize_by_std
):
    advantages = []
    raw_scores = []
    # Cache full reward dicts so the caller never needs to re-invoke reward_fn.
    all_reward_dicts: list[dict] = []

    for i in range(int(len(rollout_responses) / group_size)):
        group_rewards = []
        for resp, ground_truth in zip(
            rollout_responses[i * group_size : (i + 1) * group_size],
            repeated_ground_truths[i * group_size : (i + 1) * group_size],
        ):
            reward_dict = reward_fn(resp, ground_truth)
            all_reward_dicts.append(reward_dict)
            group_rewards.append(reward_dict["reward"])

        raw_scores.extend(group_rewards)
        group_mean = np.mean(group_rewards)
        group_std = np.std(group_rewards, ddof=1)
        group_rewards = [(rew - group_mean) for rew in group_rewards]
        if normalize_by_std:
            group_rewards = [rew / (group_std + advantage_eps) for rew in group_rewards]
        advantages.extend(group_rewards)

    advantages = torch.tensor(advantages)
    raw_scores = torch.tensor(raw_scores)

    # Aggregate per-key means from the cached dicts so callers can read
    # format_reward / answer_reward without paying for a second reward_fn pass.
    keys = all_reward_dicts[0].keys() if all_reward_dicts else []
    aggregated = {k: float(np.mean([d[k] for d in all_reward_dicts])) for k in keys}

    return advantages, raw_scores, aggregated


def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor, 
    policy_log_probs: torch.Tensor
) -> torch.Tensor:
    return - raw_rewards_or_advantages.unsqueeze(-1) * policy_log_probs


def compute_grp_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ratio = torch.exp(policy_log_probs  - old_log_probs)
    clipped_ratio = torch.clip(ratio, min = 1-cliprange, max = 1+cliprange)
    unclipped_loss = ratio * advantages.unsqueeze(-1)
    clipped_loss = clipped_ratio * advantages.unsqueeze(-1)
    loss = -torch.minimum(unclipped_loss, clipped_loss)
    return loss, {}


    
def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    if loss_type == "no_baseline":
        assert raw_rewards is not None, "raw_rewards required for loss_type='no_baseline'"
        loss = compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs)
        return loss, {}
    elif loss_type == "reinforce_with_baseline":
        assert advantages is not None, "advantages required for loss_type='reinforce_with_baseline'"
        loss = compute_naive_policy_gradient_loss(advantages, policy_log_probs)
        return loss, {}
    elif loss_type == "grpo_clip":
        assert advantages is not None, "advantages required for loss_type='grpo_clip'"
        assert old_log_probs is not None, "old_log_probs required for loss_type='grpo_clip'"
        assert cliprange is not None, "cliprange required for loss_type='grpo_clip'"
        loss, metadata = compute_grp_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
        return loss, metadata
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None
):
    mask = mask.float()
    return (tensor * mask).sum(dim=dim) / mask.sum(dim=dim)


def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    length_normalize: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    loss, _ = compute_policy_gradient_loss(
        policy_log_probs,
        loss_type,
        raw_rewards,
        advantages,
        old_log_probs,
        cliprange
    )
    if length_normalize:
        # Divide by total response tokens: each token contributes equally
        # regardless of which sequence it came from.
        scaled_loss = masked_mean(loss, response_mask) / gradient_accumulation_steps
    else:
        # Divide by number of sequences: each sequence contributes its total
        # token loss, so longer sequences have proportionally larger gradients.
        micro_batch_size = response_mask.shape[0]
        scaled_loss = masked_normalize(
            loss, response_mask,
            normalize_constant=gradient_accumulation_steps * micro_batch_size,
        )
    scaled_loss.backward()
    return scaled_loss, {"loss": loss.mean().item(), "effective_size": torch.sum(response_mask).item()}