# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.amp import AMPDiscriminator, LossType


class AMPDiscriminatorBank(nn.Module):
    """AMP discriminators selected by arm takeover history.

    Supports the four control-authority routes, or a single full-body ``none`` route
    used as the fixed-fullbody takeover baseline.
    """

    ROUTE_NAMES = ("none", "left", "right", "both")

    def __init__(
        self,
        disc_obs_steps: int,
        loss_type: LossType,
        full_obs_dim: int,
        routes: dict,
        style_reward_scale: float,
        task_style_lerp: float,
        device: str,
        obs_groups: dict,
    ) -> None:
        """Initialize the isolated PD training components."""
        super().__init__()
        route_keys = set(routes)
        if route_keys == set(self.ROUTE_NAMES):
            self.names = self.ROUTE_NAMES
            self.force_fullbody = False
        elif route_keys == {"none"}:
            self.names = ("none",)
            self.force_fullbody = True
        else:
            raise ValueError(
                "Configure either none/left/right/both discriminator routes, or only none for the full-body baseline."
            )
        self.full_obs_dim = full_obs_dim
        self.discriminators = nn.ModuleDict()
        for name in self.names:
            cfg = routes[name]
            columns = tuple(cfg["input_indices"])
            if (
                not columns
                or len(set(columns)) != len(columns)
                or any(not isinstance(c, int) or not 0 <= c < full_obs_dim for c in columns)
            ):
                raise ValueError(f"Invalid input_indices for discriminator route {name}.")
            self.register_buffer("columns_" + name, torch.tensor(columns, device=device), persistent=False)
            self.discriminators[name] = AMPDiscriminator(
                disc_obs_dim=len(columns),
                disc_obs_steps=disc_obs_steps,
                obs_groups={},
                loss_type=loss_type,
                hidden_dims=cfg["hidden_dims"],
                activation=cfg["activation"],
                style_reward_scale=style_reward_scale,
                task_style_lerp=task_style_lerp,
                device=device,
            )
        self.disc_obs_steps = disc_obs_steps
        self.obs_groups = obs_groups

    def _get_grouped_obs(self, obs: dict, key: str) -> torch.Tensor:
        values = []
        for group in self.obs_groups[key]:
            if group not in obs:
                raise KeyError(f"Observation group {group!r} is missing.")
            value = obs[group]
            if value.ndim != 3 or value.shape[1] != self.disc_obs_steps:
                raise ValueError("AMP motion groups must have shape (batch, 10, features).")
            values.append(value)
        return torch.cat(values, dim=-1)

    def get_disc_obs(self, obs: dict) -> torch.Tensor:
        """Read full policy motion windows from configured observation groups."""
        return self._get_grouped_obs(obs, "discriminator")

    def get_disc_demo_obs(self, obs: dict) -> torch.Tensor:
        """Read full expert motion windows from configured observation groups."""
        return self._get_grouped_obs(obs, "discriminator_demonstration")

    @staticmethod
    def window_masks(pd_history: torch.Tensor) -> torch.Tensor:
        """Mark an arm controlled if any frame in its window was controlled."""
        if pd_history.ndim != 3 or pd_history.shape[-1] != 2:
            raise ValueError("Arm takeover history must have shape (batch, steps, 2).")
        return pd_history.bool().any(dim=1)

    def route_ids(self, window_masks: torch.Tensor) -> torch.Tensor:
        """Map left and right takeover flags to discriminator routes.

        The fixed-fullbody baseline always returns the ``none`` route so every sample
        is scored by the single full-body discriminator.
        """
        if window_masks.ndim != 2 or window_masks.shape[-1] != 2:
            raise ValueError("Window takeover masks must have shape (batch, 2).")
        ids = window_masks[:, 0].long() + 2 * window_masks[:, 1].long()
        if self.force_fullbody:
            return torch.zeros_like(ids)
        return ids

    def select_features(self, motion: torch.Tensor, route: int) -> torch.Tensor:
        """Project each frame using the task-configured columns for this route."""
        if motion.ndim != 3 or motion.shape[1:] != (self.disc_obs_steps, self.full_obs_dim):
            raise ValueError("Motion shape does not match the configured history and full feature width.")
        if route not in range(len(self.names)):
            raise ValueError("Invalid discriminator route.")
        return motion.index_select(-1, getattr(self, "columns_" + self.names[route]))

    def update_normalization(self, policy: torch.Tensor, expert: torch.Tensor, routes: torch.Tensor) -> None:
        """Update each selected normalizer once from raw policy and expert windows."""
        for route, name in enumerate(self.names):
            indices = routes == route
            if indices.any():
                disc = self.discriminators[name]
                disc.update_normalization(self.select_features(policy[indices], route).detach())
                disc.update_normalization(self.select_features(expert[indices], route).detach())

    def style_reward(
        self, motion: torch.Tensor, route_ids: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate each full motion window using its selected discriminator."""
        rewards = motion.new_empty((motion.shape[0],))
        scores = motion.new_empty((motion.shape[0],))
        for route, name in enumerate(self.names):
            indices = (route_ids == route).nonzero(as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            discriminator = self.discriminators[name]
            reward, score = discriminator.predict_style_reward(self.select_features(motion[indices], route), dt)
            rewards[indices] = reward
            scores[indices] = score
        return rewards, scores

    def discriminator_loss(
        self,
        policy_motion: torch.Tensor,
        expert_motion: torch.Tensor,
        route_ids: torch.Tensor,
        grad_penalty_scale: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sum route losses and report per-route sample-weighted sums for logging.

        ``metrics[name]`` stacks (samples, loss sum, penalty sum, policy score sum, expert score sum).
        """
        total = policy_motion.new_zeros(())
        metrics = {name: policy_motion.new_zeros(5) for name in self.names}
        for route, name in enumerate(self.names):
            indices = (route_ids == route).nonzero(as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            discriminator = self.discriminators[name]
            policy = discriminator.normalize_disc_obs(self.select_features(policy_motion[indices], route)).flatten(1)
            expert = discriminator.normalize_disc_obs(self.select_features(expert_motion[indices], route)).flatten(1)
            policy_score = discriminator(policy)
            expert_score = discriminator(expert)
            if discriminator.loss_type == LossType.GAN:
                classification = 0.5 * (
                    nn.functional.binary_cross_entropy_with_logits(policy_score, torch.zeros_like(policy_score))
                    + nn.functional.binary_cross_entropy_with_logits(expert_score, torch.ones_like(expert_score))
                )
            elif discriminator.loss_type == LossType.LSGAN:
                classification = 0.5 * (
                    nn.functional.mse_loss(policy_score, -torch.ones_like(policy_score))
                    + nn.functional.mse_loss(expert_score, torch.ones_like(expert_score))
                )
            else:
                classification = policy_score.mean() - expert_score.mean()
            penalty = discriminator.compute_grad_penalty(expert, grad_penalty_scale)
            total = total + classification + penalty
            count = float(indices.numel())
            metrics[name] = torch.stack((
                classification.new_tensor(count),
                classification.detach() * count,
                penalty.detach() * count,
                policy_score.detach().sum(),
                expert_score.detach().sum(),
            ))
        return total, metrics
