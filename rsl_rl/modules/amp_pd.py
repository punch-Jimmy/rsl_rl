# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.amp import AMPDiscriminator, LossType
from rsl_rl.modules.normalization import EmpiricalNormalization


class AMPDiscriminatorBank(nn.Module):
    """AMP discriminators selected by arm takeover history.

    Supports the four control-authority routes, a single ``none`` route that scores every
    sample, or a single ``masked`` route. The fixed-fullbody and legs-only baselines both
    use ``none``; which body features it sees is set by ``input_indices``. The masked route
    keeps one network: motion features are normalized, taken-over arm columns are then set
    to zero, and the two takeover flags are appended without normalization.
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
            self.feature_mask = False
        elif route_keys == {"none"}:
            self.names = ("none",)
            self.force_fullbody = True
            self.feature_mask = False
        elif route_keys == {"masked"}:
            self.names = ("masked",)
            self.force_fullbody = True
            self.feature_mask = True
        else:
            raise ValueError(
                "Configure none/left/right/both, only none, or only masked for one network that shields taken-over features."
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
            extra_dims = 0
            if name == "masked":
                self._configure_feature_mask(cfg, columns, device)
                extra_dims = 2
            self.register_buffer("columns_" + name, torch.tensor(columns, device=device), persistent=False)
            self.discriminators[name] = AMPDiscriminator(
                disc_obs_dim=len(columns) + extra_dims,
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

    def _configure_feature_mask(self, cfg: dict, columns: tuple[int, ...], device: str) -> None:
        """Map taken-over arms onto columns of the single normalized motion vector."""
        groups = cfg.get("mask_features")
        if not isinstance(groups, dict) or set(groups) != {"left", "right"}:
            raise ValueError("The masked route requires mask_features for left and right.")
        index_of = {column: position for position, column in enumerate(columns)}
        positions = []
        for arm in ("left", "right"):
            selected = tuple(groups[arm])
            if (
                not selected
                or len(set(selected)) != len(selected)
                or any(column not in index_of for column in selected)
            ):
                raise ValueError(f"Invalid mask_features for {arm}.")
            positions.append(torch.tensor([index_of[column] for column in selected], device=device))
        if set(positions[0].tolist()) & set(positions[1].tolist()):
            raise ValueError("Left and right mask columns must be disjoint.")
        self.motion_dim = len(columns)
        self.motion_normalizer = EmpiricalNormalization(shape=self.motion_dim, until=100000000.0).to(device)
        self.register_buffer("mask_left", positions[0], persistent=False)
        self.register_buffer("mask_right", positions[1], persistent=False)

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

        A single-route baseline always returns route 0, so every sample uses that
        discriminator. Its columns may be the full body, the legs only, or the masked input.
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

    def prepare_masked(self, motion: torch.Tensor, window_masks: torch.Tensor) -> torch.Tensor:
        """Normalize all motion columns, zero taken-over arms, then append the takeover flags.

        The shield value is zero after per-feature normalization. The two flags stay raw 0/1
        and are repeated on every history frame. Policy and expert must use the same mask.
        """
        if not self.feature_mask:
            raise RuntimeError("Feature shielding is only available for the masked route.")
        if window_masks is None or window_masks.shape != (motion.shape[0], 2):
            raise ValueError("Window masks must have shape (batch, 2).")
        features = self.select_features(motion, 0)
        normed = torch.clamp(self.motion_normalizer(features.reshape(-1, self.motion_dim)), -10.0, 10.0)
        normed = normed.view_as(features)
        scale = torch.ones(motion.shape[0], self.motion_dim, device=motion.device, dtype=motion.dtype)
        for arm, positions in enumerate((self.mask_left, self.mask_right)):
            active = window_masks[:, arm].bool().unsqueeze(1)
            arm_scale = torch.ones(self.motion_dim, device=motion.device, dtype=motion.dtype)
            arm_scale[positions] = 0
            scale = torch.where(active, scale * arm_scale.unsqueeze(0), scale)
        flags = window_masks.to(dtype=motion.dtype).unsqueeze(1).expand(-1, self.disc_obs_steps, -1)
        return torch.cat((normed * scale.unsqueeze(1), flags), dim=-1)

    def update_normalization(self, policy: torch.Tensor, expert: torch.Tensor, routes: torch.Tensor) -> None:
        """Update each selected normalizer once from raw policy and expert windows.

        The masked route updates one normalizer from the unshielded motion columns, so
        takeover zeros do not enter the feature statistics.
        """
        if self.feature_mask:
            self.motion_normalizer.update(self.select_features(policy, 0).detach().reshape(-1, self.motion_dim))
            self.motion_normalizer.update(self.select_features(expert, 0).detach().reshape(-1, self.motion_dim))
            return
        for route, name in enumerate(self.names):
            indices = routes == route
            if indices.any():
                disc = self.discriminators[name]
                disc.update_normalization(self.select_features(policy[indices], route).detach())
                disc.update_normalization(self.select_features(expert[indices], route).detach())

    def style_reward(
        self,
        motion: torch.Tensor,
        route_ids: torch.Tensor,
        dt: float,
        window_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate each full motion window using its selected discriminator."""
        if self.feature_mask:
            prepared = self.prepare_masked(motion, window_masks)
            return self.discriminators["masked"].predict_style_reward(prepared, dt, skip_normalization=True)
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

    def _classification_loss(
        self, discriminator: AMPDiscriminator, policy: torch.Tensor, expert: torch.Tensor, grad_penalty_scale: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score one already-normalized batch and return classification, penalty and scores."""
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
        return classification, penalty, policy_score, expert_score

    def discriminator_loss(
        self,
        policy_motion: torch.Tensor,
        expert_motion: torch.Tensor,
        route_ids: torch.Tensor,
        grad_penalty_scale: float,
        window_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sum route losses and report per-route sample-weighted sums for logging.

        ``metrics[name]`` stacks (samples, loss sum, penalty sum, policy score sum, expert score sum).
        The masked route applies the policy window mask to both the policy and expert windows.
        """
        total = policy_motion.new_zeros(())
        metrics = {name: policy_motion.new_zeros(5) for name in self.names}
        batches = []
        if self.feature_mask:
            discriminator = self.discriminators["masked"]
            batches.append((
                "masked",
                float(policy_motion.shape[0]),
                self.prepare_masked(policy_motion, window_masks).flatten(1),
                self.prepare_masked(expert_motion, window_masks).flatten(1),
                discriminator,
            ))
        else:
            for route, name in enumerate(self.names):
                indices = (route_ids == route).nonzero(as_tuple=False).flatten()
                if indices.numel() == 0:
                    continue
                discriminator = self.discriminators[name]
                batches.append((
                    name,
                    float(indices.numel()),
                    discriminator.normalize_disc_obs(self.select_features(policy_motion[indices], route)).flatten(1),
                    discriminator.normalize_disc_obs(self.select_features(expert_motion[indices], route)).flatten(1),
                    discriminator,
                ))
        for name, count, policy, expert, discriminator in batches:
            classification, penalty, policy_score, expert_score = self._classification_loss(
                discriminator, policy, expert, grad_penalty_scale
            )
            total = total + classification + penalty
            metrics[name] = torch.stack((
                classification.new_tensor(count),
                classification.detach() * count,
                penalty.detach() * count,
                policy_score.detach().sum(),
                expert_score.detach().sum(),
            ))
        return total, metrics
