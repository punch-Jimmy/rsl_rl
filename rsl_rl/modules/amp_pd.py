# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.amp import AMPDiscriminator, LossType
from rsl_rl.modules.normalization import EmpiricalNormalization


def takeover_group_names(groups: dict) -> tuple[str, ...]:
    """Return ordered takeover group names from a non-empty mapping."""
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Takeover groups must be a non-empty mapping.")
    names = tuple(groups)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Takeover group names must be non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("Takeover group names must be unique.")
    return names


class AMPDiscriminatorBank(nn.Module):
    """单网络掩码判别器。

    运动特征先归一化，再把窗口内被接管部位的列置 0，最后附加不归一化的接管标记。
    接管部位由 mask_features 的键和顺序决定。策略样本和专家样本使用同一个窗口接管标记。
    """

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
        """只接受 masked 这一条判别器配置。"""
        super().__init__()
        if set(routes) != {"masked"}:
            raise ValueError("正式版只支持 masked 单网络掩码判别器。")
        cfg = routes["masked"]
        columns = tuple(cfg["input_indices"])
        if (
            not columns
            or len(set(columns)) != len(columns)
            or any(not isinstance(c, int) or not 0 <= c < full_obs_dim for c in columns)
        ):
            raise ValueError("Invalid input_indices for the masked discriminator.")
        self.full_obs_dim = full_obs_dim
        self.disc_obs_steps = disc_obs_steps
        self.obs_groups = obs_groups
        self._configure_feature_mask(cfg, columns, device)
        self.register_buffer("columns_masked", torch.tensor(columns, device=device), persistent=False)
        # 保留 discriminators.masked 这个检查点键名。接管组数量变化后，旧检查点的输入宽度不再匹配。
        self.discriminators = nn.ModuleDict({
            "masked": AMPDiscriminator(
                disc_obs_dim=len(columns) + self.num_groups,
                disc_obs_steps=disc_obs_steps,
                obs_groups={},
                loss_type=loss_type,
                hidden_dims=cfg["hidden_dims"],
                activation=cfg["activation"],
                style_reward_scale=style_reward_scale,
                task_style_lerp=task_style_lerp,
                device=device,
            )
        })

    @property
    def discriminator(self) -> AMPDiscriminator:
        """唯一的掩码判别器网络。"""
        return self.discriminators["masked"]

    def _configure_feature_mask(self, cfg: dict, columns: tuple[int, ...], device: str) -> None:
        """把各接管部位映射到归一化运动向量中的列。"""
        groups = cfg.get("mask_features")
        self.group_names = takeover_group_names(groups)
        self.num_groups = len(self.group_names)
        index_of = {column: position for position, column in enumerate(columns)}
        positions = []
        occupied: set[int] = set()
        for name in self.group_names:
            selected = tuple(groups[name])
            if (
                not selected
                or len(set(selected)) != len(selected)
                or any(column not in index_of for column in selected)
            ):
                raise ValueError(f"Invalid mask_features for {name}.")
            mapped = [index_of[column] for column in selected]
            if occupied & set(mapped):
                raise ValueError("Takeover mask columns must be disjoint.")
            occupied.update(mapped)
            positions.append(torch.tensor(mapped, device=device))
        self.motion_dim = len(columns)
        self.motion_normalizer = EmpiricalNormalization(shape=self.motion_dim, until=100000000.0).to(device)
        self.mask_positions = tuple(positions)

    def _get_grouped_obs(self, obs: dict, key: str) -> torch.Tensor:
        values = []
        for group in self.obs_groups[key]:
            if group not in obs:
                raise KeyError(f"Observation group {group!r} is missing.")
            value = obs[group]
            if value.ndim != 3 or value.shape[1] != self.disc_obs_steps:
                raise ValueError("AMP motion groups must have shape (batch, steps, features).")
            values.append(value)
        return torch.cat(values, dim=-1)

    def get_disc_obs(self, obs: dict) -> torch.Tensor:
        """读取策略运动窗口。"""
        return self._get_grouped_obs(obs, "discriminator")

    def get_disc_demo_obs(self, obs: dict) -> torch.Tensor:
        """读取专家运动窗口。"""
        return self._get_grouped_obs(obs, "discriminator_demonstration")

    def window_masks(self, pd_history: torch.Tensor) -> torch.Tensor:
        """窗口内任意一帧被接管，就把对应部位记为接管。"""
        if pd_history.ndim != 3 or pd_history.shape[-1] != self.num_groups:
            raise ValueError(f"Takeover history must have shape (batch, steps, {self.num_groups}).")
        return pd_history.bool().any(dim=1)

    def select_features(self, motion: torch.Tensor) -> torch.Tensor:
        """取出判别器使用的运动特征列。"""
        if motion.ndim != 3 or motion.shape[1:] != (self.disc_obs_steps, self.full_obs_dim):
            raise ValueError("Motion shape does not match the configured history and full feature width.")
        return motion.index_select(-1, self.columns_masked)

    def prepare_masked(self, motion: torch.Tensor, window_masks: torch.Tensor) -> torch.Tensor:
        """归一化运动特征，屏蔽被接管部位，再附加接管标记。

        屏蔽值是归一化之后的 0。标记保持原始 0/1，并在每一帧历史上重复。
        """
        if window_masks is None or window_masks.shape != (motion.shape[0], self.num_groups):
            raise ValueError(f"Window masks must have shape (batch, {self.num_groups}).")
        features = self.select_features(motion)
        normed = torch.clamp(self.motion_normalizer(features.reshape(-1, self.motion_dim)), -10.0, 10.0)
        normed = normed.view_as(features)
        scale = torch.ones(motion.shape[0], self.motion_dim, device=motion.device, dtype=motion.dtype)
        for index, positions in enumerate(self.mask_positions):
            active = window_masks[:, index].bool().unsqueeze(1)
            group_scale = torch.ones(self.motion_dim, device=motion.device, dtype=motion.dtype)
            group_scale[positions] = 0
            scale = torch.where(active, scale * group_scale.unsqueeze(0), scale)
        flags = window_masks.to(dtype=motion.dtype).unsqueeze(1).expand(-1, self.disc_obs_steps, -1)
        return torch.cat((normed * scale.unsqueeze(1), flags), dim=-1)

    def update_normalization(self, policy: torch.Tensor, expert: torch.Tensor) -> None:
        """用未屏蔽的策略和专家运动特征更新统计量，避免接管产生的 0 进入归一化。"""
        self.motion_normalizer.update(self.select_features(policy).detach().reshape(-1, self.motion_dim))
        self.motion_normalizer.update(self.select_features(expert).detach().reshape(-1, self.motion_dim))

    def style_reward(
        self, motion: torch.Tensor, window_masks: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """用掩码后的运动窗口计算风格奖励。"""
        prepared = self.prepare_masked(motion, window_masks)
        return self.discriminator.predict_style_reward(prepared, dt, skip_normalization=True)

    def discriminator_loss(
        self,
        policy_motion: torch.Tensor,
        expert_motion: torch.Tensor,
        window_masks: torch.Tensor,
        grad_penalty_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算掩码判别器损失。

        返回的 metrics 依次是样本数、分类损失之和、梯度惩罚之和、策略分数之和、专家分数之和。
        专家窗口使用与策略窗口相同的接管标记。
        """
        discriminator = self.discriminator
        policy = self.prepare_masked(policy_motion, window_masks).flatten(1)
        expert = self.prepare_masked(expert_motion, window_masks).flatten(1)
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
        count = float(policy_motion.shape[0])
        metrics = torch.stack((
            classification.new_tensor(count),
            classification.detach() * count,
            penalty.detach() * count,
            policy_score.detach().sum(),
            expert_score.detach().sum(),
        ))
        return classification + penalty, metrics
