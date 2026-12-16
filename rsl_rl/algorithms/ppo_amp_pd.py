# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from itertools import chain
from tensordict import TensorDict
from torch.distributions import Normal
from typing import Any

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.algorithms.ppo_amp import PPOAMP
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.modules import GaussianDistribution
from rsl_rl.modules.amp import resolve_amp_config
from rsl_rl.modules.amp_pd import AMPDiscriminatorBank
from rsl_rl.storage import CircularBuffer, LabeledCircularBuffer, RolloutStorage
from rsl_rl.utils import reduce_gradients_in_buckets


class PPOAMPPD(PPO):
    """Pi Plus AMP variant with takeover-masked PPO and four discriminator routes."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        amp_cfg: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the isolated PD training components."""
        if amp_cfg is None:
            raise ValueError("PPOAMP_PD requires amp_cfg.")
        if actor.is_recurrent or critic.is_recurrent:
            raise ValueError("PPOAMP_PD currently supports feedforward models only.")
        if not isinstance(actor.distribution, GaussianDistribution) or len(storage.actions_shape) != 1:
            raise ValueError("PPOAMP_PD requires a vector-valued Gaussian actor.")
        if "arm_pd_mask" not in storage.observations:
            raise ValueError("Rollout observations must contain arm_pd_mask.")
        if amp_cfg["disc_obs_buffer_size"] < storage.num_transitions_per_env:
            raise ValueError("AMP buffer must hold a complete rollout.")
        super().__init__(actor, critic, storage, **kwargs)
        self.amp_cfg = copy.deepcopy(amp_cfg)
        self.num_actions = storage.actions_shape[0]
        groups = amp_cfg.get("action_mask_indices")
        if not isinstance(groups, dict) or set(groups) != {"left", "right"}:
            raise ValueError("Configure action_mask_indices with left and right action columns.")
        columns = tuple(groups["left"]) + tuple(groups["right"])
        if (
            not columns
            or len(set(columns)) != len(columns)
            or any(type(i) is not int or not 0 <= i < self.num_actions for i in columns)
        ):
            raise ValueError("Action mask columns must be unique, disjoint and inside the action vector.")
        if not groups["left"] or not groups["right"]:
            raise ValueError("Both action mask groups must contain at least one joint.")
        self.action_mask_indices = tuple(
            torch.tensor(groups[name], dtype=torch.long, device=self.device) for name in ("left", "right")
        )
        from rsl_rl.modules.amp import LossType

        self.loss_type = LossType[amp_cfg["loss_type"]]
        self._reward_statistics = []
        disc_cfg = amp_cfg.get("amp_discriminator", {})
        self.amp_discriminator = AMPDiscriminatorBank(
            disc_obs_steps=amp_cfg["disc_obs_steps"],
            full_obs_dim=amp_cfg["disc_obs_dim"],
            routes=amp_cfg["discriminator_routes"],
            loss_type=self.loss_type,
            style_reward_scale=disc_cfg.get("style_reward_scale", 1.0),
            task_style_lerp=disc_cfg.get("task_style_lerp", 0.0),
            device=self.device,
            obs_groups=amp_cfg["obs_groups"],
        ).to(self.device)
        self._route_reward_totals = torch.zeros(len(self.amp_discriminator.names), 3, device=self.device)
        for component, decay in (("disc_trunk", 1e-3), ("disc_linear", 1e-1)):
            self.optimizer.add_param_group({
                "params": list(
                    chain.from_iterable(
                        getattr(d, component).parameters() for d in self.amp_discriminator.discriminators.values()
                    )
                ),
                "weight_decay": amp_cfg.get(component + "_weight_decay", decay),
                "lr": self.learning_rate,
            })
        self.policy_obs_buffer = LabeledCircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)
        self.expert_obs_buffer = CircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPOAMPPD:
        """Construct the PD algorithm without mutating caller configuration."""
        cfg = copy.deepcopy(cfg)
        cfg["algorithm"] = resolve_amp_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"]["amp_cfg"]["obs_groups"] = copy.deepcopy(cfg["obs_groups"])
        return PPOAMP.construct_algorithm(obs, env, cfg, device)

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Snapshot the sampling distribution and protect stored actions from environment writes."""
        self._get_pd_history(obs, torch.zeros(obs.batch_size[0], device=self.device))
        actions = super().act(obs)
        self.transition.actions = actions.clone()
        self.transition.distribution_params = tuple(p.clone() for p in self.transition.distribution_params)
        self.transition.observations = obs.clone()
        return actions

    def _get_pd_history(self, obs: TensorDict, dones: torch.Tensor, extras: dict | None = None) -> torch.Tensor:
        if "arm_pd_mask" not in obs:
            raise KeyError("PPOAMP_PD requires arm_pd_mask in observations.")
        history = obs["arm_pd_mask"].bool()
        if history.ndim != 3 or history.shape[1:] != (self.amp_cfg["disc_obs_steps"], 2):
            raise ValueError("arm_pd_mask must match the configured history length and two arms.")
        if dones.bool().any() and extras is not None and extras.get("final_obs") is not None:
            final_obs = extras["final_obs"]
            if "arm_pd_mask" not in final_obs:
                raise KeyError("Terminal final_obs must include arm_pd_mask.")
            final_mask = final_obs["arm_pd_mask"].to(history.device).bool()
            done = dones.to(history.device).bool().reshape(-1)
            history = torch.where(done[:, None, None], final_mask, history)
        return history

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Record executed takeover labels and terminal motion before computing mixed rewards."""
        policy_obs = self.amp_discriminator.get_disc_obs(obs)
        expert_obs = self.amp_discriminator.get_disc_demo_obs(obs)
        done_mask = dones.to(policy_obs.device).bool().reshape(-1, 1, 1)
        if dones.bool().any():
            terminal = extras.get("final_obs")
            if terminal is None:
                raise KeyError("PPOAMP_PD requires final_obs on terminal steps.")
            final_policy = self.amp_discriminator.get_disc_obs(terminal)
            policy_obs = torch.where(done_mask, final_policy, policy_obs)
        pd_history = self._get_pd_history(obs, dones, extras)
        window_mask = self.amp_discriminator.window_masks(pd_history)
        route_ids = self.amp_discriminator.route_ids(window_mask)
        with torch.no_grad():
            style_rewards, self.disc_score = self.amp_discriminator.style_reward(
                policy_obs, route_ids, dt=self.amp_cfg["step_dt"], window_masks=window_mask
            )
        stand_mask = extras.get("amp_stand_mask")
        if stand_mask is not None:
            stand = stand_mask.to(device=style_rewards.device, dtype=torch.bool).reshape(-1)
            style_rewards = torch.where(stand, torch.zeros_like(style_rewards), style_rewards)
        self.style_rewards = style_rewards
        lerp = self.amp_cfg["amp_discriminator"].get("task_style_lerp", 0.0)
        self.rewards_lerp = lerp * rewards + (1 - lerp) * style_rewards
        self.amp_discriminator.update_normalization(policy_obs, expert_obs, route_ids)
        self.policy_obs_buffer.append(policy_obs.detach(), pd_history.detach())
        self.expert_obs_buffer.append(expert_obs.detach())
        keep = self._action_keep(pd_history[:, -1])
        old_mean, old_std = self.transition.distribution_params
        old_log_prob = Normal(old_mean, old_std).log_prob(self.transition.actions)
        self.transition.actions_log_prob = (old_log_prob * keep).sum(-1).detach()
        self.transition.observations["arm_pd_mask"] = pd_history.detach()
        self._reward_statistics.append(
            torch.stack((rewards.mean(), style_rewards.mean(), self.rewards_lerp.mean())).detach()
        )
        one_hot = nn.functional.one_hot(route_ids, len(self.amp_discriminator.names)).to(style_rewards.dtype)
        self._route_reward_totals += torch.stack(
            (one_hot.sum(0), one_hot.T @ style_rewards.detach(), one_hot.T @ self.disc_score.detach()), dim=-1
        )
        super().process_env_step(obs, self.rewards_lerp, dones, extras)

    def _action_keep(self, step_mask: torch.Tensor) -> torch.Tensor:
        if step_mask.ndim != 2 or step_mask.shape[-1] != 2:
            raise ValueError("Per-step arm takeover mask must have shape (batch, 2).")
        keep = torch.ones((step_mask.shape[0], self.num_actions), dtype=torch.float32, device=step_mask.device)
        left, right = (indices.to(step_mask.device) for indices in self.action_mask_indices)
        keep[:, left] *= (~step_mask[:, 0].bool()).unsqueeze(-1)
        keep[:, right] *= (~step_mask[:, 1].bool()).unsqueeze(-1)
        return keep

    def policy_terms(
        self, batch: RolloutStorage.Batch, original_batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute masked Gaussian probabilities, entropy and original-sample KL."""
        mean, std = self.actor.output_distribution_params
        distribution = Normal(mean, std)
        keep = self._action_keep(batch.observations["arm_pd_mask"][:, -1]).to(mean.dtype)
        log_prob = (distribution.log_prob(batch.actions) * keep).sum(-1)
        entropy = (distribution.entropy() * keep).sum(-1)[:original_batch_size]
        with torch.no_grad():
            old_mean, old_std = batch.old_distribution_params
            kl = (
                torch.distributions.kl_divergence(
                    Normal(old_mean, old_std), Normal(mean[:original_batch_size], std[:original_batch_size])
                )
                * keep[:original_batch_size]
            ).sum(-1)
        return log_prob, entropy, kl

    def update(self) -> dict[str, float]:
        """Train from the current rollout and independently sampled discriminator windows."""
        count = self.storage.num_transitions_per_env * self.storage.num_envs
        policy_generator = self.policy_obs_buffer.mini_batch_generator(
            count, self.num_mini_batches, self.num_learning_epochs
        )
        expert_generator = self.expert_obs_buffer.mini_batch_generator(
            self.storage.num_transitions_per_env, self.num_mini_batches, self.num_learning_epochs
        )
        self._disc_batch_iter = zip(policy_generator, expert_generator, strict=True)
        self._disc_totals = torch.zeros(len(self.amp_discriminator.names), 5, device=self.device)
        metrics = self._update_policy()
        metrics.update(self._discriminator_metrics())
        if self._reward_statistics:
            for key, value in zip(
                ("task_reward", "style_reward", "mixed_reward"), torch.stack(self._reward_statistics).mean(0).tolist()
            ):
                metrics["amp/" + key] = value
            self._reward_statistics.clear()
        return metrics

    def _discriminator_metrics(self) -> dict[str, float]:
        """Summarize sample-weighted discriminator and collection statistics overall and per route."""
        metrics: dict[str, float] = {}
        disc = self._disc_totals
        overall = disc.sum(0)
        samples = overall[0].clamp(min=1.0)
        metrics["amp/adversarial_loss"] = (overall[1] / samples).item()
        metrics["amp/expert_grad_penalty"] = (overall[2] / samples).item()
        metrics["amp/policy_score"] = (overall[3] / samples).item()
        metrics["amp/expert_score"] = (overall[4] / samples).item()
        rollout = self._route_reward_totals
        rollout_samples = rollout[:, 0].sum().clamp(min=1.0)
        for route, name in enumerate(self.amp_discriminator.names):
            count = disc[route, 0]
            if count > 0:
                metrics[f"amp_{name}/adversarial_loss"] = (disc[route, 1] / count).item()
                metrics[f"amp_{name}/expert_grad_penalty"] = (disc[route, 2] / count).item()
                metrics[f"amp_{name}/policy_score"] = (disc[route, 3] / count).item()
                metrics[f"amp_{name}/expert_score"] = (disc[route, 4] / count).item()
            steps = rollout[route, 0]
            metrics[f"amp_{name}/fraction"] = (steps / rollout_samples).item()
            if steps > 0:
                metrics[f"amp_{name}/style_reward"] = (rollout[route, 1] / steps).item()
                metrics[f"amp_{name}/rollout_score"] = (rollout[route, 2] / steps).item()
        self._route_reward_totals.zero_()
        return metrics

    def auxiliary_loss(self) -> torch.Tensor:
        """Sum per-route discriminator losses using paired feature projections."""
        (policy_obs, policy_labels), expert_obs = next(self._disc_batch_iter)
        policy_masks = self.amp_discriminator.window_masks(policy_labels)
        route_ids = self.amp_discriminator.route_ids(policy_masks)
        loss, metrics = self.amp_discriminator.discriminator_loss(
            policy_obs,
            expert_obs,
            route_ids,
            self.amp_cfg["grad_penalty_scale"],
            window_masks=policy_masks,
        )
        self._disc_totals += torch.stack([metrics[name] for name in self.amp_discriminator.names])
        return loss

    def train_mode(self) -> None:
        """Enable training for policy, value and discriminator modules."""
        super().train_mode()
        self.amp_discriminator.train()

    def eval_mode(self) -> None:
        """Enable evaluation for policy, value and discriminator modules."""
        super().eval_mode()
        self.amp_discriminator.eval()

    def save(self) -> dict:
        """Save policy and all discriminator parameters with optimizer state."""
        state = super().save()
        state["amp_pd_discriminators_state_dict"] = self.amp_discriminator.state_dict()
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Resume PD checkpoints or initialize the full-body route from legacy AMP."""
        legacy = "amp_pd_discriminators_state_dict" not in loaded_dict
        if legacy and load_cfg is None:
            load_cfg = dict(actor=True, critic=True, optimizer=False, iteration=False, amp=True)
        if legacy and load_cfg.get("optimizer", False):
            raise ValueError(
                "Legacy AMP optimizer cannot resume a four-discriminator optimizer; disable optimizer loading."
            )
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("amp", False):
            if legacy:
                self.amp_discriminator.discriminators["none"].load_state_dict(
                    loaded_dict["amp_discriminator_state_dict"], strict=strict
                )
            else:
                self.amp_discriminator.load_state_dict(loaded_dict["amp_pd_discriminators_state_dict"], strict=strict)
        return load_iteration

    def broadcast_parameters(self) -> None:
        """Broadcast policy and discriminator state across workers."""
        super().broadcast_parameters()
        state = [self.amp_discriminator.state_dict()]
        torch.distributed.broadcast_object_list(state, src=0)
        self.amp_discriminator.load_state_dict(state[0])

    def reduce_parameters(self) -> None:
        """Reduce gradients for policy, value and discriminator parameters."""
        parameters = chain(self.actor.parameters(), self.critic.parameters(), self.amp_discriminator.parameters())
        if self.rnd:
            parameters = chain(parameters, self.rnd.parameters())
        reduce_gradients_in_buckets(parameters, self.gpu_world_size, self.grad_reduce_bucket_mb)

    def _update_policy(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_rnd_loss = 0 if self.rnd else None
        mean_symmetry_loss = 0 if self.symmetry else None

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            with torch.amp.autocast(
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                actions_log_prob, entropy, kl = self.policy_terms(batch, original_batch_size)
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        self.process_policy_kl(kl)

                ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))
                surrogate = -batch.advantages.squeeze(-1) * ratio
                surrogate_clipped = -batch.advantages.squeeze(-1) * torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                auxiliary_loss = self.auxiliary_loss()
                if auxiliary_loss is not None:
                    loss = loss + auxiliary_loss

                rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None

                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.after_auxiliary_step()
            if self.rnd:
                self.rnd.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        self.storage.clear()

        return loss_dict

    def process_policy_kl(self, kl: torch.Tensor) -> None:
        """Apply the standard adaptive learning-rate rule to per-sample KL."""
        kl_mean = kl.mean()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size
        if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate


PPOAMP_PD = PPOAMPPD
