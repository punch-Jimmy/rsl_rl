# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ruff: file-ignore[missing-trailing-period, missing-terminal-punctuation, ambiguous-unicode-character-docstring]
"""验证 AMP 在当前 PPO 接口下的更新、终止观测和检查点恢复。"""

import copy
import torch
from tensordict import TensorDict

import pytest

from rsl_rl.algorithms import PPOAMP
from rsl_rl.modules.amp import AMPDiscriminator, LossType
from rsl_rl.storage import RolloutStorage
from tests.algorithms.test_ppo import _make_actor, _make_critic


def build_amp() -> tuple[PPOAMP, TensorDict]:
    """创建小规模 CPU 算法实例，不依赖仿真或真实动作文件。"""
    obs = TensorDict(
        {"policy": torch.randn(4, 8), "disc": torch.randn(4, 2, 3), "demo": torch.randn(4, 2, 3)}, batch_size=[4]
    )
    groups = {
        "actor": ["policy"],
        "critic": ["policy"],
        "discriminator": ["disc"],
        "discriminator_demonstration": ["demo"],
    }
    amp_cfg = dict(
        disc_obs_buffer_size=4,
        loss_type="LSGAN",
        disc_obs_dim=3,
        disc_obs_steps=2,
        obs_groups=groups,
        disc_trunk_weight_decay=1e-3,
        disc_linear_weight_decay=1e-1,
        disc_learning_rate=1e-3,
        grad_penalty_scale=10.0,
        step_dt=0.02,
        amp_discriminator=dict(hidden_dims=[16], task_style_lerp=0.8),
    )
    alg = PPOAMP(
        _make_actor(obs, groups),
        _make_critic(obs, groups),
        RolloutStorage("rl", 4, 2, obs, [4]),
        amp_cfg=amp_cfg,
        num_learning_epochs=1,
        num_mini_batches=2,
    )
    return alg, obs


def test_amp_update_and_checkpoint() -> None:
    """验证 PPO 与判别器均更新，归一化及优化器能随检查点恢复。"""
    alg, obs = build_amp()
    before = copy.deepcopy(alg.amp_discriminator.state_dict())
    actor_before = copy.deepcopy(alg.actor.state_dict())
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        alg.compute_returns(obs)
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(v, before[k]) for k, v in alg.amp_discriminator.state_dict().items())
    assert any(not torch.equal(v, actor_before[k]) for k, v in alg.actor.state_dict().items())
    state = copy.deepcopy(alg.save())
    restored, _ = build_amp()
    assert restored.load(state, None, True)
    for k, v in restored.amp_discriminator.state_dict().items():
        torch.testing.assert_close(v, state["amp_discriminator_state_dict"][k])
    decays = {group["weight_decay"] for group in restored.optimizer.param_groups}
    assert decays == {0.0, 1e-3, 1e-1}


def test_stand_mask_removes_style_reward() -> None:
    """静止环境不再得到行走风格奖励，其余环境保持原奖励。"""
    alg, obs = build_amp()
    mask = torch.tensor([True, False, True, False])
    with torch.no_grad():
        alg.act(obs)
        alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        alg.act(obs)
        ungated, _ = alg.amp_discriminator.predict_style_reward(obs["disc"], alg.amp_cfg["step_dt"])
        alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {"amp_stand_mask": mask})
    torch.testing.assert_close(alg.style_rewards[mask], torch.zeros(2))
    torch.testing.assert_close(alg.style_rewards[~mask], ungated[~mask])
    torch.testing.assert_close(alg.rewards_lerp[mask], torch.full((2,), 0.8))


def test_terminal_observation_repeats_pre_step_frame() -> None:
    """回合结束时用步进前的策略特征顶替重置后的观测。"""
    alg, obs = build_amp()
    dones = torch.tensor([1, 0, 0, 0])
    next_obs = obs.clone()
    next_obs["disc"] = torch.full_like(obs["disc"], 7)
    with torch.no_grad():
        alg.act(obs)
        alg.process_env_step(next_obs, torch.ones(4), dones, {})
    stored = alg.policy_obs_buffer.buffer[:, -1]
    torch.testing.assert_close(stored[0], obs["disc"][0])
    torch.testing.assert_close(stored[1:], next_obs["disc"][1:])


@pytest.mark.parametrize("loss", list(LossType))
def test_discriminator_rewards_and_gradient(loss: LossType) -> None:
    """三类损失均能计算有限奖励与可反向传播的梯度惩罚。"""
    disc = AMPDiscriminator(3, 2, {}, loss_type=loss, hidden_dims=[8])
    x = torch.randn(4, 2, 3)
    reward, score = disc.predict_style_reward(x, 0.02)
    assert reward.shape == score.shape == (4,)
    assert torch.isfinite(reward).all()
    penalty = disc.compute_grad_penalty(x.flatten(1))
    penalty.backward()
    assert torch.isfinite(penalty)


def test_amp_factory_and_invalid_shapes() -> None:
    """标准工厂保留调用者配置，并拒绝策略与专家的历史维度不一致。"""
    from types import SimpleNamespace

    from rsl_rl.modules.amp import resolve_amp_config

    alg, obs = build_amp()
    groups = alg.amp_cfg["obs_groups"]
    cfg = dict(
        algorithm=dict(
            class_name="rsl_rl.algorithms.ppo_amp:PPOAMP",
            amp_cfg=alg.amp_cfg,
            num_learning_epochs=1,
            num_mini_batches=2,
        ),
        actor=dict(
            class_name="MLPModel",
            hidden_dims=[8],
            activation="elu",
            distribution_cfg=dict(class_name="GaussianDistribution", init_std=1.0, std_type="scalar"),
        ),
        critic=dict(class_name="MLPModel", hidden_dims=[8], activation="elu"),
        obs_groups=groups,
        multi_gpu=None,
        num_steps_per_env=2,
    )
    env = SimpleNamespace(num_envs=4, num_actions=4, unwrapped=SimpleNamespace(step_dt=0.02))
    before = copy.deepcopy(cfg)
    result = PPOAMP.construct_algorithm(obs, env, cfg, "cpu")
    assert isinstance(result, PPOAMP)
    assert cfg == before
    bad = obs.clone()
    bad["demo"] = torch.randn(4, 3, 3)
    with pytest.raises(ValueError, match="history length"):
        resolve_amp_config(copy.deepcopy(cfg["algorithm"]), bad, groups, env)


def test_amp_history_after_wraparound() -> None:
    """缓冲区回绕后只读取仍有效的历史，采样不使用未写入槽位。"""
    from rsl_rl.storage import CircularBuffer

    buffer = CircularBuffer(2, 2, "cpu")
    for value in range(4):
        buffer.append(torch.full((2, 1), float(value)))
    torch.testing.assert_close(buffer[torch.tensor([99, 0])], torch.tensor([[2.0], [3.0]]))
    batch = next(buffer.mini_batch_generator(2, 1, 1))
    assert set(batch.flatten().tolist()) == {2.0, 3.0}


def test_amp_normalization_uses_raw_rollout_once() -> None:
    """统计原始采样且不随优化轮数重复计数。"""
    alg, obs = build_amp()
    obs["disc"] = torch.full_like(obs["disc"], 8.0)
    obs["demo"] = torch.full_like(obs["demo"], 12.0)
    alg.num_learning_epochs = 3
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        alg.compute_returns(obs)
    normalizer = alg.amp_discriminator.disc_obs_normalizer
    assert normalizer.count.item() == 32
    torch.testing.assert_close(normalizer.mean, torch.full((3,), 10.0))
    before = copy.deepcopy(normalizer.state_dict())
    alg.update()
    for key, value in normalizer.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_amp_gradient_penalty_uses_normalized_expert(monkeypatch: pytest.MonkeyPatch) -> None:
    """梯度惩罚与分类共享输入空间。"""
    alg, obs = build_amp()
    disc = alg.amp_discriminator
    disc.update_normalization(torch.randn(4, 2, 3) * 3 + 7)
    alg._disc_batch_iter = iter([(obs["disc"], obs["demo"])])
    alg._disc_totals = torch.zeros(4)
    alg._disc_updates = 0
    expected = disc.normalize_disc_obs(obs["demo"]).flatten(1)
    original = disc.compute_grad_penalty

    def check_input(data: torch.Tensor, scale: float) -> torch.Tensor:
        torch.testing.assert_close(data, expected)
        return original(data, scale)

    monkeypatch.setattr(disc, "compute_grad_penalty", check_input)
    alg.auxiliary_loss().backward()


def build_pd(num_actions: int = 20, mask_indices: dict | None = None) -> tuple:
    """Build a small four-route CPU fixture."""
    from rsl_rl.algorithms import PPOAMP_PD

    obs = TensorDict(
        {
            "policy": torch.randn(4, 8),
            "disc": torch.randn(4, 10, 54),
            "demo": torch.randn(4, 10, 54),
            "arm_pd_mask": torch.zeros(4, 10, 2),
        },
        [4],
    )
    obs["arm_pd_mask"][1, -1, 0] = 1
    obs["arm_pd_mask"][2, 0, 1] = 1
    obs["arm_pd_mask"][3, 1, 0] = 1
    obs["arm_pd_mask"][3, -1, 1] = 1
    groups = {
        "actor": ["policy"],
        "critic": ["policy"],
        "discriminator": ["disc"],
        "discriminator_demonstration": ["demo"],
    }
    alg = PPOAMP_PD(
        _make_actor(obs, groups, num_actions),
        _make_critic(obs, groups),
        RolloutStorage("rl", 4, 2, obs, [num_actions]),
        amp_cfg=dict(
            action_mask_indices=mask_indices
            if mask_indices is not None
            else dict(left=(1, 5, 9, 13), right=(3, 7, 11, 15)),
            disc_obs_buffer_size=4,
            loss_type="LSGAN",
            disc_obs_dim=54,
            discriminator_routes={
                name: dict(
                    input_indices=tuple(i for i in range(54) if i not in removed), hidden_dims=[8], activation="relu"
                )
                for name, removed in {
                    "none": (),
                    "left": (6, 7, 8, 9, 26, 27, 28, 29, 40, 41, 42),
                    "right": (16, 17, 18, 19, 36, 37, 38, 39, 43, 44, 45),
                    "both": (6, 7, 8, 9, 26, 27, 28, 29, 40, 41, 42, 16, 17, 18, 19, 36, 37, 38, 39, 43, 44, 45),
                }.items()
            },
            disc_obs_steps=10,
            obs_groups=groups,
            grad_penalty_scale=10.0,
            step_dt=0.02,
            amp_discriminator=dict(hidden_dims=[8], task_style_lerp=0.5),
        ),
        num_learning_epochs=1,
        num_mini_batches=1,
    )
    return alg, obs


def test_pd_routes_mask_and_update() -> None:
    """Verify route projection, old probability consistency, learning and checkpoint resume."""
    alg, obs = build_pd()
    bank = alg.amp_discriminator
    routes = bank.route_ids(bank.window_masks(obs["arm_pd_mask"]))
    assert routes.tolist() == [0, 1, 2, 3]
    for route, dim in enumerate([54, 43, 43, 32]):
        assert bank.select_features(obs["disc"][route : route + 1], route).shape == (1, 10, dim)
    keep = alg._action_keep(obs["arm_pd_mask"][:, -1])
    assert keep.sum(-1).tolist() == [20, 16, 20, 16]
    assert keep[1, [1, 5, 9, 13]].sum() == 0
    before = copy.deepcopy(bank.state_dict())
    with torch.no_grad():
        for _ in range(2):
            action = alg.act(obs)
            saved = action.clone()
            action.fill_(999)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
            torch.testing.assert_close(alg.storage.actions[alg.storage.step - 1], saved)
        alg.compute_returns(obs)
    batch = next(alg.storage.mini_batch_generator(1, 1))
    alg.actor(batch.observations, stochastic_output=True)
    log_prob, _, kl = alg.policy_terms(batch, 8)
    torch.testing.assert_close(log_prob, batch.old_actions_log_prob.flatten())
    torch.testing.assert_close(kl, torch.zeros_like(kl))
    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    for key in ("adversarial_loss", "expert_grad_penalty", "policy_score", "expert_score"):
        assert "amp/" + key in losses
    for name in bank.names:
        for key in ("adversarial_loss", "policy_score", "expert_score", "fraction", "style_reward", "rollout_score"):
            assert f"amp_{name}/{key}" in losses
    torch.testing.assert_close(
        torch.tensor(sum(losses[f"amp_{name}/fraction"] for name in bank.names)), torch.tensor(1.0)
    )
    for name in bank.names:
        assert any(
            not torch.equal(value, before[key])
            for key, value in bank.state_dict().items()
            if key.startswith("discriminators." + name + ".disc_trunk")
        )
    restored, _ = build_pd()
    state = copy.deepcopy(alg.save())
    assert restored.load(state, None, True)
    for key, value in bank.state_dict().items():
        torch.testing.assert_close(restored.amp_discriminator.state_dict()[key], value)


def test_pd_fullbody_forces_none_route() -> None:
    """Fixed-fullbody baseline keeps PPO masking but always scores with the none discriminator."""
    from rsl_rl.modules.amp import LossType
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    alg, obs = build_pd()
    routes = {"none": dict(input_indices=tuple(range(54)), hidden_dims=[8], activation="relu")}
    bank = AMPDiscriminatorBank(
        disc_obs_steps=10,
        full_obs_dim=54,
        routes=routes,
        loss_type=LossType.LSGAN,
        style_reward_scale=1.0,
        task_style_lerp=0.5,
        device="cpu",
        obs_groups=alg.amp_cfg["obs_groups"],
    )
    assert bank.names == ("none",)
    assert bank.force_fullbody
    assert bank.route_ids(bank.window_masks(obs["arm_pd_mask"])).tolist() == [0, 0, 0, 0]
    keep = alg._action_keep(obs["arm_pd_mask"][:, -1])
    assert keep.sum(-1).tolist() == [20, 16, 20, 16]
    assert bank.select_features(obs["disc"][:1], 0).shape == (1, 10, 54)


def test_pd_legs_route_drops_both_arms() -> None:
    """Legs-only baseline scores every takeover state with the 32 leg features."""
    from rsl_rl.modules.amp import LossType
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    excluded = (6, 7, 8, 9, 26, 27, 28, 29, 40, 41, 42, 16, 17, 18, 19, 36, 37, 38, 39, 43, 44, 45)
    columns = tuple(i for i in range(54) if i not in excluded)
    alg, obs = build_pd()
    bank = AMPDiscriminatorBank(
        disc_obs_steps=10,
        full_obs_dim=54,
        routes={"none": dict(input_indices=columns, hidden_dims=[8], activation="relu")},
        loss_type=LossType.LSGAN,
        style_reward_scale=1.0,
        task_style_lerp=0.5,
        device="cpu",
        obs_groups=alg.amp_cfg["obs_groups"],
    )
    assert bank.force_fullbody
    assert bank.route_ids(bank.window_masks(obs["arm_pd_mask"])).tolist() == [0, 0, 0, 0]
    projected = bank.select_features(obs["disc"][:1], 0)
    assert projected.shape == (1, 10, 32)
    assert 52 in columns and 53 in columns
    assert not any(index in columns for index in excluded)


def test_pd_terminal_and_paired_buffer() -> None:
    """Verify terminal labels and circular sample-label alignment."""
    alg, obs = build_pd()
    terminal = obs.clone()
    terminal["arm_pd_mask"][0, -1] = 1
    terminal["disc"][0] = 42
    with torch.no_grad():
        alg.act(obs)
        alg.process_env_step(obs, torch.ones(4), torch.tensor([1, 0, 0, 0]), {"final_obs": terminal})
    assert alg.storage.observations["arm_pd_mask"][0, 0, -1].all()
    assert not obs["arm_pd_mask"][0].any()
    torch.testing.assert_close(alg.policy_obs_buffer.data[0, 0], terminal["disc"][0])
    from rsl_rl.storage import LabeledCircularBuffer

    buffer = LabeledCircularBuffer(2, 4, "cpu")
    for step in range(5):
        data = torch.arange(4).unsqueeze(1) + step * 4
        buffer.append(data, data * 10)
    data, labels = buffer.sample(8)
    torch.testing.assert_close(labels, data * 10)
    assert data.min() == 12 and data.max() == 19


def test_pd_masked_gradients_and_symmetry() -> None:
    """Check zero masked output gradients and mirrored label propagation through an update."""
    from rsl_rl.extensions import Symmetry

    alg, obs = build_pd()
    with torch.no_grad():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        alg.compute_returns(obs)
    batch = next(alg.storage.mini_batch_generator(1, 1))
    alg.actor(batch.observations, stochastic_output=True)
    mean, _ = alg.actor.output_distribution_params
    mean.retain_grad()
    log_prob, entropy, _ = alg.policy_terms(batch, 8)
    (log_prob.sum() + entropy.sum()).backward()
    keep = alg._action_keep(batch.observations["arm_pd_mask"][:, -1])
    assert torch.count_nonzero(mean.grad[keep == 0]) == 0
    assert torch.count_nonzero(mean.grad[keep == 1]) > 0

    def mirror(env: object, obs: TensorDict | None, actions: torch.Tensor | None) -> tuple:
        if obs is not None:
            reflected = obs.clone()
            reflected["arm_pd_mask"] = reflected["arm_pd_mask"].flip(-1)
            obs = torch.cat([obs, reflected], dim=0)
        if actions is not None:
            reflected_actions = actions.clone()
            left, right = [1, 5, 9, 13], [3, 7, 11, 15]
            reflected_actions[:, left] = actions[:, right]
            reflected_actions[:, right] = actions[:, left]
            actions = torch.cat([actions, reflected_actions])
        return obs, actions

    alg.symmetry = Symmetry(None, mirror, use_data_augmentation=True, use_mirror_loss=True, mirror_loss_coeff=1.0)
    before = [copy.deepcopy(d.disc_obs_normalizer.state_dict()) for d in alg.amp_discriminator.discriminators.values()]
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    for old, disc in zip(before, alg.amp_discriminator.discriminators.values()):
        for key, value in old.items():
            torch.testing.assert_close(value, disc.disc_obs_normalizer.state_dict()[key])


def test_pd_legacy_checkpoint_and_no_mask_equivalence() -> None:
    """Load a full-body discriminator and compare all-kept Gaussian terms with standard PPO."""
    from rsl_rl.algorithms import PPO

    alg, obs = build_pd()
    obs["arm_pd_mask"].zero_()
    with torch.no_grad():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
    batch = next(alg.storage.mini_batch_generator(1, 1))
    alg.actor(batch.observations, stochastic_output=True)
    log_prob, entropy, kl = alg.policy_terms(batch, 8)
    torch.testing.assert_close(log_prob, alg.actor.get_output_log_prob(batch.actions))
    torch.testing.assert_close(entropy, alg.actor.output_entropy)
    torch.testing.assert_close(
        kl, alg.actor.get_kl_divergence(batch.old_distribution_params, alg.actor.output_distribution_params)
    )
    state = PPO.save(alg)
    state["amp_discriminator_state_dict"] = copy.deepcopy(alg.amp_discriminator.discriminators["none"].state_dict())
    restored, _ = build_pd()
    assert not restored.load(state, None, True)
    for key, value in state["amp_discriminator_state_dict"].items():
        torch.testing.assert_close(value, restored.amp_discriminator.discriminators["none"].state_dict()[key])
    with pytest.raises(ValueError, match="optimizer"):
        restored.load(state, {"optimizer": True}, True)


def test_pd_factory() -> None:
    """Select the isolated algorithm through the existing runner factory."""
    from types import SimpleNamespace

    from rsl_rl.algorithms import PPOAMP_PD

    alg, obs = build_pd()
    cfg = dict(
        algorithm=dict(class_name="rsl_rl.algorithms.ppo_amp_pd:PPOAMP_PD", amp_cfg=alg.amp_cfg),
        actor=dict(
            class_name="MLPModel",
            hidden_dims=[8],
            activation="elu",
            distribution_cfg=dict(class_name="GaussianDistribution", init_std=1.0),
        ),
        critic=dict(class_name="MLPModel", hidden_dims=[8], activation="elu"),
        obs_groups=alg.amp_cfg["obs_groups"],
        multi_gpu=None,
        num_steps_per_env=2,
    )
    before = copy.deepcopy(cfg)
    env = SimpleNamespace(num_envs=4, num_actions=20, unwrapped=SimpleNamespace(step_dt=0.02))
    restored = PPOAMP_PD.construct_algorithm(obs, env, cfg, "cpu")
    assert isinstance(restored, PPOAMP_PD)
    assert cfg == before


def test_pd_task_configures_independent_networks() -> None:
    """Honor arbitrary task feature selections and independent route architectures."""
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    routes = {
        name: dict(input_indices=(0, 2, 5), hidden_dims=(7, 4), activation="elu")
        for name in ("none", "left", "right", "both")
    }
    routes["both"] = dict(input_indices=(1, 3), hidden_dims=(9,), activation="relu")
    bank = AMPDiscriminatorBank(3, LossType.LSGAN, 6, routes, 1.0, 0.5, "cpu", {})
    motion = torch.randn(4, 3, 6)
    torch.testing.assert_close(bank.select_features(motion, 3), motion[..., [1, 3]])
    assert bank.discriminators["both"].disc_trunk[0].in_features == 6
    assert bank.discriminators["both"].disc_trunk[0].out_features == 9
    assert bank.discriminators["none"].disc_linear.in_features == 4
    rewards, _ = bank.style_reward(motion, torch.arange(4), 0.02)
    assert torch.isfinite(rewards).all()
    routes["left"]["input_indices"] = (6,)
    with pytest.raises(ValueError, match="input_indices"):
        AMPDiscriminatorBank(3, LossType.LSGAN, 6, routes, 1.0, 0.5, "cpu", {})


def test_pd_masked_route_shields_taken_over_features() -> None:
    """One network normalizes full features, then zeros taken-over arms and appends the mask."""
    from rsl_rl.modules.amp import LossType
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    left = (6, 7, 8, 9, 26, 27, 28, 29, 40, 41, 42)
    right = (16, 17, 18, 19, 36, 37, 38, 39, 43, 44, 45)
    bank = AMPDiscriminatorBank(
        disc_obs_steps=10,
        full_obs_dim=54,
        routes={
            "masked": dict(
                input_indices=tuple(range(54)),
                mask_features={"left": left, "right": right},
                hidden_dims=(8,),
                activation="relu",
            )
        },
        loss_type=LossType.LSGAN,
        style_reward_scale=1.0,
        task_style_lerp=0.5,
        device="cpu",
        obs_groups={},
    )
    motion = torch.arange(4 * 10 * 54, dtype=torch.float32).reshape(4, 10, 54) + 3
    masks = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.bool)
    prepared = bank.prepare_masked(motion, masks)
    assert prepared.shape == (4, 10, 56)
    assert bank.discriminators["masked"].disc_trunk[0].in_features == 560
    assert torch.count_nonzero(prepared[0, :, :54]) == 540
    assert torch.count_nonzero(prepared[1, :, left]) == 0
    assert torch.count_nonzero(prepared[1, :, right]) == 110
    assert torch.count_nonzero(prepared[2, :, right]) == 0
    assert torch.count_nonzero(prepared[3, :, list(left + right)]) == 0
    torch.testing.assert_close(prepared[:, :, 54:], masks.to(prepared.dtype)[:, None, :].expand(-1, 10, -1))
    expert = bank.prepare_masked(motion + 10, masks)
    assert torch.count_nonzero(expert[1, :, left]) == 0
    assert torch.count_nonzero(expert[2, :, right]) == 0
    before = bank.motion_normalizer.mean.clone()
    bank.motion_normalizer.update(motion.reshape(-1, 54))
    assert not torch.equal(bank.motion_normalizer.mean, before)
    rewards, _ = bank.style_reward(motion, torch.zeros(4, dtype=torch.long), 0.02, masks)
    assert torch.isfinite(rewards).all()
    loss, metrics = bank.discriminator_loss(motion, motion + 1, torch.zeros(4), 1.0, masks)
    loss.backward()
    assert bank.discriminators["masked"].disc_trunk[0].weight.grad is not None
    assert metrics["masked"][0].item() == 4
    with pytest.raises(ValueError, match="disjoint"):
        AMPDiscriminatorBank(
            10,
            LossType.LSGAN,
            54,
            {
                "masked": dict(
                    input_indices=tuple(range(54)),
                    mask_features={"left": left, "right": left},
                    hidden_dims=(8,),
                    activation="relu",
                )
            },
            1.0,
            0.5,
            "cpu",
            {},
        )


def test_pd_configurable_action_columns() -> None:
    """Support different robot action widths and reject ambiguous mask mappings."""
    alg, obs = build_pd(7, dict(left=(0, 4), right=(2,)))
    keep = alg._action_keep(torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]))
    torch.testing.assert_close(keep.sum(-1), torch.tensor([7.0, 5.0, 6.0, 4.0]))
    with torch.no_grad():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        alg.compute_returns(obs)
    assert all(torch.isfinite(torch.tensor(v)) for v in alg.update().values())
    for groups in (dict(left=(0,), right=(0,)), dict(left=(7,), right=(1,)), {}):
        with pytest.raises(ValueError, match="mask"):
            build_pd(7, groups)
