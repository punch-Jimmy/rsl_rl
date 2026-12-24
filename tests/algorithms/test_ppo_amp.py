# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ruff: file-ignore[docstring-summary-without-period, docstring-summary-without-terminal-punctuation, ambiguous-unicode-character-docstring]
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


LEFT_ARM_FEATURES = (6, 7, 8, 9, 26, 27, 28, 29, 40, 41, 42)
RIGHT_ARM_FEATURES = (16, 17, 18, 19, 36, 37, 38, 39, 43, 44, 45)


def masked_routes(hidden_dims: tuple = (8,)) -> dict:
    """单网络掩码判别器的测试配置。"""
    return {
        "masked": dict(
            input_indices=tuple(range(54)),
            mask_features={"left": LEFT_ARM_FEATURES, "right": RIGHT_ARM_FEATURES},
            hidden_dims=hidden_dims,
            activation="relu",
        )
    }


def build_pd(num_actions: int = 20, mask_indices: dict | None = None) -> tuple:
    """构建小规模单网络掩码 CPU 算法实例。"""
    from rsl_rl.algorithms import PPOAMP_PD

    indices = mask_indices if mask_indices is not None else dict(left=(1, 5, 9, 13), right=(3, 7, 11, 15))
    feature_bank = {
        "left": LEFT_ARM_FEATURES,
        "right": RIGHT_ARM_FEATURES,
        "ears": (0, 1, 2),
        "tail": (3, 4),
    }
    routes = masked_routes()
    routes["masked"]["mask_features"] = {name: feature_bank[name] for name in indices}
    num_groups = len(indices)
    obs = TensorDict(
        {
            "policy": torch.randn(4, 8),
            "disc": torch.randn(4, 10, 54),
            "demo": torch.randn(4, 10, 54),
            "arm_pd_mask": torch.zeros(4, 10, num_groups),
        },
        [4],
    )
    if num_groups:
        obs["arm_pd_mask"][1, -1, 0] = 1
    if num_groups > 1:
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
            action_mask_indices=indices,
            disc_obs_buffer_size=4,
            loss_type="LSGAN",
            disc_obs_dim=54,
            discriminator_routes=routes,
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


def test_pd_masked_update_and_checkpoint() -> None:
    """验证动作掩码、旧概率一致性、训练更新和检查点恢复。"""
    alg, obs = build_pd()
    bank = alg.amp_discriminator
    assert list(bank.discriminators) == ["masked"]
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
    assert not any(key.startswith("amp_") for key in losses)
    assert any(
        not torch.equal(value, before[key])
        for key, value in bank.state_dict().items()
        if key.startswith("discriminators.masked.disc_trunk")
    )
    restored, _ = build_pd()
    state = copy.deepcopy(alg.save())
    assert restored.load(state, None, True)
    for key, value in bank.state_dict().items():
        torch.testing.assert_close(restored.amp_discriminator.state_dict()[key], value)


def test_pd_rejects_experiment_routes() -> None:
    """正式版不再接受四路或固定全身判别器配置。"""
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    route = dict(input_indices=tuple(range(54)), hidden_dims=[8], activation="relu")
    for routes in (
        {"none": route},
        {name: route for name in ("none", "left", "right", "both")},
    ):
        with pytest.raises(ValueError, match="masked"):
            AMPDiscriminatorBank(10, LossType.LSGAN, 54, routes, 1.0, 0.5, "cpu", {})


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
    before = copy.deepcopy(alg.amp_discriminator.motion_normalizer.state_dict())
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    for key, value in before.items():
        torch.testing.assert_close(value, alg.amp_discriminator.motion_normalizer.state_dict()[key])


def test_pd_no_mask_equivalence() -> None:
    """手臂都未被接管时，PPO 概率项与标准 PPO 一致。"""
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


def test_pd_masked_route_shields_taken_over_features() -> None:
    """One network normalizes full features, then zeros taken-over arms and appends the mask."""
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    left = LEFT_ARM_FEATURES
    right = RIGHT_ARM_FEATURES
    bank = AMPDiscriminatorBank(
        disc_obs_steps=10,
        full_obs_dim=54,
        routes=masked_routes(),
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
    assert bank.discriminator.disc_trunk[0].in_features == 560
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
    bank.update_normalization(motion, motion + 10)
    assert not torch.equal(bank.motion_normalizer.mean, before)
    rewards, _ = bank.style_reward(motion, masks, 0.02)
    assert torch.isfinite(rewards).all()
    loss, metrics = bank.discriminator_loss(motion, motion + 1, masks, 1.0)
    loss.backward()
    assert bank.discriminator.disc_trunk[0].weight.grad is not None
    assert metrics[0].item() == 4
    overlapping = masked_routes()
    overlapping["masked"]["mask_features"] = {"left": left, "right": left}
    with pytest.raises(ValueError, match="disjoint"):
        AMPDiscriminatorBank(10, LossType.LSGAN, 54, overlapping, 1.0, 0.5, "cpu", {})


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
        with pytest.raises(ValueError, match="mask|Takeover|group"):
            build_pd(7, groups)


def test_pd_dynamic_takeover_groups() -> None:
    """Accept more than two named takeover groups and mask each group independently."""
    from rsl_rl.modules.amp_pd import AMPDiscriminatorBank

    routes = masked_routes()
    extra = (0, 1, 2)
    routes["masked"]["mask_features"] = {
        "left": LEFT_ARM_FEATURES,
        "right": RIGHT_ARM_FEATURES,
        "ears": extra,
    }
    bank = AMPDiscriminatorBank(
        disc_obs_steps=10,
        full_obs_dim=54,
        routes=routes,
        loss_type=LossType.LSGAN,
        style_reward_scale=1.0,
        task_style_lerp=0.5,
        device="cpu",
        obs_groups={},
    )
    motion = torch.arange(2 * 10 * 54, dtype=torch.float32).reshape(2, 10, 54) + 3
    masks = torch.tensor([[0, 0, 1], [1, 0, 0]], dtype=torch.bool)
    prepared = bank.prepare_masked(motion, masks)
    assert prepared.shape == (2, 10, 57)
    assert torch.count_nonzero(prepared[0, :, extra]) == 0
    assert torch.count_nonzero(prepared[1, :, LEFT_ARM_FEATURES]) == 0
    alg, _ = build_pd(7, dict(left=(0, 4), right=(2,), ears=(1, 3)))
    keep = alg._action_keep(torch.tensor([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1]]))
    torch.testing.assert_close(keep.sum(-1), torch.tensor([7.0, 5.0, 3.0, 2.0]))
