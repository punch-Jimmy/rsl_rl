# 独立的手臂 PD 接管 AMP

通过算法配置的 `class_name` 显式选择
`rsl_rl.algorithms.ppo_amp_pd:PPOAMP_PD`。现有 `PPO`、`PPOAMP`、动作分布及
原有 rollout 存储实现保持不变。Pi Plus 的普通 AMP 任务继续使用原算法，
PD 接管任务通过独立配置选择新算法。

新算法直接继承 PPO，并维护自己的掩码更新循环。为隔离原有训练路径，这里有意
保留了一份独立的 PPO 更新流程；以后修改 PPO 更新行为时，也需要检查是否应同步到此实现。

## 输入约定

- 使用前馈高斯 actor，动作维数由任务定义；actor 和 critic 的输入不包含
  辅助观测组 `arm_pd_mask`。
- Pi Plus 默认的策略运动特征和专家运动特征均为完整的 `(N, 10, 54)` 张量，
  使用现有 `amp_cfg.obs_groups` 中的判别器观测映射。这里 `N` 为环境数量，
  `10` 为历史帧数，`54` 为单帧特征维数。
- 对应的 `arm_pd_mask` 形状为 `(N, 10, 2)`，最后一维依次表示左手、右手，
  历史帧按从旧到新排列。最后一帧描述刚刚实际执行的动作是否被接管，
  包括策略采样的手臂动作已不再控制目标的过渡阶段。
- 对于结束的环境，`extras["final_obs"]` 必须包含重置前采集的策略运动观测组和
  `arm_pd_mask`，并以完整批次张量提供。缺少终止快照会报错，不能默认为手臂未接管。
- `amp_cfg.action_mask_indices` 提供从零开始的 `left` 和 `right` 动作列索引。
  两组都必须非空、互不重叠，并且不能超出动作维数。Pi Plus 在任务侧的
  `config/pi_plus/rl_pd_cfg.py` 中将关节名称转换为动作列号；算法内部不写死机器人
  关节索引。目前的路由约定仍然是两个接管组。
- 对称增强回调必须交换辅助标签最后一维的左右位置。仍沿用镜像增强中复用旧概率的
  处理方式；新旧策略概率比为 1 的检查适用于原始样本，不一定适用于合成的镜像观测。

## 组成部分

- `algorithms/ppo_amp_pd.py`：保存采样时的独立快照，根据实际执行的掩码计算旧概率，
  对新概率、熵和 KL 应用掩码，并处理奖励、优化器和检查点。
  镜像损失是独立的正则项，不会自动应用动作掩码。
- `modules/amp_pd.py`：维护一个掩码判别器网络。历史窗口内任意一帧出现接管，
  对应手臂就记为接管。运动特征先归一化，再把被接管手臂的列置 0，最后附加
  两个原始的 0/1 左右接管标记。策略样本和专家样本使用同一个窗口接管标记。
  缓冲区保留完整的原始特征。
- `storage/labeled_circular_buffer.py`：策略运动特征与历史接管标签使用相同的存储位置
  和抽样索引。专家数据继续使用现有的不带标签的 `CircularBuffer`。

损失类型、奖励混合、缓冲区长度和梯度惩罚沿用已有 AMP 配置字段；
掩码判别器通过 `discriminator_routes["masked"]` 配置，其中 `mask_features`
给出左右手臂在运动特征中的列号。
网络主干和输出层的权重衰减仍使用独立的优化器参数组。
归一化器只用未屏蔽的原始运动特征，对每批采集数据只更新一次。
检查点保存并恢复策略、价值和这个掩码判别器。
环境侧的 PD 目标生成、观测历史和终止快照接入由任务代码负责，不放在算法内部。

## CPU 检查

在 `rsl_rl` 目录中使用项目虚拟环境执行：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../.venv/bin/python -m pytest -q \
  tests/algorithms/test_ppo.py tests/algorithms/test_ppo_amp.py \
  tests/storage/test_rollout_storage.py tests/extensions/test_symmetry.py
```

禁用插件自动加载，是因为宿主机的 ROS pytest 插件存在与本测试无关的依赖缺失。
这些测试验证计算逻辑和隔离性，不验证机器人训练收敛或分布式执行效果。
