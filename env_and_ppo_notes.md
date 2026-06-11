# Proj2: Lux AI 环境规则与 PPO 训练笔记

本文整理 `proj2` 中 Lux AI 2021 环境的规则定义，以及本项目如何使用 Stable-Baselines3 的 PPO 算法训练智能体。

## 1. 项目目标

`proj2` 使用 Lux AI 2021 作为强化学习环境。智能体需要在二维地图上控制单位和城市，通过采集资源、研究科技、建造城市、保证夜晚燃料供给来获得更高的长期回报。

训练入口是：

```bash
python lux_ppo_pipeline.py --mode train
```

完整训练与打包入口是：

```bash
python lux_ppo_pipeline.py --mode all --self-play-check
```

## 2. Lux AI 环境的基本规则

Lux AI 2021 是一个双人回合制资源经营游戏。每局游戏在网格地图上进行，双方分别控制自己的单位和城市。

### 2.1 地图和资源

地图由格子组成，每个格子可能包含资源、城市格或单位。资源类型包括：

- `wood`: 木头，初始即可采集。
- `coal`: 煤，需要研究点达到 50 后才能采集。
- `uranium`: 铀，需要研究点达到 200 后才能采集。

资源可以转化为城市燃料，默认转换率定义在 `luxai2021/game/game_constants.json`：

| 资源 | 燃料转换率 |
| --- | --- |
| wood | 1 |
| coal | 10 |
| uranium | 40 |

相关默认参数：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `CITY_BUILD_COST` | 100 | 工人建造城市所需资源量 |
| `RESOURCE_CAPACITY.WORKER` | 100 | 工人最大载货量 |
| `RESOURCE_CAPACITY.CART` | 2000 | 货车最大载货量 |
| `WORKER_COLLECTION_RATE.WOOD` | 20 | 工人每回合采木速度 |
| `WORKER_COLLECTION_RATE.COAL` | 5 | 工人每回合采煤速度 |
| `WORKER_COLLECTION_RATE.URANIUM` | 2 | 工人每回合采铀速度 |

### 2.2 昼夜循环

环境存在昼夜变化：

| 参数 | 默认值 |
| --- | ---: |
| `DAY_LENGTH` | 30 |
| `NIGHT_LENGTH` | 10 |
| `MAX_DAYS` | 360 |

也就是说，每 40 回合构成一个昼夜周期，其中 30 回合白天、10 回合夜晚。夜晚城市和单位会消耗燃料或面临生存压力。

燃料维护消耗：

| 对象 | 夜晚维护消耗 |
| --- | ---: |
| 城市格 | 23 |
| 工人 | 4 |
| 货车 | 10 |

因此，智能体不能只扩张城市，还必须保证城市有足够燃料度过夜晚。

### 2.3 单位与城市动作

本项目中，强化学习智能体的动作空间由 `agent_policy.py` 定义。

单位动作：

| 动作 | 含义 |
| --- | --- |
| `CENTER` | 原地不动 |
| `NORTH` | 向北移动 |
| `WEST` | 向西移动 |
| `SOUTH` | 向南移动 |
| `EAST` | 向东移动 |
| `smart_transfer_to_nearby` | 向附近友方单位转移资源 |
| `SpawnCityAction` | 建造城市 |

城市格动作：

| 动作 | 含义 |
| --- | --- |
| `SpawnWorkerAction` | 生成工人 |
| `SpawnCartAction` | 生成货车 |
| `ResearchAction` | 进行研究 |

城市动作如果无效，代码会自动回退成 `ResearchAction`，避免城市格浪费一次行动。

## 3. Gym 环境封装

环境封装在 `luxai2021/env/lux_env.py` 的 `LuxEnvironment` 类中。它继承 `gym.Env`，因此可以被 Stable-Baselines3 的 PPO 直接训练。

训练环境在 `lux_ppo_pipeline.py` 中构造：

```python
def build_env() -> LuxEnvironment:
    configs = LuxMatchConfigs_Default
    opponent = Agent()
    player = AgentPolicy(mode="train")
    return LuxEnvironment(configs=configs, learning_agent=player, opponent_agent=opponent)
```

含义如下：

- `configs = LuxMatchConfigs_Default`: 使用 Lux AI 默认规则。
- `player = AgentPolicy(mode="train")`: 训练中的学习智能体。
- `opponent = Agent()`: 对手使用默认空策略 agent。
- `LuxEnvironment(...)`: 将 Lux 游戏包装成 Gym 环境。

### 3.1 reset 流程

`LuxEnvironment.reset()` 负责开始一局新游戏：

1. 重置当前 step 计数。
2. 调用 `match_controller.reset()` 重置游戏和地图。
3. 调用 `run_to_next_observation()` 运行游戏，直到遇到学习智能体需要决策的单位或城市格。
4. 调用 `learning_agent.get_observation(...)` 生成当前观测。
5. 返回观测给 PPO。

这个过程把原本“整局游戏多单位同步行动”的问题，转换成“每次只对一个单位或城市格做决策”的 Gym 问题。

### 3.2 step 流程

`LuxEnvironment.step(action_code)` 的流程是：

1. PPO 输出一个离散动作编号 `action_code`。
2. 环境调用 `learning_agent.take_action(...)`。
3. `AgentPolicy` 将动作编号映射成 Lux 游戏动作。
4. `MatchController` 执行动作，并推进游戏到下一个需要学习智能体决策的位置。
5. 调用 `get_observation(...)` 得到下一状态。
6. 调用 `get_reward(...)` 计算奖励。
7. 返回 `(obs, reward, done, info)`。

因此，PPO 的一个 step 并不一定等价于 Lux 的一个完整回合，而是一次“单位或城市格级别”的决策。

## 4. 本项目的状态、动作、奖励定义

### 4.1 观测空间

`AgentPolicy` 中定义：

```python
self.observation_shape = (3 + 7 * 5 * 2 + 1 + 1 + 1 + 2 + 2 + 2 + 3,)
self.observation_space = spaces.Box(low=0, high=1, shape=self.observation_shape, dtype=np.float16)
```

观测维度为 85。主要包括：

- 当前对象类型：工人、货车、城市格。
- 最近和最远的资源/城市/工人信息。
- 方向 one-hot 编码。
- 距离归一化。
- 资源量、城市燃料或单位剩余容量。
- 当前单位载货空间。
- 是否夜晚。
- 游戏进度。
- 双方城市格、工人、货车数量。
- 研究点。
- 是否已解锁煤和铀。

### 4.2 动作空间

动作空间是离散空间：

```python
self.action_space = spaces.Discrete(max(len(self.actionSpaceMapUnits), len(self.actionSpaceMapCities)))
```

单位动作有 7 个，城市动作有 3 个，所以最终动作空间大小为 7。

当当前决策对象是城市格时，动作编号会对城市动作数量取模；当当前对象是单位时，会对单位动作数量取模。

### 4.3 奖励函数

奖励函数在 `AgentPolicy.get_reward(...)` 中。它使用 reward shaping，而不是只在最终胜负时给奖励。

奖励项包括：

| 奖励项 | 含义 |
| --- | --- |
| `rew/r_wood` | 木头采集增量奖励 |
| `rew/r_coal` | 煤采集增量奖励，额外乘 2 |
| `rew/r_uranium` | 铀采集增量奖励，额外乘 4 |
| `rew/r_fuel_collected` | 燃料生成增量奖励 |
| `rew/r_units` | 单位数量变化奖励 |
| `rew/r_city_tiles` | 城市格数量变化奖励 |
| `rew/r_research` | 研究点增长奖励 |
| `rew/r_city_tiles_end` | 游戏结束时城市格数量奖励 |

奖励设计鼓励智能体形成如下策略链：

```text
采集资源 -> 研究科技 -> 建造单位/城市 -> 储备燃料 -> 扩张并保住城市
```

## 5. PPO 算法设置

PPO 训练逻辑在 `lux_ppo_pipeline.py` 的 `train_model(...)` 中。

模型创建代码：

```python
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=str(tensorboard_dir),
    learning_rate=0.001,
    gamma=0.999,
    gae_lambda=0.95,
    batch_size=2048 * 8,
    n_steps=2048 * 8,
)
```

### 5.1 PPO 的核心思想

PPO 是一种 on-policy actor-critic 算法。它同时学习：

- policy/actor: 在当前观测下选择动作的策略。
- value/critic: 估计当前状态未来能获得的长期回报。

PPO 的关键是限制每次策略更新幅度。它通过 clipped surrogate objective 避免新策略相对旧策略变化过大，从而提升训练稳定性。

直观理解：

1. 用当前策略和环境交互，收集一批轨迹。
2. 根据奖励计算优势函数 advantage。
3. 更新策略，但限制新旧策略概率比不要偏离太远。
4. 同时训练 value 网络，让它更准确预测回报。
5. 重复上述过程。

### 5.2 本项目 PPO 超参数

| 参数 | 值 | 说明 |
| --- | ---: | --- |
| policy | `MlpPolicy` | 使用多层感知机处理 85 维向量观测 |
| `gamma` | 0.999 | 折扣因子，接近 1，重视长期收益 |
| `gae_lambda` | 0.95 | GAE 优势估计参数 |
| `batch_size` | 16384 | 每次梯度更新使用的 batch 大小 |
| `n_steps` | 16384 | 每轮 rollout 收集的环境步数 |
| `verbose` | 1 | 输出训练日志 |
| `tensorboard_log` | `lux_tensorboard/` | TensorBoard 日志目录 |

### 5.3 学习率和训练步数

默认训练 schedule：

```python
DEFAULT_SCHEDULE = [
    (6_000_000, 1e-3),
    (6_000_000, 1e-4),
]
```

含义：

1. 先用学习率 `0.001` 训练 6,000,000 个环境 step。
2. 再用学习率 `0.0001` 训练 6,000,000 个环境 step。

总训练步数为 12,000,000。

训练循环：

```python
for steps, learning_rate in schedule:
    model.lr_schedule = get_schedule_fn(learning_rate)
    model.learn(total_timesteps=steps, callback=checkpoint_callback, reset_num_timesteps=False)
```

这里 `reset_num_timesteps=False` 表示第二阶段训练不会把 timestep 计数清零，而是在第一阶段基础上继续累计。

### 5.4 Checkpoint 和最终模型

checkpoint 设置：

```python
checkpoint_callback = CheckpointCallback(
    save_freq=checkpoint_freq,
    save_path=str(models_dir),
    name_prefix=f"rl_model_{run_id}",
)
```

默认：

- `checkpoint_freq = 1_000_000`
- `models_dir = models/`
- `run_id = 1`

因此训练过程中每 1,000,000 step 保存一次中间模型。

训练结束后保存最终模型：

```python
model_path = models_dir / "model.zip"
model.save(path=str(model_path))
```

最终模型路径为：

```text
models/model.zip
```

## 6. 代码位置索引

| 内容 | 文件 |
| --- | --- |
| 训练入口和 PPO 设置 | `lux_ppo_pipeline.py` |
| 环境构造 | `lux_ppo_pipeline.py::build_env` |
| Gym 环境封装 | `luxai2021/env/lux_env.py::LuxEnvironment` |
| Agent 基类 | `luxai2021/env/agent.py` |
| 本项目智能体策略 | `agent_policy.py::AgentPolicy` |
| 动作空间 | `agent_policy.py::AgentPolicy.__init__` |
| 观测构造 | `agent_policy.py::AgentPolicy.get_observation` |
| 动作映射 | `agent_policy.py::AgentPolicy.action_code_to_action` |
| 奖励函数 | `agent_policy.py::AgentPolicy.get_reward` |
| Lux 默认配置 | `luxai2021/game/constants.py::LuxMatchConfigs_Default` |
| 具体游戏常量 | `luxai2021/game/game_constants.json` |

## 7. 总结

本项目将 Lux AI 2021 封装为一个 Gym 环境。环境每次把一个可行动的单位或城市格交给 PPO 决策，PPO 输出离散动作编号，再由 `AgentPolicy` 转换成实际 Lux 游戏动作。

训练中，PPO 通过 reward shaping 学习资源采集、研究、扩张和生存之间的权衡。默认训练共 12M step，前 6M 使用较大学习率快速学习，后 6M 使用较小学习率进行稳定优化。
