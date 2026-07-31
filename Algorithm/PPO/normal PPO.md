# PPO（Proximal Policy Optimization）算法详解

> **适用范围**：本文讲解普通单智能体 PPO-Clip，不包含动作掩码、多智能体、循环神经网络、模仿学习或分布式训练等扩展内容。

---

## 目录

- [1. 算法概述](#1-算法概述)
- [2. 强化学习问题建模](#2-强化学习问题建模)
- [3. 回报与价值函数](#3-回报与价值函数)
- [4. 策略梯度](#4-策略梯度)
- [5. Actor-Critic 架构](#5-actor-critic-架构)
- [6. 新旧策略概率比](#6-新旧策略概率比)
- [7. PPO-Clip 截断目标](#7-ppo-clip-截断目标)
- [8. 广义优势估计 GAE](#8-广义优势估计-gae)
- [9. Critic 价值函数更新](#9-critic-价值函数更新)
- [10. 熵正则化](#10-熵正则化)
- [11. PPO 总损失函数](#11-ppo-总损失函数)
- [12. 网络结构](#12-网络结构)
- [13. 离散动作空间](#13-离散动作空间)
- [14. 连续动作空间](#14-连续动作空间)
- [15. 数据采集与 On-policy 特性](#15-数据采集与-on-policy-特性)
- [16. 自然终止与外部截断](#16-自然终止与外部截断)
- [17. 完整训练流程](#17-完整训练流程)
- [18. PPO 训练伪代码](#18-ppo-训练伪代码)
- [19. 常用超参数](#19-常用超参数)
- [20. 训练指标](#20-训练指标)
- [21. 算法优点与局限](#21-算法优点与局限)
- [22. PPO 与其他算法对比](#22-ppo-与其他算法对比)
- [23. 常见实现错误](#23-常见实现错误)
- [24. 推荐基础配置](#24-推荐基础配置)
- [25. 训练异常排查顺序](#25-训练异常排查顺序)
- [26. 总结](#26-总结)

---

## 1. 算法概述

PPO，全称 **Proximal Policy Optimization，近端策略优化**，是一种基于策略梯度的深度强化学习算法。

PPO 通常采用 **Actor-Critic** 架构：

- **Actor（策略网络）**：根据当前状态输出动作概率分布；
- **Critic（价值网络）**：估计当前状态的长期价值；
- **优势函数（Advantage Function）**：衡量某个动作相对于当前策略平均表现的优劣；
- **近端更新机制（Proximal Update）**：限制新策略相对旧策略的变化幅度，防止策略因单次更新过大而崩溃。

PPO 的核心思想是：

> 使用当前策略采集一批轨迹，根据动作优势更新策略，同时限制新策略与采样策略之间的差异，使策略能够稳定改进。

PPO 主要有两种形式：

1. **PPO-Penalty**：通过 KL 散度惩罚限制策略变化；
2. **PPO-Clip**：通过截断新旧策略概率比限制策略变化。

实际应用中通常使用实现更简单、训练更稳定的 **PPO-Clip**。本文后续所说的 PPO，均指 PPO-Clip。

---

## 2. 强化学习问题建模

强化学习环境通常建模为马尔可夫决策过程：

\[
\mathcal{M}
=
\langle
\mathcal{S},
\mathcal{A},
P,
R,
\gamma
\rangle
\]

其中：

- \(\mathcal{S}\)：状态空间；
- \(\mathcal{A}\)：动作空间；
- \(P(s'|s,a)\)：状态转移概率；
- \(R(s,a,s')\)：奖励函数；
- \(\gamma\in[0,1)\)：折扣因子。

在时间步 \(t\)，智能体与环境的交互过程为：

1. 环境处于状态 \(s_t\)；
2. 智能体根据策略 \(\pi_\theta(a|s)\) 选择动作 \(a_t\)；
3. 环境执行动作并转移到状态 \(s_{t+1}\)；
4. 环境返回即时奖励 \(r_t\)；
5. 智能体在新状态下继续决策，直到回合结束。

一条完整轨迹可以表示为：

\[
\tau
=
(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_T)
\]

PPO 的目标是学习参数化策略 \(\pi_\theta\)，使期望累计折扣回报最大：

\[
J(\theta)
=
\mathbb{E}_{\tau\sim\pi_\theta}
\left[
\sum_{t=0}^{T-1}
\gamma^t r_t
\right]
\]

---

## 3. 回报与价值函数

### 3.1 回报

从时间步 \(t\) 开始的累计折扣回报定义为：

\[
G_t
=
r_t
+
\gamma r_{t+1}
+
\gamma^2 r_{t+2}
+
\cdots
\]

也可以写为：

\[
G_t
=
\sum_{k=0}^{T-t-1}
\gamma^k r_{t+k}
\]

折扣因子 \(\gamma\) 决定智能体对未来奖励的重视程度：

- \(\gamma\) 较小：更重视即时奖励；
- \(\gamma\) 接近 \(1\)：更重视长期累计奖励。

---

### 3.2 策略函数

策略描述智能体在状态 \(s\) 下选择动作 \(a\) 的概率：

\[
\pi_\theta(a|s)
=
P(a_t=a\mid s_t=s)
\]

其中，\(\theta\) 为 Actor 网络参数。

---

### 3.3 状态价值函数

状态价值函数表示：从状态 \(s\) 出发，之后按照策略 \(\pi\) 行动时，未来累计回报的期望。

\[
V^\pi(s)
=
\mathbb{E}_\pi
\left[
G_t
\mid s_t=s
\right]
\]

PPO 使用 Critic 网络 \(V_\phi(s)\) 逼近真实状态价值，其中 \(\phi\) 为 Critic 参数。

---

### 3.4 动作价值函数

动作价值函数表示：在状态 \(s\) 下执行动作 \(a\)，之后按照策略 \(\pi\) 行动时，未来累计回报的期望。

\[
Q^\pi(s,a)
=
\mathbb{E}_\pi
\left[
G_t
\mid s_t=s,\ a_t=a
\right]
\]

---

### 3.5 优势函数

优势函数用于衡量动作 \(a\) 相对于当前状态平均决策水平的优劣：

\[
A^\pi(s,a)
=
Q^\pi(s,a)-V^\pi(s)
\]

其含义为：

- \(A^\pi(s,a)>0\)：该动作优于当前策略的平均表现；
- \(A^\pi(s,a)<0\)：该动作劣于当前策略的平均表现；
- \(A^\pi(s,a)\approx0\)：该动作与平均表现接近。

PPO 根据优势函数调整动作概率：

- 提高正优势动作的概率；
- 降低负优势动作的概率。

---

## 4. 策略梯度

策略梯度算法直接优化策略网络参数 \(\theta\)。

根据策略梯度定理：

\[
\nabla_\theta J(\theta)
=
\mathbb{E}_{s_t,a_t\sim\pi_\theta}
\left[
\nabla_\theta
\log\pi_\theta(a_t|s_t)
A^\pi(s_t,a_t)
\right]
\]

其中：

- \(\log\pi_\theta(a_t|s_t)\)：策略选择动作 \(a_t\) 的对数概率；
- \(A^\pi(s_t,a_t)\)：动作 \(a_t\) 的优势。

当优势为正时，梯度更新会提高该动作的概率；当优势为负时，梯度更新会降低该动作的概率。

最基础的策略梯度目标可以写为：

\[
L^{\mathrm{PG}}(\theta)
=
\mathbb{E}_t
\left[
\log\pi_\theta(a_t|s_t)\hat A_t
\right]
\]

其中，\(\hat A_t\) 是优势函数估计值。

普通策略梯度没有显式限制策略更新幅度。当学习率过大、优势估计误差较大或样本方差较高时，策略可能一次更新后发生剧烈变化，导致性能突然下降。

PPO 的主要作用就是限制这种过大的策略变化。

---

## 5. Actor-Critic 架构

PPO 通常采用 Actor-Critic 架构，同时学习策略函数和价值函数。

### 5.1 Actor

Actor 根据状态输出动作分布：

\[
\pi_\theta(\cdot|s_t)
\]

其职责是决定执行哪个动作。

### 5.2 Critic

Critic 根据状态输出状态价值：

\[
V_\phi(s_t)
\]

其职责是评估当前状态的长期收益。

### 5.3 两者的协作关系

Critic 通过价值函数帮助计算优势：

\[
\hat A_t
\approx
\text{实际回报}
-
V_\phi(s_t)
\]

Actor 再根据优势调整动作概率：

- 实际结果优于 Critic 预期时，提高动作概率；
- 实际结果劣于 Critic 预期时，降低动作概率。

因此：

> Actor 负责决策，Critic 负责评价，优势函数负责把评价结果转换为策略更新信号。

---

## 6. 新旧策略概率比

PPO 使用旧策略：

\[
\pi_{\theta_{\mathrm{old}}}
\]

与环境交互并采集数据，然后使用这些数据更新当前策略：

\[
\pi_\theta
\]

定义新旧策略的动作概率比：

\[
r_t(\theta)
=
\frac{
\pi_\theta(a_t|s_t)
}{
\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
}
\]

该比值表示新策略相对旧策略对采样动作概率的调整程度：

- \(r_t(\theta)=1\)：新旧策略选择该动作的概率相同；
- \(r_t(\theta)>1\)：新策略提高了该动作的概率；
- \(r_t(\theta)<1\)：新策略降低了该动作的概率。

例如，旧策略选择某动作的概率为 \(0.20\)，新策略选择该动作的概率为 \(0.24\)，则：

\[
r_t(\theta)
=
\frac{0.24}{0.20}
=
1.20
\]

说明新策略将该动作概率提高了 \(20\%\)。

实际实现中通常保存旧策略的动作对数概率，再计算：

\[
r_t(\theta)
=
\exp
\left(
\log\pi_\theta(a_t|s_t)
-
\log\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
\right)
\]

使用对数概率可以提高数值稳定性。

---

## 7. PPO-Clip 截断目标

未截断代理目标为：

\[
L^{\mathrm{CPI}}(\theta)
=
\mathbb{E}_t
\left[
r_t(\theta)\hat A_t
\right]
\]

该目标仍然可能造成策略变化过大。

PPO-Clip 的核心目标函数为：

\[
L^{\mathrm{CLIP}}(\theta)
=
\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)\hat A_t,
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat A_t
\right)
\right]
\]

其中：

- \(r_t(\theta)\)：新旧策略概率比；
- \(\hat A_t\)：优势估计；
- \(\epsilon\)：截断参数，通常取 \(0.1\sim0.3\)；
- 常见设置为 \(\epsilon=0.2\)。

截断函数定义为：

\[
\operatorname{clip}(x,l,u)
=
\begin{cases}
l, & x<l \\
x, & l\le x\le u \\
u, & x>u
\end{cases}
\]

当：

\[
\epsilon=0.2
\]

时，截断区间为：

\[
[1-\epsilon,1+\epsilon]
=
[0.8,1.2]
\]

这并不表示所有动作概率只能变化 \(20\%\)，而是表示：当概率比超出该范围后，该样本不再推动策略继续向相同方向大幅更新。

---

### 7.1 正优势情况

当：

\[
\hat A_t>0
\]

说明动作 \(a_t\) 比预期更好，应提高其概率。

若：

\[
r_t(\theta)>1+\epsilon
\]

截断后的目标为：

\[
(1+\epsilon)\hat A_t
\]

概率继续增大不会继续提高该样本的目标值，因此 PPO 会抑制对正优势动作的过度强化。

---

### 7.2 负优势情况

当：

\[
\hat A_t<0
\]

说明动作 \(a_t\) 比预期更差，应降低其概率。

若：

\[
r_t(\theta)<1-\epsilon
\]

截断后的目标为：

\[
(1-\epsilon)\hat A_t
\]

概率继续减小不会继续改善该样本的目标值，因此 PPO 会抑制对负优势动作的过度削弱。

---

### 7.3 截断机制的作用

PPO-Clip 具有以下作用：

1. 限制策略单次更新幅度；
2. 减少训练过程中的性能震荡；
3. 防止策略过度拟合当前一批轨迹；
4. 允许同一批 rollout 数据进行有限次重复更新；
5. 避免新策略快速偏离采样策略。

实际实现中通常最小化负目标：

\[
L_{\mathrm{actor}}
=
-
L^{\mathrm{CLIP}}(\theta)
\]

---

## 8. 广义优势估计 GAE

真实优势函数无法直接获得，因此需要根据采样数据和 Critic 进行估计。

PPO 通常使用 **GAE（Generalized Advantage Estimation，广义优势估计）**。

### 8.1 时序差分误差

定义一步时序差分误差：

\[
\delta_t
=
r_t
+
\gamma m_tV_\phi(s_{t+1})
-
V_\phi(s_t)
\]

其中，\(m_t\) 为 bootstrap 掩码：

\[
m_t
=
\begin{cases}
0, & \text{当前转移到自然终止状态} \\
1, & \text{当前转移仍可继续估计未来价值}
\end{cases}
\]

---

### 8.2 GAE 定义

GAE 定义为：

\[
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=
\sum_{l=0}^{T-t-1}
(\gamma\lambda)^l
\delta_{t+l}
\]

实际实现通常采用反向递推：

\[
\hat A_t
=
\delta_t
+
\gamma\lambda m_t\hat A_{t+1}
\]

其中：

- \(\gamma\)：折扣因子；
- \(\lambda\)：GAE 参数。

---

### 8.3 参数 \(\lambda\) 的作用

当：

\[
\lambda=0
\]

GAE 退化为一步时序差分估计：

\[
\hat A_t=\delta_t
\]

其特点是方差较小，但偏差较大。

当：

\[
\lambda\rightarrow1
\]

GAE 更接近完整蒙特卡洛回报，其偏差较小，但方差较大。

因此，\(\lambda\) 用于平衡偏差和方差。常用设置为：

\[
\lambda=0.95
\]

---

### 8.4 优势标准化

计算出一批优势后，通常进行标准化：

\[
\hat A_t
\leftarrow
\frac{
\hat A_t-\mu_A
}{
\sigma_A+\varepsilon_{\mathrm{num}}
}
\]

其中：

- \(\mu_A\)：当前批次优势均值；
- \(\sigma_A\)：当前批次优势标准差；
- \(\varepsilon_{\mathrm{num}}\)：防止除零的小常数。

优势标准化不会改变样本之间的相对优劣，但可以稳定梯度尺度。

---

## 9. Critic 价值函数更新

基于 GAE，可以构造 Critic 的价值回归目标：

\[
\hat R_t
=
\hat A_t
+
V_{\phi_{\mathrm{old}}}(s_t)
\]

Critic 的目标是使当前价值预测：

\[
V_\phi(s_t)
\]

逼近回报目标：

\[
\hat R_t
\]

普通 PPO 通常采用均方误差作为价值损失：

\[
L_{\mathrm{value}}(\phi)
=
\frac{1}{2}
\mathbb{E}_t
\left[
\left(
V_\phi(s_t)-\hat R_t
\right)^2
\right]
\]

Critic 预测越准确，优势估计通常越稳定，Actor 获得的更新方向也越可靠。

---

## 10. 熵正则化

如果策略过早变成确定性策略，智能体可能失去探索能力并陷入局部最优。

对于离散动作空间，策略熵定义为：

\[
\mathcal{H}
\left(
\pi_\theta(\cdot|s_t)
\right)
=
-
\sum_a
\pi_\theta(a|s_t)
\log\pi_\theta(a|s_t)
\]

其含义为：

- 熵较大：动作概率分布较均匀，探索较强；
- 熵较小：动作概率集中在少数动作上，策略更确定。

定义平均熵：

\[
L_{\mathrm{entropy}}
=
\mathbb{E}_t
\left[
\mathcal{H}
\left(
\pi_\theta(\cdot|s_t)
\right)
\right]
\]

训练时通过最大化策略熵维持必要探索。

常见熵系数为：

\[
c_{\mathrm{ent}}=0.01
\]

熵系数过大时，策略可能长期保持随机；熵系数过小时，策略可能过早失去探索能力。

---

## 11. PPO 总损失函数

若采用“最小化损失”的优化形式，PPO 总损失为：

\[
L_{\mathrm{total}}
=
L_{\mathrm{actor}}
+
c_vL_{\mathrm{value}}
-
c_{\mathrm{ent}}L_{\mathrm{entropy}}
\]

展开后为：

\[
\begin{aligned}
L_{\mathrm{total}}
=&
-
\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)\hat A_t,
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat A_t
\right)
\right]
\\
&+
\frac{c_v}{2}
\mathbb{E}_t
\left[
\left(
V_\phi(s_t)-\hat R_t
\right)^2
\right]
\\
&-
c_{\mathrm{ent}}
\mathbb{E}_t
\left[
\mathcal{H}
\left(
\pi_\theta(\cdot|s_t)
\right)
\right]
\end{aligned}
\]

其中：

- \(c_v\)：价值损失系数，常取 \(0.5\)；
- \(c_{\mathrm{ent}}\)：熵系数，常取 \(0.001\sim0.02\)。

三个损失项分别对应：

- Actor 学习更优策略；
- Critic 学习更准确的状态价值；
- 熵正则化维持适当探索。

---

## 12. 网络结构

### 12.1 共享主干结构

Actor 和 Critic 可以共享状态特征提取网络：

```text
状态输入
   │
   ▼
共享特征提取网络
   │
   ├───────────────┐
   ▼               ▼
Actor 动作头      Critic 价值头
   │               │
动作分布参数       V(s)
```

优点：

- 参数量较少；
- 计算效率较高；
- Actor 和 Critic 可以共享状态特征。

缺点：

- Actor 和 Critic 的优化目标不同；
- 两种梯度可能互相干扰。

---

### 12.2 独立网络结构

Actor 和 Critic 也可以使用完全独立的网络：

```text
状态 ──► Actor 网络 ──► 动作分布

状态 ──► Critic 网络 ─► 状态价值
```

优点：

- Actor 与 Critic 互不干扰；
- 可以分别设置网络规模和学习率。

缺点：

- 参数量较大；
- 计算成本较高。

---

### 12.3 常用全连接网络

对于低维向量状态，常见网络为：

```text
输入层
  ↓
Linear(hidden_dim)
  ↓
Tanh 或 ReLU
  ↓
Linear(hidden_dim)
  ↓
Tanh 或 ReLU
  ↓
输出层
```

常见设置：

```yaml
hidden_layers: 2
hidden_dim: 64、128 或 256
activation: Tanh
```

经典 PPO 实现常使用 Tanh 激活函数，因为 Tanh 输出有界，策略更新通常更平滑。

---

## 13. 离散动作空间

对于离散动作空间，Actor 输出动作 logits：

\[
z_\theta(s)
=
[z_1,z_2,\ldots,z_{|\mathcal{A}|}]
\]

通过 Softmax 得到动作概率：

\[
\pi_\theta(a_i|s)
=
\frac{\exp(z_i)}
{\sum_j\exp(z_j)}
\]

再构造分类分布：

\[
a_t
\sim
\operatorname{Categorical}
\left(
\pi_\theta(\cdot|s_t)
\right)
\]

采样阶段保存：

\[
\log\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
\]

训练阶段重新计算：

\[
\log\pi_\theta(a_t|s_t)
\]

再得到概率比：

\[
r_t(\theta)
=
\exp
\left(
\log\pi_\theta(a_t|s_t)
-
\log\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
\right)
\]

训练阶段通常随机采样动作以维持探索；评估阶段通常选择最大概率动作：

\[
a_t
=
\arg\max_a
\pi_\theta(a|s_t)
\]

推荐使用 logits 直接构造分布：

```python
dist = Categorical(logits=logits)
action = dist.sample()
log_prob = dist.log_prob(action)
entropy = dist.entropy()
```

---

## 14. 连续动作空间

对于连续动作空间，Actor 通常输出高斯分布的均值和标准差：

\[
\mu_t
=
\mu_\theta(s_t)
\]

\[
\sigma_t
=
\exp
\left(
\log\sigma_\theta(s_t)
\right)
\]

动作采样为：

\[
a_t
\sim
\mathcal{N}
\left(
\mu_t,
\sigma_t^2
\right)
\]

对于 \(d\) 维连续动作，若各动作维度相互独立，联合对数概率为：

\[
\log\pi_\theta(a_t|s_t)
=
\sum_{i=1}^{d}
\log
\mathcal{N}
\left(
a_{t,i};
\mu_{t,i},
\sigma_{t,i}^2
\right)
\]

必须对动作维度求和，才能得到整个动作向量的联合对数概率。

若动作有上下界，可以采用：

1. 直接裁剪动作；
2. 使用 Tanh 压缩动作；
3. 使用有界概率分布。

直接裁剪实现简单，但实际执行动作与原始概率分布并不完全一致。更严谨的方法是使用 Tanh 压缩，并对变量变换产生的对数概率变化进行修正。

---

## 15. 数据采集与 On-policy 特性

PPO 是 **On-policy 算法**。

这意味着：

> 用于训练的数据必须来自当前策略或与当前策略非常接近的旧策略。

PPO 通常按照固定长度采集 rollout：

```yaml
rollout_steps: 1024 或 2048
```

一个 rollout 可以包含：

- 一个完整回合；
- 多个短回合；
- 一个尚未自然结束的回合片段。

每条样本至少需要保存：

```text
state
action
reward
value
old_log_prob
terminated
truncated
next_state
```

其中：

- `state`：当前状态；
- `action`：执行动作；
- `reward`：即时奖励；
- `value`：采样时 Critic 对当前状态的价值预测；
- `old_log_prob`：采样策略选择当前动作的对数概率；
- `terminated`：是否自然终止；
- `truncated`：是否因外部限制而截断；
- `next_state`：下一状态。

PPO 不像 DQN 那样长期使用 Replay Buffer。同一批 rollout 可以训练多个 epoch，但训练完成后通常丢弃，并使用最新策略重新采样。

---

## 16. 自然终止与外部截断

计算 GAE 和价值目标时，必须区分自然终止和外部截断。

### 16.1 自然终止

自然终止表示任务在环境语义上已经结束，例如：

- 成功完成任务；
- 任务失败；
- 进入吸收状态。

此时不应估计终止状态之后的未来价值：

\[
V(s_{t+1})=0
\]

因此：

\[
\delta_t
=
r_t-V(s_t)
\]

---

### 16.2 外部截断

外部截断表示任务本身尚未结束，只是由于外部条件停止，例如：

- 达到单回合最大步数；
- 达到仿真时间上限；
- 达到固定 rollout 长度；
- 训练程序主动截断轨迹。

若下一状态仍具有后续价值，应使用 Critic 进行 bootstrap：

\[
\delta_t
=
r_t
+
\gamma V(s_{t+1})
-
V(s_t)
\]

如果错误地将外部截断视为自然终止，会系统性低估截断状态的价值。

---

## 17. 完整训练流程

### 17.1 初始化阶段

初始化：

- Actor 网络参数 \(\theta\)；
- Critic 网络参数 \(\phi\)；
- 优化器；
- 环境；
- rollout buffer；
- PPO 超参数。

### 17.2 数据采集阶段

使用当前策略与环境交互：

1. 获取当前状态 \(s_t\)；
2. Actor 输出动作分布；
3. 从动作分布中采样动作 \(a_t\)；
4. 保存旧动作对数概率；
5. Critic 计算并保存状态价值；
6. 环境执行动作；
7. 保存奖励、下一状态和终止信息；
8. 重复直到收集足够的 rollout 数据。

### 17.3 优势与回报计算阶段

从 rollout 末尾向前计算：

\[
\delta_t
=
r_t
+
\gamma m_tV(s_{t+1})
-
V(s_t)
\]

\[
\hat A_t
=
\delta_t
+
\gamma\lambda m_t\hat A_{t+1}
\]

\[
\hat R_t
=
\hat A_t
+
V(s_t)
\]

然后对优势进行标准化。

### 17.4 参数更新阶段

将 rollout 数据划分为多个 minibatch，并对同一批数据更新若干 epoch。

每个 minibatch 执行：

1. 重新计算当前策略的动作对数概率；
2. 计算新旧策略概率比；
3. 计算未截断代理目标；
4. 计算截断代理目标；
5. 计算 Actor 损失；
6. 计算 Critic 损失；
7. 计算策略熵；
8. 合成总损失；
9. 执行反向传播；
10. 进行梯度裁剪；
11. 更新网络参数。

完成所有 update epoch 后，丢弃当前 rollout，并使用更新后的策略重新采样。

---

## 18. PPO 训练伪代码

```text
初始化 Actor 参数 θ
初始化 Critic 参数 φ
初始化优化器

for iteration = 1, 2, ..., N do:

    清空 rollout buffer

    for t = 1, 2, ..., rollout_steps do:

        获取当前状态 s_t

        使用 Actor 构造动作分布 π_θ(·|s_t)

        从动作分布中采样动作：
            a_t ~ π_θ(·|s_t)

        记录旧动作对数概率：
            old_log_prob_t = log π_θ(a_t|s_t)

        使用 Critic 估计状态价值：
            value_t = V_φ(s_t)

        环境执行动作：
            s_{t+1}, r_t, terminated_t, truncated_t = env.step(a_t)

        将以下数据写入 rollout buffer：
            s_t
            a_t
            r_t
            old_log_prob_t
            value_t
            terminated_t
            truncated_t
            s_{t+1}

        若 terminated_t 或 truncated_t：
            重置环境
        否则：
            s_t ← s_{t+1}

    估计 rollout 末尾状态价值

    从后向前计算：
        TD 误差 δ_t
        GAE 优势 A_t
        回报目标 R_t

    标准化优势 A_t

    for epoch = 1, 2, ..., update_epochs do:

        随机打乱 rollout 数据

        将 rollout 划分为多个 minibatch

        for each minibatch do:

            使用当前 Actor 重新计算：
                new_log_prob
                entropy

            使用当前 Critic 重新计算：
                new_value

            计算概率比：
                ratio = exp(new_log_prob - old_log_prob)

            计算未截断目标：
                surrogate_1 = ratio × advantage

            计算截断目标：
                surrogate_2
                = clip(ratio, 1-ε, 1+ε) × advantage

            计算 Actor 损失：
                actor_loss
                = -mean(min(surrogate_1, surrogate_2))

            计算 Critic 损失：
                value_loss
                = 0.5 × mean((new_value - return_target)^2)

            计算总损失：
                total_loss
                = actor_loss
                + value_coef × value_loss
                - entropy_coef × entropy

            优化器梯度清零

            反向传播

            梯度裁剪

            优化器更新参数
```

---

## 19. 常用超参数

| 超参数 | 含义 | 常见范围 | 推荐初值 |
|---|---|---:|---:|
| `learning_rate` | 学习率 | \(10^{-5}\sim10^{-3}\) | \(3\times10^{-4}\) |
| `gamma` | 折扣因子 | \(0.95\sim0.999\) | 0.99 |
| `gae_lambda` | GAE 参数 | \(0.90\sim0.98\) | 0.95 |
| `clip_epsilon` | PPO 截断范围 | \(0.1\sim0.3\) | 0.2 |
| `rollout_steps` | 每轮采样步数 | 512～4096 | 2048 |
| `minibatch_size` | 小批量大小 | 32～256 | 64 |
| `update_epochs` | 每批数据更新轮数 | 3～10 | 10 |
| `value_coef` | 价值损失系数 | 0.25～1.0 | 0.5 |
| `entropy_coef` | 熵系数 | 0～0.02 | 0.01 |
| `max_grad_norm` | 梯度裁剪阈值 | 0.5～10 | 0.5 |
| `hidden_dim` | 隐藏层维度 | 64～512 | 128 或 256 |

这些参数并不存在对所有任务都最优的固定值，需要根据状态维度、动作空间、奖励尺度和环境复杂度调整。

---

## 20. 训练指标

### 20.1 Episode Return

回合累计折扣奖励为：

\[
G_0
=
\sum_{t=0}^{T-1}
\gamma^t r_t
\]

应观察平均回报、回报方差、滑动平均以及不同随机种子下的表现。

---

### 20.2 Actor Loss

Actor loss 反映当前 minibatch 对策略更新的贡献。

Actor loss 接近零不一定表示策略已经最优，也可能表示：

- 优势整体较小；
- 新旧策略差异较小；
- 大量样本被 clip；
- 正负优势相互抵消。

---

### 20.3 Value Loss

Value loss 反映 Critic 对回报目标的拟合误差。

若长期过大，可能说明：

- 奖励尺度过大；
- Critic 学习率不合适；
- 状态信息不足；
- 回报方差过高；
- Critic 网络容量不足；
- bootstrap 或 GAE 计算错误。

---

### 20.4 Entropy

Entropy 反映策略随机性。

正常情况下，训练初期熵较高，随着策略逐渐收敛，熵通常缓慢下降。

如果熵快速接近零，可能表示策略过早确定化。

---

### 20.5 Approximate KL Divergence

新旧策略之间的近似 KL 散度可以写为：

\[
D_{\mathrm{KL}}
\approx
\mathbb{E}_t
\left[
\log\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
-
\log\pi_\theta(a_t|s_t)
\right]
\]

其作用是衡量新旧策略之间的变化程度：

- KL 过大：更新过于激进；
- KL 长期接近零：更新可能过弱。

部分实现会设置目标 KL。当近似 KL 超过阈值时，提前停止当前批次的后续更新。

---

### 20.6 Clip Fraction

Clip Fraction 表示概率比超出截断范围的样本比例：

\[
\operatorname{clipfrac}
=
\frac{1}{N}
\sum_t
\mathbf{1}
\left(
|r_t-1|>\epsilon
\right)
\]

Clip Fraction 过高通常说明：

- 学习率过大；
- update epoch 过多；
- minibatch 过小；
- 优势值异常；
- 策略更新幅度过大。

---

### 20.7 Explained Variance

Critic 的解释方差定义为：

\[
\operatorname{EV}
=
1-
\frac{
\operatorname{Var}(\hat R-V)
}{
\operatorname{Var}(\hat R)
}
\]

其含义为：

- 接近 \(1\)：Critic 拟合较好；
- 接近 \(0\)：Critic 预测接近常数基线；
- 小于 \(0\)：Critic 的预测可能比直接使用回报均值更差。

---

## 21. 算法优点与局限

### 21.1 主要优点

1. **训练稳定性较好**  
   截断目标限制策略变化幅度，降低单次更新破坏已有策略的风险。

2. **实现复杂度适中**  
   不需要像 TRPO 那样计算二阶导数、共轭梯度和线搜索。

3. **支持离散与连续动作空间**  
   只需改变 Actor 输出的概率分布形式。

4. **能够有限重复使用当前批次数据**  
   同一批 rollout 可以进行多个 epoch 的 minibatch 更新。

5. **容易进行并行采样**  
   可以同时运行多个环境，提高数据采集效率。

6. **适用范围广**  
   可用于机器人控制、资源调度、游戏决策和连续控制等任务。

### 21.2 主要局限

1. **样本效率低于典型 Off-policy 算法**；
2. **对奖励设计较敏感**；
3. **超参数之间存在耦合**；
4. **不能保证获得全局最优策略**；
5. **Critic 误差会影响 Actor**；
6. **高维组合动作仍然困难**。

---

## 22. PPO 与其他算法对比

### 22.1 PPO 与 DQN

| 对比项 | PPO | DQN |
|---|---|---|
| 算法类型 | 策略梯度、Actor-Critic | 值函数方法 |
| 学习对象 | 策略概率和状态价值 | 动作价值 \(Q(s,a)\) |
| 数据类型 | On-policy | Off-policy |
| 经验回放 | 不长期使用 Replay Buffer | 使用 Replay Buffer |
| 探索机制 | 随机策略和熵正则化 | \(\epsilon\)-greedy |
| 动作空间 | 支持离散和连续动作 | 主要适用于离散动作 |
| 稳定机制 | 概率比截断 | 目标网络和经验回放 |
| 输出含义 | 每个动作的选择概率 | 每个动作的价值估计 |

DQN 的基本思想是：

> 估计每个动作的长期价值，并选择价值最大的动作。

PPO 的基本思想是：

> 直接学习动作概率分布，并限制策略每次更新的幅度。

---

### 22.2 PPO 与 A2C

A2C 同样采用 Actor-Critic 架构，但通常直接使用策略梯度目标：

\[
L^{\mathrm{A2C}}_{\mathrm{actor}}
=
-
\mathbb{E}_t
\left[
\log\pi_\theta(a_t|s_t)\hat A_t
\right]
\]

A2C 没有显式限制新旧策略之间的变化。

PPO 在 Actor-Critic 基础上增加了：

- 新旧策略概率比；
- Clip 截断机制；
- 对当前批次数据进行多轮更新的能力。

因此，PPO 通常比普通 A2C 更稳定。

---

### 22.3 PPO 与 TRPO

TRPO 通过 KL 散度显式约束策略更新：

\[
\max_\theta
\mathbb{E}_t
\left[
r_t(\theta)\hat A_t
\right]
\]

满足：

\[
\mathbb{E}_t
\left[
D_{\mathrm{KL}}
\left(
\pi_{\theta_{\mathrm{old}}}
\|
\pi_\theta
\right)
\right]
\le\delta
\]

TRPO 的约束更严格，但实现复杂，需要：

- 二阶近似；
- 共轭梯度；
- Fisher 信息矩阵相关计算；
- 线搜索。

PPO 使用一阶梯度和截断目标近似实现近端策略更新，计算成本和实现复杂度更低。

---

## 23. 常见实现错误

### 23.1 长期使用过期轨迹

PPO 是 On-policy 算法。若反复使用很久以前策略采集的数据，新旧策略概率比会失去合理意义。

### 23.2 未保存旧动作对数概率

采样时必须保存：

\[
\log\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
\]

不能在参数更新后，再使用当前网络重新构造旧概率。

### 23.3 概率比方向错误

正确形式为：

\[
r_t
=
\frac{
\pi_\theta(a_t|s_t)
}{
\pi_{\theta_{\mathrm{old}}}(a_t|s_t)
}
\]

对应代码逻辑：

```text
ratio = exp(new_log_prob - old_log_prob)
```

### 23.4 旧数据没有从计算图中分离

以下数据应作为固定训练目标使用：

- `old_log_prob`；
- `old_value`；
- `advantage`；
- `return_target`。

### 23.5 自然终止与外部截断混淆

自然终止通常不进行 bootstrap；外部截断若状态仍可继续演化，通常应使用下一状态价值进行 bootstrap。

### 23.6 GAE 跨回合传播

GAE 递推不能跨越自然终止边界。

### 23.7 多维连续动作的对数概率未求和

对于多维独立高斯动作，联合对数概率必须在动作维度求和。

### 23.8 奖励尺度过大

奖励绝对值过大可能导致：

- 优势值过大；
- Critic 损失爆炸；
- 梯度异常；
- 策略更新过快；
- 出现 NaN 或 Inf。

### 23.9 Update Epoch 过多

Update epoch 过多会使当前策略逐渐偏离采样策略，导致 KL 散度和 Clip Fraction 增大。

### 23.10 只观察总奖励

奖励上升不一定意味着任务真实性能改善。还应监控成功率、任务完成时间、违规次数、回合长度和其他业务指标。

---

## 24. 推荐基础配置

```yaml
algorithm: PPO-Clip

gamma: 0.99
gae_lambda: 0.95
clip_epsilon: 0.20

learning_rate: 0.0003
rollout_steps: 2048
minibatch_size: 64
update_epochs: 10

value_coef: 0.5
entropy_coef: 0.01
max_grad_norm: 0.5

hidden_layers: 2
hidden_dim: 128
activation: Tanh

advantage_normalization: true
optimizer: Adam
```

这组参数仅适合作为初始配置，不代表所有环境下的最优设置。

---

## 25. 训练异常排查顺序

当 PPO 无法收敛或训练不稳定时，建议依次检查：

1. 环境状态转移是否正确；
2. 奖励函数是否符合任务目标；
3. 自然终止和外部截断是否区分；
4. GAE 是否在回合边界正确停止递推；
5. `old_log_prob` 是否在采样阶段正确保存；
6. 概率比方向是否正确；
7. 优势和回报目标是否从计算图中分离；
8. 多维动作对数概率是否正确求和；
9. 学习率是否过大；
10. update epoch 是否过多；
11. reward、value、advantage 是否存在异常值；
12. Approximate KL 是否过大；
13. Clip Fraction 是否过高；
14. Entropy 是否过早接近零；
15. 梯度和网络参数是否出现 NaN 或 Inf。

在确认算法实现正确之前，不应仅通过不断修改超参数尝试解决问题。

---

## 26. 总结

PPO 的训练过程可以归纳为以下步骤：

1. Actor 根据状态输出动作概率分布；
2. Critic 估计当前状态价值；
3. 使用当前策略与环境交互；
4. 保存状态、动作、奖励、旧对数概率和旧价值；
5. 使用 TD 误差和 GAE 计算优势；
6. 根据优势构造 Critic 的回报目标；
7. 使用新旧策略概率比衡量策略变化；
8. 使用 PPO-Clip 限制策略更新幅度；
9. 使用价值损失更新 Critic，使用熵正则化维持探索；
10. 完成有限次 minibatch 更新后丢弃旧数据，并重新采样。

PPO 的核心不是简单地提高高奖励动作的概率，而是：

> 根据动作相对于当前价值基线的优势调整策略，并在新策略不显著偏离旧策略的条件下持续优化期望累计回报。

最终，PPO 通过 Actor、Critic、GAE、重要性采样和 Clip 截断机制的协同作用，实现相对稳定且易于实现的策略优化。
