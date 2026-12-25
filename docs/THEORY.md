# Simulation and analysis theory / 仿真与分析原理

This guide uses the engine's reduced units ($k_B=1$). $d$ is the number of active dimensions and $V$ is box area in 2D or volume in 3D.

本文采用引擎的约化单位（$`k_B=1`$）。$`d`$ 为有效维数，$`V`$ 在二维中为盒面积，在三维中为盒体积。

## Force evaluation / 力的计算

With $`\mathbf r_{ij}=\mathbf x_i-\mathbf x_j`$, the periodic boundary applies $`\Delta x_\alpha\gets\Delta x_\alpha-L_\alpha\mathrm{round}(\Delta x_\alpha/L_\alpha)`$ along each active axis. For a radial potential, the chain rule gives

设 $`\mathbf r_{ij}=\mathbf x_i-\mathbf x_j`$。周期边界在每个有效轴应用最小镜像约定 $`\Delta x_\alpha\gets\Delta x_\alpha-L_\alpha\mathrm{round}(\Delta x_\alpha/L_\alpha)`$。对径向势能应用链式法则可得

```math
\mathbf F_{ij} = -\nabla_i U(r) = f(r)\frac{\mathbf r_{ij}}{r},\qquad
f(r) = -\frac{dU}{dr}.
```

Positive $f$ is repulsive. Each traversal of a directed pair adds $U/2$ to the particle energy and $rf/2$ to the reported virial. This counts each symmetric pair once when summed. Candidate pairs come from the particle's cell and adjacent cells. Choose a minimum grid size at least as large as the physical cutoff for finite-range interactions. For unbounded potentials, the grid limits the evaluated neighborhood and does not impose a sharp spherical cutoff.

$f>0$ 表示排斥。遍历每个有向粒子对时，势能累计 $U/2$，维里量累计 $rf/2$。对称粒子对汇总后只计一次。候选粒子来自本格及相邻格。对有限程相互作用，最小网格尺寸应至少覆盖物理截断半径。无界势的实际计算范围受网格邻域限制，没有统一的球形截断面。

Sources / 源码：[CPU grid and force accumulation](../crates/hive-core/src/cpu_sim/forces.rs), [grid dimensions](../crates/hive-core/src/config/spatial.rs), [WGSL force pass](../crates/hive-gpu/src/shaders/forces_and_step.wgsl).

### Radial potentials / 径向势

The table gives nominal expressions inside each potential's active range. Both backends guard short distances, powers and exponentials. They also clip each radial force term and cap the final force vector. With guards or force caps active, the reported energy and the applied force can cease to be exact derivatives of each other.

表中为各势在有效区间内的标称公式。两套后端都对短距离、幂和指数加保护，并逐项限制径向力，再限制合力模长。保护或限幅生效时，记录的势能与实际施加的力可能不再严格互为导数。

| Potential / 势 | Energy / 势能 $U(r)$ | Radial force / 径向力 $f(r)$ |
| --- | --- | --- |
| Lennard–Jones | $4\epsilon(s^{12}-s^6)$, $s=\sigma/r$ | $24\epsilon(2s^{12}-s^6)/r$ |
| Morse | $D_e[(1-y)^2-1]$, $y=e^{-a(r-r_e)}$ | $-2aD_ey(1-y)$ |
| WCA | $U_{\rm LJ}+\epsilon$ below / 低于 $2^{1/6}\sigma$, zero elsewhere / 其余为零 | $f_{\rm LJ}$ below cutoff / 截断半径内，zero elsewhere / 其余为零 |
| Yukawa | $S e^{-\kappa r}/r - U_{\rm shift}$ | $(S e^{-\kappa r}/r)(1/r+\kappa)$ |
| Buckingham | $A e^{-Br}-C/r^6$ | $AB e^{-Br}-6C/r^7$ |
| Harmonic / 谐势 | $k(r-r_0)^2/2$ | $-k(r-r_0)$ |
| Mie | $C_{nm}\epsilon(s^n-s^m)$ | $C_{nm}\epsilon(ns^n-ms^m)/r$ |
| Gaussian / 高斯 | $A e^{-(r-r_0)^2/(2\sigma^2)}$ | $(r-r_0)U(r)/\sigma^2$ |
| Simplified Tersoff / 简化 Tersoff | $f_c(r)[A e^{-\lambda_1r}-b(z_i)B e^{-\lambda_2r}]$ | $-\partial_r U(r,z_i)$ at fixed / 固定 $z_i$ |

For LJ, $ds/dr=-s/r$ gives the listed force directly. For WCA, the cutoff is the LJ minimum, so both the shifted energy and force reach zero there. Positive Yukawa or harmonic cutoffs zero both values beyond the cutoff. Yukawa subtracts $U_{\rm shift}=Se^{-\kappa r_c}/r_c$ inside; its force can still jump. The harmonic cutoff is an unshifted truncation. $C_{nm}=\frac{n}{n-m}(\frac{n}{m})^{m/(n-m)}$ is the Mie normalization. Below a positive Buckingham guard radius $r_m$, the code replaces the energy with $U(r_m)+F_0(r_m-r)+250(r_m-r)^2$, where $F_0=\max(f(r_m),10)$. The energy is continuous at the join, and its derivative is continuous when $f(r_m)\ge10$.

对 LJ，代入 $ds/dr=-s/r$ 即得表中的力。WCA 在 LJ 势能极小点截断，平移后的势能和力都在截断处归零。Yukawa 和谐势设置正截断半径后，截断以外的势能和力均为零。Yukawa 在截断以内减去 $U_{\rm shift}=Se^{-\kappa r_c}/r_c$，但力仍可能跳变。谐势直接截断且无平移。Mie 归一化系数为 $C_{nm}=\frac{n}{n-m}(\frac{n}{m})^{m/(n-m)}$。在 Buckingham 短距保护半径 $r_m>0$ 以内，势能替换为 $U(r_m)+F_0(r_m-r)+250(r_m-r)^2$，其中 $F_0=\max(f(r_m),10)$。拼接处势能连续，在 $f(r_m)\ge10$ 时导数也连续。

Tersoff uses $b(z)=(1+(\beta z)^n)^{-1/(2n)}$. The coordination $z_i=\sum_j f_c(r_{ij})$ uses the simulation-wide cutoff parameters. The pair potential can specify its own cutoff. For $R-D<r<R+D$, $f_c(r)=[1-\sin(\pi(r-R)/(2D))]/2$, with plateaus 1 and 0 on the inside and outside. Force evaluation differentiates the radial term with $z_i$ held fixed. Opposite directions can therefore give unequal forces when coordination differs.

Tersoff 采用 $`b(z)=(1+(\beta z)^n)^{-1/(2n)}`$。配位数 $`z_i=\sum_j f_c(r_{ij})`$ 使用全局截断参数，粒子对势可以有单独的截断参数。在 $`R-D<r<R+D`$ 内，$`f_c(r)=[1-\sin(\pi(r-R)/(2D))]/2`$，内外两侧分别为 1 与 0。求径向导数时固定 $`z_i`$，因此两端配位数不同时，两个方向算出的力模长可能不同。

The external-force terms are $m\mathbf g$, $q_{\rm eff}\mathbf E$, $q_{\rm eff}(\mathbf v\times\mathbf B)$, a vortex around the $z$ axis, and $-k(\mathbf x-\mathbf c)$ for a harmonic trap. Electric and magnetic fields use $q_{\rm eff}=q$ when $|q|>10^{-6}$ and $q_{\rm eff}=1$ otherwise. Gravity, the electric field and the trap contribute $-m\mathbf g\cdot\mathbf x$, $-q_{\rm eff}\mathbf E\cdot\mathbf x$ and $k\lVert\mathbf x-\mathbf c\rVert^2/2$ to energy, respectively. The vortex adds tangential and radial components in the $xy$ plane without recording a potential energy.

外力包括重力 $`m\mathbf g`$、电场力 $`q_{\rm eff}\mathbf E`$、磁场力 $`q_{\rm eff}(\mathbf v\times\mathbf B)`$、绕 $`z`$ 轴的涡旋，以及谐势阱力 $`-k(\mathbf x-\mathbf c)`$。电场和磁场在 $`|q|>10^{-6}`$ 时用 $`q_{\rm eff}=q`$，否则用 $`q_{\rm eff}=1`$。重力、电场和谐势阱分别记录势能 $`-m\mathbf g\cdot\mathbf x`$、$`-q_{\rm eff}\mathbf E\cdot\mathbf x`$ 和 $`k\lVert\mathbf x-\mathbf c\rVert^2/2`$。涡旋在 $`xy`$ 平面施加切向和径向力，无对应的势能记录。

Sources / 源码：[Rust potentials](../crates/hive-core/src/potentials/mod.rs), [WGSL potentials](../crates/hive-gpu/src/shaders/forces_and_step.wgsl), [coordination kernel](../crates/hive-gpu/src/shaders/local_count.wgsl).

### Stillinger–Weber / Stillinger–Weber 势

For one parameter set, the radial term is $\epsilon A[B(r/\sigma)^{-p}-(r/\sigma)^{-q}]\exp[\sigma/(r-a\sigma)]$. For apex $i$, let $\mathbf u=\mathbf x_j-\mathbf x_i$, $\mathbf v=\mathbf x_k-\mathbf x_i$, $r_u=\lVert\mathbf u\rVert$, $r_v=\lVert\mathbf v\rVert$, and $c=\hat{\mathbf u}\cdot\hat{\mathbf v}$. Both arms must be below $r_c=a\sigma$. The angular term and one arm gradient follow from the product rule.

对一组统一参数，径向项为 $`\epsilon A[B(r/\sigma)^{-p}-(r/\sigma)^{-q}]\exp[\sigma/(r-a\sigma)]`$。以 $`i`$ 为顶点，定义 $`\mathbf u=\mathbf x_j-\mathbf x_i`$，$`\mathbf v=\mathbf x_k-\mathbf x_i`$，$`r_u=\lVert\mathbf u\rVert`$，$`r_v=\lVert\mathbf v\rVert`$，$`c=\hat{\mathbf u}\cdot\hat{\mathbf v}`$。两条臂都须在 $`r_c=a\sigma`$ 内。通过乘积法则可得角势与其中一条臂的梯度。

```math
C=\epsilon\lambda\exp\!\left(\frac{\gamma\sigma}{r_u-r_c}+\frac{\gamma\sigma}{r_v-r_c}\right),\qquad
U_3=C(c-c_0)^2,
```

```math
\nabla_{\mathbf u}U_3
=-U_3\frac{\gamma\sigma}{(r_u-r_c)^2}\hat{\mathbf u}
+2C(c-c_0)\frac{\hat{\mathbf v}-c\hat{\mathbf u}}{r_u}.
```

The other gradient exchanges the two arms. $\mathbf F_j=-\nabla_{\mathbf u}U_3$, $\mathbf F_k=-\nabla_{\mathbf v}U_3$, and $\mathbf F_i=-(\mathbf F_j+\mathbf F_k)$, so these three forces sum to zero before clipping. Each particle gets $U_3/3$. The virial contribution is $\mathbf u\cdot\mathbf F_j+\mathbf v\cdot\mathbf F_k$. CPU precomputes arm terms, while GPU collects neighboring arms and has a grid traversal fallback for dense neighborhoods. Species-specific rules are packed in a symmetric pair table using the first two names of a triplet declaration. Use one global parameter set for a consistent angular model across backends. Arbitrary mixed triplet parameterization is currently unsupported.

对调两条臂即可得到另一梯度。$`\mathbf F_j=-\nabla_{\mathbf u}U_3`$，$`\mathbf F_k=-\nabla_{\mathbf v}U_3`$，$`\mathbf F_i=-(\mathbf F_j+\mathbf F_k)`$，因此限幅前的三粒子合力为零。每个粒子分得 $`U_3/3`$，维里贡献为 $`\mathbf u\cdot\mathbf F_j+\mathbf v\cdot\mathbf F_k`$。CPU 预计算各臂的项，GPU 缓存邻居，在高密度时回退到网格遍历。物种专用规则只使用三元组声明中的前两个名称打包到对称粒子对参数表。跨后端使用统一的角势时，请采用一套全局参数。目前不支持为任意混合物种三元组独立指定参数。

Sources / 源码：[analytic SW gradient](../crates/hive-core/src/potentials/three_body.rs), [CPU SW accumulation](../crates/hive-core/src/cpu_sim/forces.rs), [GPU SW evaluation](../crates/hive-gpu/src/shaders/forces_and_step.wgsl), [rule packing](../crates/hive-core/src/config/gpu_pack/pair_table.rs).

## Integration, temperature control and reactions / 时间积分、温度控制与反应

Velocity Verlet uses a half-kick, drift, and half-kick with the force evaluated at the new positions. For position-dependent conservative forces and inactive numerical guards, this is second-order and symplectic. The engine also supports external gravity, electric and magnetic fields, a vortex, and a harmonic trap. Reflective walls fold a step's overshoot into a period of twice the axis length and set the normal velocity according to the resulting reflection parity. A remainder operation is used only for long overshoots. This is applied after the drift (after both half-drifts in BAOAB). Soft walls apply WCA from both faces of each active axis at distance offset $0.1$, and clamp positions into the box. A magnetic force gives $\mathbf v\cdot(\mathbf v\times\mathbf B)=0$ in the equations of motion. An explicit time step with a velocity-dependent force can still change kinetic energy.

速度 Verlet 依次做半步速度更新、整步位置更新，再用新位置求力并完成第二个半步速度更新。在保守力仅依赖位置且数值保护未触发时，该方法是二阶辛积分。引擎也支持重力、电场、磁场、涡旋和谐势阱。反射边界以盒边长的两倍为周期折回越界距离，并按镜面反射的奇偶性调整法向速度。只有大幅越界才用取余运算。该处理在位置更新完毕后执行，BAOAB 中即两个半步位置更新之后。软墙在每个有效方向的两个盒面施加距离偏移为 $0.1$ 的 WCA 力，并把粒子限制在盒内。运动方程中的磁力满足 $\mathbf v\cdot(\mathbf v\times\mathbf B)=0$，但含速度依赖力的显式时间步仍可能改变动能。

```math
\mathbf v_{1/2}=\mathbf v_n+\frac{\Delta t}{2m}\mathbf F_n,\qquad
\mathbf x_{n+1}=\mathbf x_n+\Delta t\mathbf v_{1/2},\qquad
\mathbf v_{n+1}=\mathbf v_{1/2}+\frac{\Delta t}{2m}\mathbf F_{n+1}.
```

BAOAB splits the drift into two half-steps around an Ornstein–Uhlenbeck velocity update. The code uses $`c=e^{-\mathrm{clamp}(\gamma\Delta t,0,40)}`$ and $`T_*=\texttt{targetVelocity}/d`$. Independent standard normal components $`\boldsymbol\eta`$ are generated from the simulation seed, step and persistent particle ID using PCG hashing and Box–Muller. Seed and step are first hashed into one key, so runs with neighboring seeds draw unrelated numbers. The minimizer instead moves by $`\mathbf F\Delta t/m`$, caps its length at $`\min(v_{\max}\Delta t,\texttt{minGridSize}/4)`$ (with a numerical floor on $`v_{\max}`$), and clears velocity. It is a capped descent step without a line search.

BAOAB 在两个半步位置更新之间执行一次 Ornstein–Uhlenbeck 速度更新。代码使用 $`c=e^{-\mathrm{clamp}(\gamma\Delta t,0,40)}`$，$`T_*=\texttt{targetVelocity}/d`$。标准正态向量 $`\boldsymbol\eta`$ 由模拟种子、步数和粒子的持久 ID 经 PCG 哈希与 Box–Muller 生成。种子与步数先哈希成一个密钥，因此相邻种子的运行使用互不相关的随机数。最小化模式以 $`\mathbf F\Delta t/m`$ 更新位置，位移模长上限为 $`\min(v_{\max}\Delta t,\texttt{minGridSize}/4)`$（$`v_{\max}`$ 有数值下限），并将速度置零。这个限幅下降步骤不做线搜索。

```math
\mathbf v\gets c\mathbf v + \sqrt{(1-c^2)T_*/m}\,\boldsymbol\eta.
```

Under Velocity Verlet, the Langevin thermostat applies this update at the end of the step. Berendsen rescales according to the unweighted mean squared speed $`\overline{v^2}`$ using $`\lambda=\sqrt{\max(1+\Delta t\,s[\texttt{targetVelocity}/\max(\overline{v^2},0.1)-1],0.01)}`$. The simplified Nosé–Hoover thermostat instead updates $`\xi\gets\mathrm{clamp}(\xi+\Delta t(2K-dNT_*)/Q,-10,10)`$ with $`Q=\max(10dN\max(T_*,0.05),1)`$ and scales by $`e^{\mathrm{clamp}(-\xi\Delta t,-0.5,0.5)}`$. In BAOAB and Nosé–Hoover, $`\texttt{targetVelocity}=dT_*`$ sets a unit-mass speed scale. The expected squared speed at this temperature for a species of mass $`m_s`$ is $`dT_*/m_s`$.

在速度 Verlet 中，Langevin 控温在步末执行同一更新。Berendsen 根据不加质量权重的均方速率 $`\overline{v^2}`$ 缩放速度，系数为 $`\lambda=\sqrt{\max(1+\Delta t\,s[\texttt{targetVelocity}/\max(\overline{v^2},0.1)-1],0.01)}`$。简化的 Nosé–Hoover 方法更新 $`\xi\gets\mathrm{clamp}(\xi+\Delta t(2K-dNT_*)/Q,-10,10)`$，其中 $`Q=\max(10dN\max(T_*,0.05),1)`$，再以 $`e^{\mathrm{clamp}(-\xi\Delta t,-0.5,0.5)}`$ 缩放速度。在 BAOAB 和 Nosé–Hoover 中，$`\texttt{targetVelocity}=dT_*`$ 对应单位质量下的标度，质量为 $`m_s`$ 的物种在该温度下的理论均方速率为 $`dT_*/m_s`$。

Pair reactions test the species, distance and, when configured, the relative kinetic energy $K_{\rm rel}=\lVert\mathbf v_i-\mathbf v_j\rVert^2/[2(1/m_i+1/m_j)]$, then sample the probability. Conversion changes the species-dependent parameters while keeping the current velocity. Conversions can change mass and interaction energy, so the reaction operator is a sandbox rule rather than a microcanonical reaction integrator.

粒子对反应检查物种、距离及可选的相对动能阈值 $K_{\rm rel}=\lVert\mathbf v_i-\mathbf v_j\rVert^2/[2(1/m_i+1/m_j)]$，再按概率采样。转化更新物种相关参数并保留当前速度。由于质量和相互作用能可能改变，该规则用于交互式仿真，不能保证微正则条件。

Runtime force-field parameter edits refresh forces, energies and virial at the existing positions before the next half-kick. Changes limited to thermostat targets or step size do not trigger another force evaluation.

实时力场参数修改后，引擎在原有位置重新计算力、势能和维里，使下一步的首次半步速度更新使用新力。仅修改控温目标或时间步长时，无需重复计算力。

Sources / 源码：[CPU integration and reactions](../crates/hive-core/src/cpu_sim/integrator.rs), [GPU drift](../crates/hive-gpu/src/shaders/verlet_half.wgsl), [GPU kick](../crates/hive-gpu/src/shaders/forces_and_step.wgsl), [GPU thermostat](../crates/hive-gpu/src/shaders/reduce_stats.wgsl), [GPU reactions](../crates/hive-gpu/src/shaders/reactions.wgsl).

## Constant pressure / 恒压

With `simulation.barostat: cellRescale` the box volume fluctuates around the value that belongs to `targetPressure` $P_0$. Every `barostatEvery` steps the code proposes a new $`\lambda=\sqrt V`$ with the isotropic stochastic cell rescaling step of [Bernetti and Bussi (2020)](https://doi.org/10.1063/5.0020514). For $\lambda$ the noise amplitude is constant. With $\Delta$ the time between two moves, $\beta_T$ = `compressibility`, $\tau_p$ = `barostatTau`, and a standard normal number $\eta$,

设置 `simulation.barostat: cellRescale` 后，盒子体积围绕 `targetPressure`（$P_0$）对应的数值涨落。每隔 `barostatEvery` 步，程序按 [Bernetti 与 Bussi（2020）](https://doi.org/10.1063/5.0020514)的各向同性随机盒缩放为 $`\lambda=\sqrt V`$ 提出新值，该变量的噪声幅度为常数。$\Delta$ 为两次移动的时间间隔，$\beta_T$ 即 `compressibility`，$\tau_p$ 即 `barostatTau`，$\eta$ 为标准正态随机数。

```math
\lambda'=\lambda+\underbrace{\frac{\beta_T\Delta}{2\tau_p}\,\lambda\left(P-P_0+\frac{T_*}{2V}\right)}_{D(\lambda)}
+\sqrt{\frac{\beta_T T_*\Delta}{2\tau_p}}\;\eta .
```

All lengths are multiplied by $`\mu=(\lambda'/\lambda)^{2/d}`$ and all velocities by $\mu^{-1}$, so scaled positions and scaled momenta stay fixed. Their volume factors $V^N$ and $V^{-N}$ cancel, and $`dV=2\lambda\,d\lambda`$ leaves the density $`\rho(\lambda)\propto\lambda\exp\{-[K+U+P_0\lambda^2]/T_*\}`$. The code recomputes the forces in the new box and accepts the move with probability

所有长度乘以 $`\mu=(\lambda'/\lambda)^{2/d}`$，所有速度乘以 $\mu^{-1}$，约化坐标与约化动量保持不变。二者带来的体积因子 $V^N$ 与 $V^{-N}$ 相消，再由 $`dV=2\lambda\,d\lambda`$ 得到目标密度 $`\rho(\lambda)\propto\lambda\exp\{-[K+U+P_0\lambda^2]/T_*\}`$。程序在新盒子中重新计算力，并以下列概率接受移动。

```math
\min\left\{1,\;\frac{\lambda'}{\lambda}\exp\left[-\frac{\Delta K+\Delta U+P_0\Delta V}{T_*}
+\frac{(\lambda'-\lambda-D(\lambda))^2-(\lambda-\lambda'-D(\lambda'))^2}{2\sigma^2}\right]\right\},
\qquad \sigma^2=\frac{\beta_T T_*\Delta}{2\tau_p}.
```

A refused move restores the previous state exactly. The sampled volume distribution therefore does not depend on $\beta_T$, $\tau_p$ or the interval. These settings only decide how fast the box moves. $`|D|`$ is limited to 2% of $\lambda$ in both directions of the test. A move is refused when an edge would no longer exceed twice the longest interaction range. Unwrapped coordinates keep integrating the velocities and are not rescaled, so an MSD from a constant-pressure run excludes the breathing of the box.

移动被拒绝时恢复原状态，因此采样到的体积分布与 $\beta_T$、$\tau_p$ 和移动间隔无关，这些参数只决定盒子变化的快慢。正反两个方向都把 $`|D|`$ 限制在 $\lambda$ 的 2% 以内。若某条边不再大于最长作用距离的两倍，移动直接拒绝。展开坐标只累计速度的积分，不随盒子缩放，恒压运行的 MSD 不含盒子胀缩。

The rule needs periodic boundaries, an active thermostat, a finite cutoff for every interaction, and forces that are the full gradient of the energy. The validator refuses walls, external forces other than a magnetic field, and `tersoffSimple`. Use Langevin dynamics. Berendsen and the simplified Nosé–Hoover coupling do not sample a canonical distribution here, and the validator warns about them.

该方法要求周期边界、有效的控温器、每种相互作用都有有限截断，并且力是能量的完整梯度。校验会拒绝壁面、磁场以外的外力和 `tersoffSimple`。请使用 Langevin 动力学。此处的 Berendsen 与简化 Nosé–Hoover 不采样正则分布，校验会给出警告。

Sources / 源码：[proposal and acceptance](../crates/hive-core/src/barostat.rs), [CPU move](../crates/hive-core/src/cpu_sim/barostat.rs), [GPU move](../crates/hive-gpu/src/engine/barostat.rs), [validation](../crates/hive-core/src/yaml_compat/barostat_validation.rs).

## Measurements / 测量与统计

| Observable / 物理量 | Implementation / 实现 |
| --- | --- |
| Energy, temperature and pressure / 能量、温度和压强 | $`K=\sum_i m_iv_i^2/2`$, $`T=2K/(dN)`$, $`E=K+U`$, $`P=(2K+W)/(dV)`$. No center-of-mass subtraction from DOF or velocities. $`W`$ includes pair and angular contributions and omits wall and external-field stress. / 不从自由度或速度中扣除质心贡献。$`W`$ 包含成对和角势维里，不含壁面和外场应力。 [thermo.rs](../crates/hive-analytics/src/thermo.rs) |
| Speed distribution / 速率分布 | Histogram height is bin count divided by $N\Delta v$. The reference is a mixture weighted by particle counts in each mass group. With $\tau=T/m$, the expected density is $(v/\tau)e^{-v^2/(2\tau)}$ in 2D, and $\sqrt{2/\pi}v^2\tau^{-3/2}e^{-v^2/(2\tau)}$ in 3D. / 直方图高度为箱计数除以 $N\Delta v$，参考曲线按各质量群粒子数加权。 [velocity.rs](../crates/hive-analytics/src/velocity.rs) |
| Radial distribution / 径向分布 | The oriented-pair histogram is divided by $M(N/V)\Delta V_{\rm shell}$ for $M$ reference centers; $\Delta V_{\rm shell}=\pi(r_h^2-r_l^2)$ or $4\pi(r_h^3-r_l^3)/3$. Own-particle pairs are excluded, but normalization uses bulk density including the center, so finite-size ideal-gas levels can be below one. Up to 8,000 systematically sampled centers; use radii within half the shortest box length under periodic boundaries for complete shells. Nonperiodic boundaries have no edge correction. / 有向粒子对计数除以参考中心数、整体数密度和壳体面积或体积之积。排除自配对，归一化仍用整体密度，有限系统的理想气体基线可低于 1。系统抽样最多 8,000 个参考中心。周期盒的完整壳半径不超过最短边的一半，非周期盒无边缘校正。 [rdf.rs](../crates/hive-analytics/src/rdf.rs) |
| MSD and diffusion / 均方位移与扩散 | Match persistent particle IDs and average the squared unwrapped displacement from one reference time $t_0$. The displayed ratio is $\mathrm{MSD}/[2d(t-t_0)]$. The separate diffusion fit uses the retained slope divided by $2d$ and estimates $\alpha$ from $\log(\mathrm{MSD})$ versus $\log(t-t_0)$. / 用持久 ID 匹配粒子并相对单个参考时刻计算展开位移平方的均值。逐点扩散比值与拟合扩散系数不同，后者取保留时间窗内的线性斜率除以 $2d$，并可对双对数数据拟合指数 $\alpha$。 [msd.rs](../crates/hive-analytics/src/msd.rs), [stats.rs](../crates/hive-analytics/src/stats/mod.rs) |
| Order / 取向序 | 2D averages $e^{im\theta}$ for $m=4,6$. 3D averages the spherical harmonics $Y_{lm}$ and computes $q_l=[4\pi\sum_m\lvert\overline{Y_{lm}}\rvert^2/(2l+1)]^{1/2}$ for $l=4,6$. The automatic shell radius uses 1.30 times the median of nearest-neighbor estimates. Local magnitudes and global coherent averages answer different questions. / 二维平均 $e^{im\theta}$，三维平均球谐系数后求旋转不变量。自动壳半径为最近邻距离估计值的中位数乘以 1.30。局部模长反映邻壳形状，全局相干平均也受不同区域相对取向影响。 [order.rs](../crates/hive-analytics/src/order/mod.rs) |
| Coordination and structure factor / 配位数与结构因子 | Integrate $\rho g(r)$ over shells through the first RDF minimum for coordination. Transform $g(r)-1$ with the Lorch window $\sin(\pi r/R)/(\pi r/R)$, radial kernel $J_0(qr)$ in 2D or $\sin(qr)/(qr)$ in 3D and the dimensional shell measure to estimate $S(q)-1$. / 对第一极小值以内的 $\rho g(r)$ 做壳体积分估计配位数。对 $g(r)-1$ 加 Lorch 窗，乘相应维数的径向核和壳体测度积分得到 $S(q)-1$。 [stats.rs](../crates/hive-analytics/src/stats/mod.rs) |
| Density, clusters and bonds / 密度、聚类和键 | Slab density divides counts by slab area or volume. Segregation is the particle-weighted squared deviation of local species fractions from the global mixture, normalized to the pure-slab limit. DBSCAN expands spatial clusters and labels noise. Displayed bonds use configured proximity rules, independent of the force law. / 各薄层粒子数除以该层面积或体积得密度。分离度用粒子数加权的层内组成与整体组成的平方偏差，并以纯组分薄层的极限归一化。DBSCAN 扩展空间簇并标记噪声。显示用键由配置的距离规则决定，与力势独立。 [stats.rs](../crates/hive-analytics/src/stats/mod.rs), [clustering.rs](../crates/hive-analytics/src/clustering.rs), [bonds.rs](../crates/hive-analytics/src/bonds.rs) |

The statistics layer discards a configurable fraction of the first finite samples. The standard error of the mean is the larger of two estimates. The first averages adjacent samples in pairs again and again and takes the maximum across eligible blocking levels. The second sums the autocorrelation over five correlation times. This gives $`g`$ correlated samples per independent one, raised to $`g/[1-5(g-1)/n]`$ and at most $`n`$, because the mean of a run of $`n`$ samples follows its own fluctuations. The reported inefficiency is $`(\mathrm{SEM}/\mathrm{SEM}_{\rm naive})^2`$, and $`n`$ divided by it is the number of independent samples. The drift flag compares a least-squares slope with three times the error $`\sqrt{12s^2/m}\,e^{3/(m-3)}/\Delta t_{\rm span}`$, where $`s`$ is the scatter around a fitted parabola and $`m`$ the number of independent samples in it. The exponential follows the limit of Student's t distribution and stops at $`m=4`$. Runs with $`m`$ independent samples each disagree when split R-hat exceeds $`\max(1.05,\sqrt{1+8/m})`$.

统计层先丢弃开头一段可配置比例的有限值样本。均值的标准误取两种估计中的较大者。第一种递归地两两平均相邻样本，在符合块数要求的各层中取最大值。第二种在五个相关时间内对自相关求和，得到平均每个独立样本对应的相关样本数 $`g`$。由于 $`n`$ 个样本的均值会跟随自身涨落，再将其增大为 $`g/[1-5(g-1)/n]`$，但不超过 $`n`$。统计低效因子为 $`(\mathrm{SEM}/\mathrm{SEM}_{\rm naive})^2`$，$`n`$ 除以它即独立样本数。漂移标记把最小二乘斜率与误差 $`\sqrt{12s^2/m}\,e^{3/(m-3)}/\Delta t_{\rm span}`$ 的三倍作比较，其中 $`s`$ 是样本围绕拟合抛物线的离散，$`m`$ 是其中的独立样本数。指数因子近似 Student t 分布的界限，在 $`m=4`$ 处封顶。各次运行各有 $`m`$ 个独立样本时，split R-hat 超过 $`\max(1.05,\sqrt{1+8/m})`$ 才算不一致。

```math
\frac{C_V}{Nk_B}\Big|_{\rm NVT}=\frac d2+\frac{\mathrm{Var}(U)}{NT^2},
\qquad
\frac{C_V}{Nk_B}\Big|_{\rm NVE}
=\frac{d/2}{1-2\mathrm{Var}(K)/(dNT^2)}.
```

The first expression follows from differentiating the canonical mean energy with respect to temperature. The momenta do not depend on the positions, so their exact share $`d/2`$ replaces the noisy kinetic energy. The second uses the microcanonical kinetic fluctuation relation and is suppressed when its denominator approaches zero. Sample variances are divided by $`1-(g-1)/(n-1)`$, because correlated samples spread less than independent ones. The value is left out, with a reason in `cv_omitted_reason`, when that energy drifts, spreads much more over the whole run than over its later half, holds fewer than ten independent samples, or comes from Berendsen coupling, annealing or minimization. A thermostat label alone cannot establish equilibrium or ensemble validity. Energy clipping, reactions, driven fields, initialization and the retained sampling window affect interpretation.

第一个公式来自正则系综平均能量对温度的导数。动量与位置无关，因此用精确的 $`d/2`$ 代替带噪声的动能部分。第二个由微正则动能涨落关系得到，分母接近零时不报该值。相关样本的离散小于独立样本，故样本方差再除以 $`1-(g-1)/(n-1)`$。若所用能量仍在漂移、整段的离散远大于后半段、独立样本少于十个，或来自 Berendsen 控温、退火和最小化，则不给出数值，并在 `cv_omitted_reason` 中写明原因。控温方式的名称本身无法证明系统达到平衡或满足系综假设。力和速度限幅、反应、驱动外场、初始条件与保留的采样窗口都影响结果的解释。

Sources / 源码：[statistics and fits](../crates/hive-analytics/src/stats/mod.rs), [analysis and export classification](../crates/hive-analytics/src/pipeline/mod.rs), [CSV and extended XYZ I/O](../crates/hive-analytics/src/export/mod.rs).

### Fluid response and transport / 流体响应与输运

`fluid state` samples the constant-pressure ensemble. With the configurational enthalpy $`h=U+P_0V`$, fluctuations give the isothermal compressibility, the isobaric expansion coefficient and the heat capacity. The momenta are independent of the box, so their exact share $dN/2$ replaces the noisy kinetic energy.

`fluid state` 在恒压系综中采样。以构型焓 $`h=U+P_0V`$ 的涨落计算等温压缩率、等压膨胀系数和等压热容。动量与盒子无关，其精确贡献 $dN/2$ 取代带噪声的动能。

```math
\kappa_T=\frac{\mathrm{Var}(V)}{T\langle V\rangle},\qquad
\alpha_P=\frac{\mathrm{Cov}(V,h)}{T^2\langle V\rangle},\qquad
\frac{C_P}{Nk_B}=\frac d2+\frac{\mathrm{Var}(h)}{NT^2}.
```

Values and errors come from a jackknife over blocks of all runs, which also removes the leading bias of the variances. The mean of $`(NT+W/d)/V`$ must reproduce $P_0$ and is reported as a check.

数值与误差来自对所有运行数据块的刀切法，同时消除方差估计的一阶偏差。$`(NT+W/d)/V`$ 的平均值应等于 $P_0$，报告将其列为检验项。

`fluid viscosity` records the pressure tensor. The sums run over pairs and over the two arms of each Stillinger–Weber triplet, and $\otimes$ stands for the symmetric part. The trace gives the scalar pressure.

`fluid viscosity` 记录压强张量。求和包括粒子对以及每个 Stillinger–Weber 三元组的两条臂，$\otimes$ 取对称部分，迹给出标量压强。

```math
V\mathbf P=\sum_i m_i\mathbf v_i\otimes\mathbf v_i+\sum_{i<j}\mathbf r_{ij}\otimes\mathbf F_{ij}
+\sum_{\rm triplets}\left(\mathbf u\otimes\mathbf F_j+\mathbf v\otimes\mathbf F_k\right),
\qquad P=\frac{\mathrm{tr}\,\mathbf P}{d}.
```

The shear viscosity follows from the Green–Kubo relation at constant energy,

剪切黏度由恒能运行中的 Green–Kubo 关系得到。

```math
\eta=\frac{V}{T}\int_0^{t_w}\langle P_{xy}(0)P_{xy}(t)\rangle\,dt .
```

In an isotropic fluid each component of the traceless symmetric tensor gives the same integral ([Daivis and Evans, 1994](https://doi.org/10.1063/1.466970)). The code uses five orthonormal components in 3D and two in 2D. They are uncorrelated, so each component of each run counts as one estimate, and the spread gives the error. The integral always ends at the window $t_w$ (`--window`). Stopping where the curve seems to level off makes the limit depend on the noise. For a known correlation function with a slow tail, such rules gave values that were too low and errors that were too small. The report compares the two halves of the window instead.

各向同性流体中，无迹对称张量的每个分量给出相同积分（[Daivis 与 Evans，1994](https://doi.org/10.1063/1.466970)）。程序在三维取五个正交归一分量，二维取两个。它们互不相关，因此每次运行的每个分量算作一个估计，由离散程度得到误差。积分始终到窗口 $t_w$（`--window`）为止。若在曲线看似变平处截断，上限会受噪声影响。用带慢尾的已知关联函数检验时，这类规则使结果偏低、误差偏小。报告改为比较窗口的前后两半。

Every run starts from a Langevin equilibrium. The code then removes the motion of the center of mass and scales the velocities so that the total energy equals the mean energy of the thermostatted run. Otherwise the energy of a single frame would leave each run at its own temperature. $`T=2K/[d(N-1)]`$ in this stage.

每次运行先用 Langevin 动力学达到平衡，再去除质心运动，并缩放速度使总能量等于控温阶段的平均能量。否则单帧能量的涨落会让各次运行停留在不同温度。这一阶段 $`T=2K/[d(N-1)]`$。

Self-diffusion uses the slope of $`\langle\Delta x^2\rangle=2D_Lt`$ along each axis over the second half of the displacement window, averaged over time origins. The two halves of this part must agree, otherwise the particles still remember their velocity and the report warns. In a periodic cube of edge $L$, hydrodynamic images slow the particles, and [Yeh and Hummer (2004)](https://doi.org/10.1021/jp0477147) give the correction

自扩散系数取各轴 $`\langle\Delta x^2\rangle=2D_Lt`$ 在位移窗口后半段的斜率，并对时间起点平均。这一段的前后两半应当一致，否则粒子仍保有初速度的记忆，报告会给出警告。在边长为 $L$ 的周期立方盒中，流体动力学镜像使粒子变慢，[Yeh 与 Hummer（2004）](https://doi.org/10.1021/jp0477147)给出修正。

```math
D_\infty=D_L+\frac{2.837297\,T}{6\pi\eta L}.
```

In 2D the stress correlation decays too slowly for the integral to converge, and the report says so. [Options, validation and limits](FLUIDS.md)

二维中应力关联衰减过慢，积分不收敛，报告会注明。[选项、验证与限制](FLUIDS.md)

Sources / 源码：[response functions](../crates/hive-analytics/src/fluid/response.rs), [viscosity](../crates/hive-analytics/src/fluid/viscosity.rs), [diffusion](../crates/hive-analytics/src/fluid/diffusion.rs), [CPU tensor](../crates/hive-core/src/cpu_sim/forces/stress.rs), [WGSL tensor](../crates/hive-gpu/src/shaders/stress.wgsl), [preparation](../crates/hive-app/src/fluid/viscosity.rs).

### Matched seeds in a parameter sweep / 同种子配对比较

Use `particle-hive-rs paired-sweep` for two or more conditions from one HIVE
sweep. For example, compare mean potential energy at two tracer binding
strengths using a common seed list, or batch across multiple `--metric` flags
and `--all-conditions` with Holm-Bonferroni or Benjamini-Hochberg adjustment
and `--fail-on-caveats`.

发行版内置原生 Rust 命令 `particle-hive-rs paired-sweep`，支持同种子配对比较、运行 caveats 汇总、`--fail-on-caveats` 门禁以及多指标/多条件批量检验校正。

```sh
particle-hive-rs sweep presets/17_dynamic_ion_traps.yml --backend cpu \
  --param interactions.morse.Li-Site.De=0,6 --seed-count 12 --steps 12000 \
  --out-dir binding-sweep
particle-hive-rs paired-sweep binding-sweep --baseline 0 --candidate 1 \
  --metric statistics.thermo.potential.mean --out energy-differences.json
particle-hive-rs paired-sweep binding-sweep --baseline 0 --all-conditions \
  --metric statistics.thermo.potential.mean \
  --metric statistics.thermo.temperature.mean \
  --p-adjust holm --fail-on-caveats --out batch-report.json
```

Check the condition parameters and the `caveats` object in the report. The
metric is a dotted path to one finite numeric scalar per run. The tool reads
the manifest and the original run JSONs. Keep their filenames intact. It
requires the full declared seed set on both sides and checks recorded seeds,
steps, parameter overrides, `caveats`, and `provenance.analytics_params`.

For each seed subtract baseline from candidate. The reported SEM is the sample
standard deviation of these differences divided by the square root of the
number of pairs. Each independent seed contributes once. Verify that the two
conditions actually share a useful initialization or random protocol. Changing
particle identities or initialization can undermine the pairing rationale.

The two-sided [sign test](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm)
uses a binomial probability of 1/2 for either sign among nonzero differences.
It asks whether one direction predominates. It does not test the size or mean of
the change. Exact ties are excluded from the test and retained in the effect
summary. With three nonzero pairs even unanimous signs give p = 0.25. The p-value
is null for all ties or floating-point underflow (see `p_underflow`). When
evaluating multiple metrics or conditions in one invocation, the batch report
includes Holm-Bonferroni (`--p-adjust holm`, default) and Benjamini-Hochberg
(`--p-adjust bh`) adjusted p-values. Check equilibration and run length separately.

用同一批种子比较两个条件。逐种子计算候选值减去基线值，再对差值求均值、样本标准差
和标准误。请核对初始条件是否适合配对、不同种子是否独立，并检查平衡与采样时长。
双侧符号检验只判断变化方向是否偏向一侧，忽略相等的配对。三组差值即使全同号，
双侧 p 值也为 0.25。预先选定比较条件和指标，脚本未做多重检验校正。

## Local deformation and geometric coordination / 局部形变与几何配位

[Materials lab](MATERIALS-LAB.md) matches reference and current sites by persistent particle ID. A center's directed neighbors satisfy a strict species and distance test, including the periodic minimum-image convention. Angles use unordered pairs of nonzero neighbor vectors around each center. Distance SD uses the population denominator. The mismatch percentage counts selected centers whose degree differs from the requested target.

实验室按持久 ID 对齐位点。距离必须严格小于截断半径，周期盒采用最近镜像。每个中心的非零近邻向量两两组合，每组夹角只计算一次。距离标准差使用总体分母。偏离率是近邻数不等于目标值的中心粒子比例。

For each center, let the columns of $`A`$ and $`B`$ be the reference vectors and current vectors to the **same reference neighbors**. The local least-squares map and residual follow [Falk and Langer](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.57.7192) and the [sum convention used by OVITO](https://docs.ovito.org/reference/pipelines/modifiers/atomic_strain.html).

```math
F = B A^{\mathsf T}(A A^{\mathsf T})^{-1}, \qquad
D_{\min}^2 = \sum_j \lVert \mathbf b_j-F\mathbf a_j\rVert^2, \qquad
\delta = \det F-1 .
```

The residual is a sum per center, without dividing by its coordination. The summary averages valid centers. A fit requires more neighbors than the dimension and a nonsingular reference geometry. Rank-deficient sites are omitted and the fitted count is reported. The determinant change is signed. Independent minimum images are ambiguous for relative motions beyond half a box. Compare short windows and similar neighbor shells.

先以参考帧确定近邻，再用同一组粒子的当前相对位置做最小二乘拟合。残差按中心求和，不除以近邻数。二维为局部有向面积变化，三维为有向体积变化。近邻数必须大于维数，参考向量还需张成整个空间。汇总仅对有效拟合取均值。相对位移过大时最近镜像会有歧义。均方根位移另用展开坐标，先减去所有位点的算术平均位移，再对选中中心求均方根。

The center displacement is computed separately from unwrapped coordinates. Subtract the arithmetic mean displacement of all sites before taking the RMS over the chosen centers. Neither local strain nor the mismatch flag by itself identifies a chemical or crystallographic defect.
