# 大规模实验 · Large studies

`sweep` runs every condition of a parameter grid with every seed. A study can be interrupted, spread over several computers, extended later, or continued until its error bars are small enough. The result does not depend on how it was computed. [Command reference](USER-GUIDE.en.md) · [Sampling](SAMPLING.md) · [Fluids](FLUIDS.md)

`sweep` 对参数网格的每个条件和每个种子各运行一次。实验可以中断后继续，可以分到多台电脑上，可以事后追加，也可以一直算到误差足够小为止。结果与计算过程无关。[命令说明](USER-GUIDE.zh-CN.md) · [采样](SAMPLING.md) · [流体](FLUIDS.md)

## 中断后继续 · Continue after an interruption

```sh
./particle-dance sweep fluid.yml --linspace simulation.targetVelocity=2:4:20 \
  --seed-count 8 --steps 50000 --out-dir out/scan --resume
```

A running sweep collects its runs in `out/scan.partial`. Every finished run is entered into a journal with the checksums of its files. After a crash, a power cut or a time limit, repeat the command with `--resume`. Finished runs are checked and kept, the others are computed. With `--resume` from the start, the same line works for the first and for every later attempt, for example in a job script. When all runs are done, the directory becomes `out/scan`.

运行中的 `sweep` 把结果收集在 `out/scan.partial` 中。每完成一次运行，就把它的文件校验和写入日志。程序崩溃、断电或作业超时后，加上 `--resume` 重复同一条命令即可。已完成的运行经核对后保留，其余重新计算。一开始就写上 `--resume` 也可以，同一条命令适用于首次和之后的每次提交，适合写进作业脚本。全部完成后，目录改名为 `out/scan`。

You can add seeds when you continue. The configuration, the axes and all other settings have to stay the same, and the program names the setting that differs. / 继续时可以增加种子。配置、扫描轴和其他设置必须相同，若有不同，程序会指出是哪一项。

## 个别运行失败 · When runs fail

Use integer values for integer settings such as `simulation.count`. A sweep rejects a value that would be rounded or clamped, so that its reported parameters agree with what was simulated. With `--target`, the initial seeds and any restored seeds must fit within `--max-seeds`.

`simulation.count` 等整数参数请使用整数。遇到需要取整或被限制到边界的参数，扫描会在计算前报错，以保证报告与实际模拟一致。使用 `--target` 时，初始种子和恢复的种子都计入 `--max-seeds` 上限。

A failed run does not stop the others. At the end the program lists what failed and keeps everything in the `.partial` directory. Then either remove the cause and use `--resume`, which tries the failed runs again, or add `--resume --allow-failures`. The study then leaves out every condition with a failed run and lists the failures in `sweep_summary.json` and `manifest.json`. A failed run therefore never leaves a condition with fewer seeds than the others. Only an observable that a run leaves out itself, such as the heat capacity of a short run, is averaged over the remaining runs. Their number is in the column `<observable>_n`.

某次运行失败不会影响其他运行。结束时程序列出失败的运行，并把全部结果保留在 `.partial` 目录中。排除原因后用 `--resume` 重试，或者使用 `--resume --allow-failures`，此时研究包不含有失败运行的条件，并在 `sweep_summary.json` 和 `manifest.json` 中列出这些失败。因此不会因为运行失败而用更少的种子计算某个条件。只有运行本身没有给出的物理量（例如短运行的热容）按其余运行平均，其数目见 `<物理量>_n` 列。

## 分到多台电脑 · Several computers

```sh
./particle-dance sweep fluid.yml --param simulation.targetVelocity=2,3,4 --seed-count 32 --steps 50000 --shard 1/3 --out-dir part1
./particle-dance sweep fluid.yml --param simulation.targetVelocity=2,3,4 --seed-count 32 --steps 50000 --shard 2/3 --out-dir part2
./particle-dance sweep fluid.yml --param simulation.targetVelocity=2,3,4 --seed-count 32 --steps 50000 --shard 3/3 --out-dir part3

./particle-dance sweep fluid.yml --param simulation.targetVelocity=2,3,4 --seed-count 32 --steps 50000 \
  --reuse part1 part2 part3 --out-dir study
```

Each computer runs one part. Copy the parts to one place and repeat the command without `--shard`. It takes over the finished runs and computes only what is missing.

每台电脑计算一份，把各份复制到一处后，去掉 `--shard` 再执行一次。已完成的运行直接采用，只补算缺少的部分。

`--reuse` also extends a finished study by seeds, conditions or both. It accepts studies, parts and `.partial` directories. Runs are matched by their parameters and seed. Runs of another version, configuration or length are refused, and so are files that were changed afterwards. Results that `trajectory --sweep-dir` added are not taken over, so repeat that analysis on the new study.

`--reuse` 还可以给已完成的研究增加种子或条件，完整的研究包、分份结果和 `.partial` 目录都可以作为来源。程序按参数和种子匹配运行，拒绝版本、配置或长度不同的运行，也拒绝事后改动过的文件。`trajectory --sweep-dir` 添加的结果不会带入，请对新的研究重新分析。

## 算到足够精确 · Until the error is small enough

```sh
./particle-dance sweep fluid.yml --param simulation.targetVelocity=2,3,4 --seed-count 5 --steps 50000 \
  --target statistics.thermo.pressure.mean=1% --max-seeds 64 --out-dir out/precise
```

`--target` adds seeds until the 95 % confidence interval of the observable reaches at most 1 % of its mean to each side in every condition, or until there are `--max-seeds`. Leave out the percent sign for an absolute half width. All conditions get the same seeds, so that they can still be compared in pairs. The interval uses the t distribution and is first judged with five seeds.

`--target` 不断增加种子，直到每个条件下该物理量的 95 % 置信区间半宽不超过平均值的 1 %，或种子数达到 `--max-seeds`。不写百分号时表示绝对半宽。所有条件使用相同的种子，因此仍可配对比较。区间按 t 分布计算，至少有五个种子时才开始判断。

Deciding by the data when to stop makes such intervals slightly too narrow. In a test with normally distributed values they contained the true value in more than 90 % of the cases instead of 95 %. / 根据数据决定何时停止，会使区间略微偏窄。以正态分布数据检验时，区间包含真值的比例高于 90 %，而非 95 %。

## 一次很长的运行 · One very long run

Keep separate paths for the checkpoint, trajectory, inputs and exported reports. A continued trajectory must keep its original compression format. The commands `compare` and `paired-sweep` prepare all requested formats before replacing reports. Each replacement is atomic, so a system interruption during publication may leave a mix of old and new reports.

检查点、轨迹、输入和报告请分别使用不同路径。续写轨迹时保留原有压缩格式。`compare` 和 `paired-sweep` 会先写好所有格式的临时文件，再逐个原子替换正式报告。若在替换期间发生系统中断，目录中可能同时存在新旧两批报告。

A sweep keeps whole runs. For a single run that takes hours, use `run` with a checkpoint. / `sweep` 以整次运行为单位保存。单次运行需要数小时，请使用带检查点的 `run`。

```sh
./particle-dance run fluid.yml --steps 5000000 --thermo-every 1000 --order-every 50000 \
  --checkpoint out/long.ckpt --resume --out-dir out/long
```

The checkpoint holds the complete state of the run and is written about every five minutes. A resumed run gives the same files as an uninterrupted one. It takes about 80 bytes per particle plus the samples. [Options](USER-GUIDE.en.md#run-config_yml)

检查点保存运行的完整状态，约每五分钟写入一次。续算得到的文件与未中断的运行相同。每个粒子约占 80 字节，另加已采集的样本。[选项](USER-GUIDE.zh-CN.md#run-config_yml-无窗口模拟)

## 不可靠的结果 · Results that cannot be trusted

The program limits speeds to `maxVelocity` and forces to `maxForce`. An exploded simulation therefore settles into a steady state with small error bars, which looks like a result. `run` and `sweep` now check for this and for the temperature. `sweep` also makes the two other checks below.

程序会把速度限制在 `maxVelocity`、把力限制在 `maxForce`。因此，发散的模拟会停在一个误差很小的稳定状态，看上去像正常结果。`run` 和 `sweep` 现在会检查这种情况和温度，`sweep` 还会做下表中的另外两项检查。

| Sign · 标记 | Meaning · 含义 |
| --- | --- |
| Unstable · 不稳定 | After the discarded start, at least 1 % of the particles sat at a limit on average, or at least 10 % in the last frame. / 舍弃开头之后，平均至少 1 % 的粒子处于上限，或最后一帧中至少 10 %。 |
| Off target · 温度偏离 | The mean temperature differs from the thermostat target by more than 1 % and by more than five standard errors of a relaxed run. / 平均温度与设定值相差超过 1 %，并且超过弛豫后运行的五个标准误。 |
| Drift not tested · 未检验漂移 | There were too few samples to notice a drift. / 样本太少，无法发现漂移。 |
| Not converged · 未收敛 | Fewer than 20 independent samples per run, or seeds that differ by more than chance explains. / 每次运行的独立样本少于 20 个，或种子之间的差异超出偶然范围。 |

The signs appear after the run, in `sweep_summary.json`, `sweep_table.csv` and `index.html`. `compare --strict` and `paired-sweep --fail-on-caveats` fail on them, so that a script stops. Convergence is only known for a sweep, not for the single files of `run`. The error bars in the report are 95 % intervals of the mean over the seeds. With two seeds they reach 12.7 standard errors to each side, with four 3.2.

这些标记会在运行结束时显示，并写入 `sweep_summary.json`、`sweep_table.csv` 和 `index.html`。`compare --strict` 与 `paired-sweep --fail-on-caveats` 遇到它们会返回失败状态，脚本可以据此停止。是否收敛只对扫描做判断，`run` 的单个文件没有这一信息。报告中的误差线是多种子平均值的 95 % 置信区间，两个种子时单侧为 12.7 个标准误，四个种子时为 3.2 个。

Example: preset 1 with 500 particles, 4 seeds and 4000 steps at the target temperature 1.25. / 示例：预设 1，500 个粒子，4 个种子，4000 步，设定温度 1.25。

| dT | Mean T · 平均温度 | Sign · 标记 |
| --- | --- | --- |
| 0.004 | 1.47 | off target, still relaxing · 温度偏离，仍在弛豫 |
| 0.1 | 1.59 | off target · 温度偏离 |
| 0.2 | 19.3 | unstable · 不稳定 |
| 0.4 | 26.0 | unstable · 不稳定 |

Studio exports, `lab`, `fluid` and `analyze` do not make the first two checks. / Studio 导出、`lab`、`fluid` 和 `analyze` 不做前两项检查。

## 体系大小与时间步 · System size and time step

Two checks belong to every published simulation: does the result change with a larger system or a shorter time step? A plain axis changes more than its name says. With `simulation.count` alone the box stays the same, so that the density rises. With `simulation.dT` alone the runs with a shorter step cover less time. / 发表模拟结果前应检查两点：体系更大或时间步更短时，结果是否改变。直接扫描参数会同时改变别的条件：只改 `simulation.count` 时盒子不变，密度随之升高；只改 `simulation.dT` 时，步长越短，模拟的时间也越短。

```sh
./particle-dance sweep tools/examples/lj-fluid.yml --sizes 216,512,1000 --time 80 --seed-count 8 --out-dir out/size
./particle-dance sweep tools/examples/lj-fluid.yml --param simulation.dT=0.002,0.004,0.008 --time 80 --seed-count 8 --out-dir out/step
```

`--sizes` scales the box so that the density stays the same. `--time` gives every condition the same simulated time and derives the number of steps. / `--sizes` 按比例放大盒子，保持密度不变。`--time` 让每个条件模拟相同的时间，并据此计算步数。

**A checked example.** The two studies above with more seeds: a Lennard-Jones fluid with a linear force shift at 2.5σ, at $T=1$ and $\rho=0.7$, computed on the CPU for 80 time units per run. The size study asked for `--target statistics.thermo.pressure.mean=1%` and stopped at 40 seeds. The study of the time step used 1000 particles and 20 seeds. Standard errors of the last digit are in brackets.

**检验示例。** 上面两项研究使用更多种子的结果：Lennard-Jones 流体，势在 2.5σ 处线性移力，$T=1$，$\rho=0.7$，在 CPU 上每次运行 80 个时间单位。体系大小的研究指定了 `--target statistics.thermo.pressure.mean=1%`，在 40 个种子时停止。时间步的研究使用 1000 个粒子和 20 个种子。括号内为末位的标准误。

| Study · 研究 | $P$ | $U/N$ |
| --- | ---: | ---: |
| [NIST](FLUIDS.md#validation) | 0.9132(3) | −3.624 |
| 216 particles · 粒子, dT 0.004 | 0.905(4) | −3.6231(8) |
| 512 | 0.907(3) | −3.6245(6) |
| 1000 | 0.908(2) | −3.6249(4) |
| dT 0.002, 1000 particles · 粒子 | 0.912(3) | −3.6241(5) |
| 0.004 | 0.904(3) | −3.6257(5) |
| 0.008 | 0.910(2) | −3.6238(5) |

No trend with the size or the time step is visible. The largest difference, 0.002 in $U/N$ between the time steps 0.004 and 0.008, is not significant once the number of comparisons is taken into account. The pressures lie 0.1 to 1 % below the NIST value. NIST used a Nosé–Hoover thermostat with a time step of 0.005, which [samples the positions slightly hotter](FLUIDS.md#validation). / 没有看到随体系大小或时间步变化的趋势。差别最大的是时间步 0.004 与 0.008 之间的 $U/N$，相差 0.002，考虑比较次数后并不显著。压强比 NIST 低 0.1 % 至 1 %。NIST 使用 Nosé–Hoover 控温，时间步为 0.005，[位置分布的温度略高](FLUIDS.md#validation)。

At constant energy, the total energy of 216 particles fluctuated by 0.0043, 0.0163 and 0.0644 with time steps of 0.002, 0.004 and 0.008. Doubling the step multiplies the error by 3.8 and 3.9, close to the factor of 4 of a second-order integrator. / 恒能运行中，216 个粒子的总能量在时间步为 0.002、0.004 和 0.008 时分别涨落 0.0043、0.0163 和 0.0644。步长加倍，误差增大 3.8 倍和 3.9 倍，接近二阶积分器的理论值 4。

## 可重复性 · Repeating a run

The same version, configuration and seed give the same result to the last bit. On the CPU this holds for any number of threads. On the GPU it holds for the same card and driver. It covers all thermostats, constant pressure, three-body forces and reactions. Before v0.18.1, three identical CPU commands gave mean temperatures of 0.986, 0.989 and 0.977.

相同的版本、配置和种子得到逐位相同的结果。在 CPU 上与线程数无关，在 GPU 上适用于同一块显卡和同一驱动，涵盖所有控温器、恒压、三体力和化学反应。在 v0.18.1 之前，同一条 CPU 命令运行三次，平均温度分别为 0.986、0.989 和 0.977。

Another processor, graphics card or version can round differently. Compare averages with their errors in that case, not trajectories. `manifest.json` records the version, the platform, the graphics card and the hash of the configuration, and the study contains the configuration itself. / 更换处理器、显卡或版本后，舍入可能不同，此时应比较平均值及其误差，而不是轨迹。`manifest.json` 记录版本、平台、显卡和配置哈希，研究包中也保存了配置本身。

## 速度与规模 · Speed and scale

A sweep keeps its runs on the disk and only one condition in memory. 2000 conditions with 10 seeds each, 20,000 short runs of 64 particles, took 15 seconds on an Apple M2 with 470 MB of memory and 460 MB on the disk. `research.py verify` checked the 40,009 files in 2 seconds.

扫描把各次运行保存在磁盘上，内存中只保留一个条件的数据。2000 个条件各 10 个种子，共 20,000 次 64 个粒子的短运行，在 Apple M2 上用时 15 秒，占用 470 MB 内存和 460 MB 磁盘。`research.py verify` 用 2 秒核对了 40,009 个文件。

| Limit · 上限 | |
| --- | --- |
| Runs · 运行 | 100,000 |
| Seeds, values per axis · 种子数，每轴取值数 | 10,000 |
| Conditions · 条件 | 10,000 with up to three species, 4,477 with eight / 不超过三种粒子时 10,000，八种时 4,477 |
| Particles · 粒子 | 1,000,000 |

`--jobs` sets how many runs share the processor. The default of one per core suits small systems. With tens of thousands of particles, fewer runs with several threads each need less memory. The result is the same. GPU runs follow each other. / `--jobs` 设定同时进行的运行数。默认每个核心一次，适合小体系。粒子数达到数万时，减少同时运行数、让每次运行使用多个线程可以节省内存，结果不变。GPU 运行依次进行。
