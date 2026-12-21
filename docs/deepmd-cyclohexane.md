# DeePMD · Cyclohexane

This workspace uses physical units for an isolated, neutral cyclohexane chair. The simulator evaluates an embedded DeepPot-SE network and its coordinate derivatives on the CPU. The classic GPU presets stay in their own unit system. No Python, model download or service is required.

## Windows quick start

Use the new executable built from this branch. The earlier v0.13.0 release does not have this command.

```powershell
.\particle-hive-rs.exe gui --fresh --lang zh --deepmd
.\particle-hive-rs.exe deepmd --temperature 300 --steps 1000 --out example-new
.\particle-hive-rs.exe deepmd --xyz chair.xyz
```

Open the workspace from Workbench → Presets or use Ctrl+Shift+D (⇧⌘D on macOS). Drag to rotate, scroll to zoom, switch off hydrogens for a side view, or display projected force arrows. The slider sets the initial kinetic energy by rescaling fixed velocities with 48 internal degrees of freedom. The temperature can fluctuate after initialization. Changing the initial value resets the run.

The first six atoms are carbons in ring order. The next twelve are the two attached hydrogens for C1, then C2, through C6. A single-point input must have exactly one such XYZ frame in Å. The command rejects invalid coordinates and unexpected bonds. It cannot infer an arbitrary atom mapping. The GUI and CLI both use velocity Verlet at 0.5 fs. At most 4,000 steps or 2 ps are allowed per run. Exports contain coordinates and forces in Extended XYZ, frame observables in CSV and provenance in JSON. CLI output folders must be new.

## 物理范围

本机计算环己烷的势能、原子受力和 NVE 轨迹。坐标单位为 Å，时间为 fs，势能为 eV，受力为 eV/Å。输入温度为初始动能温度，轨迹中没有恒温器。通过“预设”里的 DeePMD 入口或 Ctrl+Shift+D 打开。单点模式要求六个碳沿环排列，随后每两个氢按对应碳的顺序排列。超过几何范围时停止，限制条件只起保护作用，不能作为误差估计。

## Model and evaluation

The included 42,882-parameter model is restricted to local chair vibrations. It uses the smooth angular descriptor (cutoff 4.5 Å, switching start 0.8 Å), 6 C and 12 H slots, one-sided 8/16/32 embeddings, six axis features and a 64/64/64 energy network per species. The format is a fixed little-endian f64 table with header CHDP0001, inverse standard deviations, energy biases, network layers, initial coordinates and initial velocities. Each layer stores a residual flag, input-major weights and biases. No arbitrary model files are executed.

The training started with 576 DPA-labeled frames and continued with 464 PySCF DF-RKS PBE/def2-SVP energy and force labels, with full-batch L-BFGS refinement. Selection used 64 validation frames. Relative energy errors use one offset estimated on the training subset. Test results below refer to one molecule, not experimental measurements.

| Held-out region | Frames | Energy RMSE (meV/atom) | Force-component RMSE (eV/Å) |
|---|---:|---:|---:|
| Later times, same trajectory | 32 | 0.953 | 0.0734 |
| Independent trajectory, 450 K initial | 40 | 1.957 | 0.0942 |
| Twist-boat stress test, unguarded evaluation | 40 | 3.716 | 0.1774 |

The runtime rejects the twist-boat set. Do not infer barriers, rates, reactions or equilibrium populations. A geometric check cannot guarantee interpolation. Four 2 ps NVE runs at initial temperatures of 50, 150, 300 and 450 K stayed inside the guardrails. The raw native kernel matched the original DeePMD evaluation on 640 configurations within 3 × 10⁻¹² eV and 4 × 10⁻¹⁴ eV/Å. An additional 16 points from the compact model's own 300/450 K trajectories gave 0.0895 eV/Å against new DFT calculations.

Model package SHA-256 · `b0f3607a6c81e57f7fb77bbe6e19a4de37d966936c3ba75f81266fcb129f4aa1`

Source and attribution · [DeepModeling Community DPA-3.2-5M](https://huggingface.co/deepmodelingcommunity/DPA-3.2-5M), OMol25 branch, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted by distillation and local DFT training. [DeePMD-kit cyclohexane tutorial](https://docs.deepmodeling.com/projects/deepmd/en/latest/getting-started/dpa3_cyclohexane_distillation.html). Preparation and inspection referenced Kassis et al. (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
