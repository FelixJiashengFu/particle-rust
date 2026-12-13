# Molecular electronic structure · 分子电子结构

[Run PySCF](../tools/molecular_qm.py) on one molecular XYZ in angstrom or a compact
fragment from a periodic HIVE frame. PySCF is an optional Apache-2.0 dependency.
The script calls its public API. No external source code is vendored.
Use Python 3.12 in a separate environment. From the repository root:

```sh
python3 -m pip install pyscf==2.15.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf '2\nRHF/STO-3G stationary H2 in angstrom\nH 0 0 0\nH 0 0 0.712229854\n' > h2.xyz
python3 tools/molecular_qm.py h2.xyz --basis sto-3g --modes > h2.json
python3 tools/molecular_qm.py docs/phase-gallery/frames/ionic-film.xyz.gz \
  --step 50000 --ids 0 227 --element Na=Na --element Cl=Cl \
  --angstrom-per-unit 1 --method pbe --basis def2-svp > fragment.json
python3 -m unittest discover -s tests/python -p 'test_molecular_qm.py' -v
```

**Interpretation.** The second command makes an illustrative assumption of 1 Å per
simulation length. At the chosen step these IDs yield an isolated Cl–Na separation
of 2.13387948 Å. The gallery is a reduced-unit model. Validate your own calibration
and choose a chemically complete fragment. Never assign a single nucleus to a
coarse solvent bead or trap. The calculation omits the environment, capping,
periodic electrostatics and embedding. It does not update the integrator.

* Plain XYZ uses zero-based row IDs and preserves its Cartesian origin. HIVE input
  requires stable IDs, explicit element mapping and length conversion. The first
  selected atom sets the origin. The tool uses minimum images around it and rejects
  fragments spanning half a box along any active axis. A film becomes planar in 3D.
* Choose HF, PBE, PBE0 or B3LYP. Defaults are HF/def2-SVP, charge 0 and multiplicity 1.
  Singlets use restricted orbitals. Higher multiplicities use unrestricted orbitals
  with spin population difference equal to multiplicity minus one. Inspect
  spin_squared for spin contamination. Only H through Kr are accepted. Some basis
  sets lack entries for particular elements. No effective core potentials are added.
* Energies are in Hartree. Forces are negative nuclear gradients in Hartree/bohr.
  Mulliken charges depend on basis choice. Dipoles in Debye depend on the origin
  for charged systems. Orbital gaps are method-dependent one-electron differences.
  They should not be interpreted as optical excitation energies.
* Optional closed-shell analytic Hessians require maximum atomic force ≤ 0.0003
  Hartree/bohr. Optimize at the same level first. PySCF projects translations and
  rotations, uses isotope-averaged masses and reports normal modes in input order.
  Negative wavenumbers denote imaginary modes. A small force alone cannot establish
  a minimum. The example gives one stretch near 5481 cm⁻¹, a minimal-basis harmonic
  result with no empirical scaling or anharmonic correction.

**中文说明。** 普通 XYZ 长度为 Å。提取 HIVE 片段时，需逐一指定粒子 ID、元素与长度换算。
示例中每单位按 1 Å 处理，仅用于演示，未经实物标定。计算忽略周围环境和周期镜像，
请选取化学上完整的原子片段。粗粒化溶剂珠不能当作单个原子。可选 HF、PBE、PBE0、
B3LYP，需核对总电荷、自旋多重度和基组。输出总能、原子力、布居电荷、偶极与轨道能级。
轨道能隙不能直接当作光学激发能。使用振动分析前请在相同理论水平优化结构，负波数代表虚频。

[PySCF](https://github.com/pyscf/pyscf) · [SCF](https://pyscf.org/user/scf.html) ·
[Harmonic analysis](https://github.com/pyscf/pyscf/blob/master/pyscf/hessian/thermo.py)

## Related analyses · 相关计算

| Question | Entry point |
| --- | --- |
| Can the structure relax before a frequency calculation? | [Geometry optimization · 几何优化](QM-RELAX.md) |
| Which nuclei have equivalent shielding? | [GIAO NMR · 核磁共振](QM-NMR.md) |
| Which electronic transitions carry oscillator strength? | [UV–visible spectra · 紫外可见光谱](QM-UVVIS.md) |
| Where are the occupied and virtual frontier orbitals? | [3D fields · 三维轨道](QM-ORBITALS.md) |
| How does an external field change the molecular dipole? | [Electrostatic embedding · 静电嵌入](QM-EMBEDDING.md) |
| Which vibrations change the dipole or polarizability? | [IR · 红外](QM-IR.md) and [Raman · 拉曼](QM-RAMAN.md) |
| How do CPU and CUDA energies and forces compare? | [Force engine · 力计算](QM-ENGINE.md) |
| What path connects two optimized endpoints? | [Climbing-image NEB · 攀爬图像弹性带](QM-NEB.md) |
| Does a saddle connect the expected minima? | [Saddle search and IRC · 过渡态与反应路径](QM-TS.md) |
| How well does a trajectory conserve energy? | [Born–Oppenheimer NVE · 从头算分子动力学](QM-AIMD.md) |

For the complete CPU suite, use Python 3.12 in a fresh Linux environment with Git installed.
在 Linux 或 WSL 的 Python 3.12 虚拟环境中，从解压目录安装全部 CPU 测试依赖并运行测试。

```sh
python -m pip install -e ".[qm]"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests/python -v
```
