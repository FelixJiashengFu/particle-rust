# From electronic energies to a Morse pair · 量子化学势能曲线拟合

Use [quantum_morse.py](../tools/quantum_morse.py) to fit the
[HIVE Morse convention](../crates/hive-core/src/potentials/pairwise.rs) to electronic
interaction energies. The tool outputs JSON and leaves simulation files untouched.
Run from the repository root in a Python 3.12 virtual environment.

## Reproduce the H₂ scan · 复现氢分子扫描

```sh
python3 -m pip install pyscf==2.15.1 numpy scipy
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/quantum_morse.py --basis cc-pvdz --angstrom-per-unit 1 \
  --ev-per-energy-unit 1 > h2-fit.json
python3 -m unittest discover -s tests/python -p 'test_quantum_morse.py' -v
```

At each of 27 separations from 0.48 to 4 Å, run restricted Hartree–Fock and
[singlet full configuration interaction](https://pyscf.org/user/ci.html)
with [PySCF](https://github.com/pyscf/pyscf) (optional Apache-2.0 dependency).
The correlation column is FCI minus RHF. The interaction energy is FCI minus twice
the isolated doublet hydrogen energy at the same basis, converted from Hartree to eV.
FCI resolves electronic correlation within this finite basis. Basis incompleteness,
basis-set superposition and the absence of nuclear zero-point motion still matter.
The RHF dissociation error is visible by comparing both columns at 4 Å.

Fit $V(r)=D_e[y^2-2y]$ with $y=\exp[-a(r-r_e)]$ by unweighted nonlinear least
squares on 18 geometries. After sorting, reserve indices 1, 4, 7, … (zero-based)
for validation, always retaining both endpoints for fitting. The model fixes
the separated limit at zero. The held-out error measures interpolation over
this grid, without testing transfer to other chemical environments.

With PySCF 2.15.1 the cc-pVDZ run gave these rounded values:

| Quantity | Result |
| --- | ---: |
| Fitted depth | 4.52169 eV |
| Inverse length | 2.09917 Å⁻¹ |
| Fitted minimum | 0.75852 Å |
| Training RMSE | 0.05367 eV |
| Held-out RMSE (9 points) | 0.05302 eV |
| Largest absolute residual | 0.13037 eV |

Check every residual in `curve`. The fitted depth and minimum describe the
approximate Morse curve. For model length L in Å and model energy E in eV,
the emitted `hive_fragment` uses De/E, a×L and re/L. Merge just the selected
pair under the existing YAML interactions block. With both scales equal to one:

```yaml
interactions:
  morse:
    H-H: { De: 4.52169, a: 2.09917, re: 0.75852 }
```

Declare species H in the model and check integration timestep, mass, grid
range, other interactions and force guards. This is an isolated two-body
calibration. A many-hydrogen system would interact over all eligible pairs,
without valence saturation. No simulation is launched by this command.

## Use another electronic structure package · 导入其他量化软件的数据

Provide a CSV with headers `r_angstrom,interaction_ev` and at least nine
distinct positive distances. Include both sides of the well and a long-distance
tail. Subtract the consistent separated-fragment reference first. Only NumPy
and SciPy are required in this mode. The example assumes an input file you supply.

```sh
python3 tools/quantum_morse.py --csv scan.csv --pair Na-Cl \
  --angstrom-per-unit 2 --ev-per-energy-unit 0.5 > pair-fit.json
```

Use only a single electronic state with a Morse-like well. Examine dissociation
channels, long-range tails and avoided crossings before fitting. In particular,
a Morse pair alone cannot reproduce a long-range Coulomb tail.

内置计算采用单重态全组态相互作用方法，在同一基组中扣除两个孤立氢原子的能量。
27 个点中有 9 个留作插值检验。更换基组时请重新比较残差。也可导入其他量化软件的
双原子曲线，距离用 Å，能量用 eV，分离极限应为零。两个换算参数分别是每个模型长度
单位对应多少 Å、每个模型能量单位对应多少 eV。检查输出中的验证误差和逐点残差后，
将所需参数合入配置。双体势无法描述多体价键饱和，不能直接外推到反应体系。
