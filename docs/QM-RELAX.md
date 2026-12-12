# Geometry relaxation before spectroscopy · 光谱计算前的几何优化

[Relax a structure](../tools/qm_relax.py) using analytic PySCF gradients with
[geomeTRIC](https://github.com/leeping/geomeTRIC) as an optional optimizer.
Use the [molecular input conventions](MOLECULAR-QM.md). In a Python 3.12
environment, run from the repository root:

```sh
python3 -m pip install pyscf==2.15.1 geometric==1.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qm_relax.py tests/fixtures/qm-water.xyz --method pbe --basis def2-svp \
  --out relaxed.xyz > relaxation.json
python3 tools/molecular_qm.py relaxed.xyz --method pbe --basis def2-svp \
  --modes > modes.json
python3 -m unittest discover -s tests/python -p 'test_qm_relax.py'
```

For this example the energy decreased by 0.000594 Hartree. An independent
calculation at the final coordinates gave a maximum atomic force of about
1.13 × 10⁻⁶ Hartree/bohr. The three harmonic frequencies were approximately
1609, 3691 and 3790 cm⁻¹ at this method and basis.

The JSON records the initial geometry, each gradient evaluation (including
possible rejected trials), the final geometry and the energy change. Trial
evaluations are not a molecular dynamics trajectory. Set `--max-steps` to
control the optimizer limit. The program writes a fresh XYZ only when the
optimizer converges and a new SCF and force calculation passes the maximum
force threshold of 0.0003 Hartree/bohr.

The output XYZ uses angstrom and preserves atom order. Keep the report to
map zero-based output rows back to the original IDs. Pass charge, multiplicity,
method and basis again in downstream commands. This is an unconstrained
gas-phase optimization. Extracting a fragment removes its periodic environment.
Check for imaginary frequencies, alternative starting structures and the
appropriate electronic state before interpreting a local minimum.

先在同一方法与基组下优化几何，再用优化后的 XYZ 计算振动频率。日志中的每次梯度评估
可能包含被拒绝的试探结构。程序在优化收敛后重新计算原子力，复核通过才写入新文件。
请保留 JSON 以对应原始粒子编号。孤立片段会失去周围环境，收敛本身也不能证明找到了
全局最低能量构型。

[PySCF optimization guide](https://pyscf.org/quickstart.html#geometry-optimization)
· [geomeTRIC citation](https://doi.org/10.1063/1.4952956)
