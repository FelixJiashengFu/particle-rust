# IR intensities and isotopes · 红外强度与同位素效应

[Calculate an IR line list](../tools/qm_ir.py) for a closed-shell molecule
at a stationary geometry. See [molecular inputs](MOLECULAR-QM.md) for the
coordinate and atom-ID conventions. Use a structure optimized at the same
method and basis, for example via [geometry relaxation](QM-RELAX.md).
The two optimized water fixtures let you run this tool independently of the optimizer.

```sh
python3 -m pip install pyscf==2.15.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
water=tests/fixtures/qm-water-pbe-min.xyz
python3 tools/qm_ir.py "$water" --method pbe --basis def2-svp \
  --mass 0=15.994915 --mass 1=1.007825 --mass 2=1.007825 > h2o.json
python3 tools/qm_ir.py "$water" --method pbe --basis def2-svp \
  --mass 0=15.994915 --mass 1=2.014102 --mass 2=2.014102 > d2o.json
python3 -m unittest discover -s tests/python -p 'test_qm_ir.py'
```

| Mode in this example | H₂O / cm⁻¹ | D₂O / cm⁻¹ | H₂O / km mol⁻¹ | D₂O / km mol⁻¹ |
| --- | ---: | ---: | ---: | ---: |
| Bend | 1608.66 | 1176.53 | 47.53 | 25.27 |
| Symmetric stretch | 3691.15 | 2662.67 | 2.29 | 1.99 |
| Antisymmetric stretch | 3790.48 | 2774.43 | 19.97 | 13.12 |

These are computed, unscaled PBE/def2-SVP harmonics. The Born–Oppenheimer
electronic surface is held fixed. Only masses change. Unspecified sites use
PySCF isotope averages. To compare different isotopologues, inspect displacement
vectors as mass changes can alter mode order and mix nearly degenerate modes.

The program projects out translations and rotations from the mass-weighted
analytic Hessian. Along each normalized mode, it recomputes the molecular
dipole at ±dq with fresh SCF calculations. Each mode therefore costs two more
single points. The default dq is 0.002 Å √u. Halve it to check step convergence.
For dipole slopes in D/(Å √u), the integrated intensity in km/mol is
42.25606 times the squared norm of the slope. The code rejects nonpositive
frequencies and maximum forces above 0.0003 Hartree/bohr. There is no solvent,
temperature, empirical scaling or anharmonic correction in the table.

本例只替换原子质量，电子势能面与几何结构保持一致。质量参数以原子 ID 指定，
普通 XYZ 从 0 开始。氘代后弯曲和伸缩振动均向低波数移动。用位移向量核对模式，
避免仅按峰的次序配对。强度由偶极矩对简正坐标的中心差分计算，建议将步长减半复核。
这里给出气相谐振近似下的积分强度，不能直接当作实测吸光度。

[IR unit convention](https://www.msg.chem.iastate.edu/gamess/gamess_manual/refs.pdf#page=231)
· [Independent analytic intensity implementation used for RHF checks](https://github.com/pyscf/properties/tree/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/infrared)
