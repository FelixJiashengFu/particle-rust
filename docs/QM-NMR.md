# GIAO shielding and referenced shifts · NMR 屏蔽张量与化学位移

Use [qm_nmr.py](../tools/qm_nmr.py) for nonrelativistic closed-shell molecules.
The [molecular input rules](MOLECULAR-QM.md) apply, including explicit mapping
and length calibration for isolated HIVE fragments. Use a separate Python 3.12
environment with Git installed. Pin the [PySCF properties NMR fix](https://github.com/pyscf/properties/commit/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede).
The old PyPI 0.1.0 code can fail during coupled response with newer PySCF.
Installing in a clean environment avoids reusing a different same-version build.

```sh
python3 -m pip install pyscf==2.15.1
python3 -m pip install 'pyscf-properties @ git+https://github.com/pyscf/properties.git@4eee5a430fb47eca5962f36fdcaf75c2b87e7ede'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qm_nmr.py tests/fixtures/qm-tms.xyz --basis def2-svp > tms.json
python3 tools/qm_nmr.py tests/fixtures/qm-water.xyz --basis def2-svp \
  --reference-json tms.json --reference-ids 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 > sample.json
python3 -m unittest discover -s tests/python -p 'test_qm_nmr.py'
```

The [idealized TMS fixture](../tests/fixtures/qm-tms.xyz) has tetrahedral bond
angles. Atom 0 is Si. We average the four carbon and twelve proton shieldings
separately. This is a static illustration of a reference convention. Choose
chemically equivalent reference sites and verify their IDs. The tool checks
method and basis, but the researcher must also match the physical environment
and calculation protocol. Reference values are never inferred from a name.

Each site records the full shielding tensor, the eigenvalues of its symmetric
part in ascending order, their span and the trace divided by three. For isotropic
shieldings in ppm the relative shift is (reference − sample)/(1 − reference × 10⁻⁶).
Without a matching reference, shift_ppm stays null. The example yields two
equivalent protons and an unreferenced oxygen. Do not compare the example directly
with a liquid-state spectrum. Basis, geometry, conformers, solvent, temperature
and hydrogen bonding affect shifts. No J couplings or line shapes are computed.

在相同方法和基组下分别计算参照物与样品。示例以理想构型的四甲基硅烷作参照，
分开平均碳、氢的屏蔽值。普通 XYZ 的编号从零开始，HIVE 片段沿用原粒子 ID。
无同元素参照时仅输出屏蔽张量等信息，位移留空。注意区分屏蔽值和化学位移。
示例不包含溶剂、构象平均或自旋耦合效应，不能据此推断实验裂分。

[PySCF properties](https://github.com/pyscf/properties) is an optional Apache-2.0
dependency. Importing the plugin may emit experimental-module warnings on stderr.
