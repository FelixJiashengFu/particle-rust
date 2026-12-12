# Climbing-image NEB / 攀爬图像弹性带

Install ase, numpy and pyscf. From the root:

    python tools/qm_neb.py tests/fixtures/qm-nh3-a.xyz tests/fixtures/qm-nh3-b.xyz --basis sto-3g --images 5 --peak peak.xyz > band.json
    python -m unittest discover -s tests/python -p test_qm_neb.py

Use aligned endpoints with identical atom mapping including equivalent atoms.
The first can be a [HIVE selection](MOLECULAR-QM.md), the product must be a
single molecular XYZ in angstrom. Optimize both at the chosen level and verify
minima independently. The script checks the order of elements, nontrivial
internal change, initial close contacts and endpoint forces (<=0.02 eV/angstrom).
A permutation of identical atoms cannot be detected from symbols.

The [ASE NEB](https://ase-lib.org/ase/neb.html) band uses improved tangents,
linear interpolation (optional --interpolate idpp), fixed endpoints and springs
of 0.1 eV/angstrom². FIRE first relaxes the ordinary band then restarts with
climbing enabled. Each image has an independent calculator using the shared
[CPU or CUDA engine](QM-ENGINE.md). Images are evaluated serially.
Output contains geometries, cumulative Cartesian distance, energies, barriers
and both force residuals. The peak index is zero-based. Increase the image
count, tighten --fmax and compare alternate paths before interpreting a barrier.

在氨反转算例中，五个图像给出约 0.4831 eV 的双向电子势垒。
这是 RHF/STO-3G 回归测试。峰顶只是过渡态初猜。若同时安装了过渡态工具，
可进一步检查唯一虚频及 IRC 两端的结构。

    python tools/qm_ts.py peak.xyz --basis sto-3g --irc-steps 90 --ds 0.02 > verified.json

Use matching electronic settings. The saddle tool currently uses conventional
CPU integrals, so omit --density-fit for this comparison.
