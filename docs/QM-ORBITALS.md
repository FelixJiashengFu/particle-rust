# Molecular orbitals in 3D · 电子密度与分子轨道

[Export the fields](../tools/qm_orbitals.py) for closed-shell HF or Kohn–Sham
references. Start in the repository root with a separate Python 3.12 environment.
For extraction from a periodic HIVE snapshot use the [fragment options](MOLECULAR-QM.md).
The quantum calculation treats that fragment as an isolated molecule.

```sh
python3 -m pip install pyscf==2.15.1 plotly==7.2.0 scikit-image==0.26.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qm_orbitals.py tests/fixtures/qm-water.xyz --method pbe \
  --out water-fields --html > water-fields.json
python3 -m unittest discover -s tests/python -p 'test_qm_orbitals.py'
```

![Water HOMO at PBE/def2-SVP with opposite phases in teal and orange](qm-water-homo.png)

Open `water-fields/viewer.html` locally in a WebGL browser. Switch between
Density, HOMO and LUMO with the buttons. Drag to rotate and hover on nuclei to
see the original IDs. Teal and orange mark positive and negative orbital amplitudes.
The overall sign of an orbital is arbitrary. Relative signs within an orbital
show its phase structure. Density has no negative lobe.

The three Gaussian Cube files store the same fields with positions in bohr.
Density is electrons/bohr³ and orbitals have units bohr^(-3/2). Use `--orbital-iso`
and `--density-iso` to set contour levels. For cube-only export omit `--html`,
Plotly and scikit-image. Always choose a fresh output directory.

The JSON reports the finite-box integral of the density, its signed deviation from
the electron count and the integrals of the squared frontier orbitals (target 1).
Check these before using the grids quantitatively. In the PBE/def2-SVP water
example 113 samples per axis give about 10.013 electrons. A coarse 65-point grid
can give 10.40. A regular grid may undersample tight core functions and errors
need not decrease monotonically. Increase `--margin` for diffuse orbitals and
`--grid` for spatial resolution. Memory and cube file sizes grow cubically.
Degenerate orbitals may rotate within their subspace.

导出后在本地浏览器中打开 viewer.html，可切换电子密度、最高占据轨道与最低未占据轨道。
两种轨道颜色表示波函数相位，与正负电荷无关。建议核对电子密度积分与总电子数之差，
以及两个轨道的平方积分是否接近 1。弥散体系应增大边界，核区采样不足时应加密网格。
如只需 Cube 文件，可省略 HTML 选项及两个可视化依赖。

[PySCF Cube API](https://pyscf.org/pyscf_api_docs/pyscf.tools.html) ·
[scikit-image](https://github.com/scikit-image/scikit-image) ·
[Plotly](https://github.com/plotly/plotly.py)
