# Periodic tight binding · 周期性紧束缚计算

[periodic_xtb.py](../tools/periodic_xtb.py) evaluates complete 3D HIVE frames
with [tblite](https://github.com/tblite/tblite), an optional LGPL-3.0-or-later
library. It calls the [Python API](https://tblite.readthedocs.io/en/latest/api/python.html)
without vendoring or linking the library into the Rust program.

From the repository root in a separate Python 3.12 environment:

```sh
python3 -m pip install tblite==0.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/periodic_xtb.py tests/fixtures/qm-si8.xyz --steps 0 1 \
  --atomic-number Si=14 --angstrom-per-unit 1 > si.json
python3 -m unittest discover -s tests/python -p 'test_periodic_xtb.py' -v
```

The [test cell](../tests/fixtures/qm-si8.xyz) is synthetic. It contains the
eight sites of a conventional diamond cell with edge 5.43 Å. The second frame
moves site 0 by +0.04 Å along x. These are two geometries, with Step and Time
used as labels. In tblite 0.8.0, GFN2-xTB gives a cell energy increase of
about 0.01163 eV and a restoring force of −0.582 eV/Å along x. Tests verify
the negative energy derivative by centered differences.

**Sensitivity to the Hamiltonian.** Repeat with `--method GFN1-xTB` to get
a decrease of about 0.00525 eV and a force of +0.249 eV/Å. Centered differences
with a ±0.0005 Å step reproduce both force signs. The two parametrizations
disagree about the response of this small Γ-point cell. Check larger cells
and a converged periodic electronic-structure reference before inferring stability.
Compare changes within each model, never their absolute energy zeros.

## Reading the output · 结果解读

* Select specific steps of a fixed-composition XYZ or XYZ.gz. The result follows
  chronological order. Compare energies within the same cell and composition.
  Each record carries stable IDs, wrapped Cartesian coordinates, atomic charges,
  forces, energy relative to the first selected frame and the absolute model energy.
* Choose GFN2-xTB (default) or GFN1-xTB. The calculation uses neutral, even-electron
  cells, zero unpaired electrons and electronic temperature 0.00095 Hartree.
  Treat this as a semiempirical, Γ-point supercell diagnostic. Check parameter
  coverage, size convergence and higher-level references before drawing conclusions.
  The eight-site test does not validate a bulk material model.
* Bond-order pairs are unique distinct ID pairs above or equal to the chosen
  threshold (default 0.3). This compact matrix cannot distinguish individual
  periodic images. Bond orders depend on the electronic model and do not
  establish chemical reactions.
* To compare saved forces, also supply `--ev-per-energy-unit E`. With length
  conversion L, this multiplies each recorded force component by E/L. The output
  gives component RMSE and the largest per-atom vector error in eV/Å. Only use
  conservative, unclipped force samples with consistent units. Check whether the
  stored force includes thermostat or external contributions. Missing forces fail.
* Assign one atomic number per species. Verify the atomistic interpretation and
  length scale independently. A coarse-grained bead has no automatic mapping.
  Start with a few small cells. Electronic diagonalization is expensive and
  the bond-order matrix uses quadratic storage. No forces feed back into MD.

示例包含两帧人工构建的金刚石结构硅晶胞，第二帧仅将 0 号原子沿 x 方向移动
0.04 Å。脚本计算整胞能量、相对能量、原子力、电荷和键级。要求三维周期边界、
电中性、偶数电子及显式原子序数映射。请核实长度与能量换算，粗粒化珠子不可直接当原子。
可指定能量换算来对比经典力场与半经验量子力。请排除截断、热浴等影响。
在本例中，GFN1 与 GFN2 对同一位移给出了相反的能量变化方向，各自的原子力均通过了
能量差分检查。小晶胞测试用于检查计算流程，材料结论还需尺寸收敛和更高理论水平验证。
