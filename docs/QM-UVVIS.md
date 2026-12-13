# Vertical excitations and UV–visible profiles · 垂直激发与紫外可见光谱

Use [qm_uvvis.py](../tools/qm_uvvis.py) with a closed-shell molecule or an
isolated fragment following the [molecular input rules](MOLECULAR-QM.md).
From the project root with Python 3.12:

```sh
python3 -m pip install pyscf==2.15.1 matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qm_uvvis.py tests/fixtures/qm-water.xyz --method pbe0 --states 6 \
  --spectrum-csv water.csv --fwhm-ev 0.2 --plot-svg water.svg > water.json
python3 -m unittest discover -s tests/python -p 'test_qm_uvvis.py'
```

The default HF reference uses TDHF. A DFT reference requests TDDFT.
Add `--tda` for the Tamm–Dancoff approximation. The program requires the requested
number of converged positive singlet roots. Use a stable ground-state reference
and check how basis, functional and geometry affect the spectrum.

The JSON contains excitation energies, wavelengths, transition dipoles and
length-gauge oscillator strengths. In the example the first root lies near
7.966 eV (155.64 nm). The second is nearly dark. The strongest of the six
computed transitions is the fifth. Truncating the roots truncates the spectrum.

The optional CSV and SVG broaden the lines using area-normalized Gaussians in
photon energy. FWHM is in eV. The CSV wavelength is an alternate coordinate.
Its ordinate remains strength **per eV**. To express it per nm multiply by
1239.841984332 divided by wavelength squared in nm. The grid omits negative
energies, which can truncate very wide peaks. The profile does not include
concentration, path length, solvent response or vibronic structure.
Matplotlib is needed only for SVG. Use fresh paths for both exports.

示例采用 PBE0/def2-SVP 计算水分子的六个单重激发态。第一条跃迁在约 155.64 nm，
第二条跃迁的振子强度接近零。高斯展宽在能量轴上完成。CSV 中的波长仅供定位，
纵轴仍为每 eV 的振子强度密度。不可直接解读为实验吸光度。增加计算态数并检查
基组、泛函和环境效应后，再对照实验光谱。

[PySCF linear-response methods](https://pyscf.org/user/tddft.html)
