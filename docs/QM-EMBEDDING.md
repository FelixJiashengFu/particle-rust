# Fixed-charge electrostatic embedding · 固定点电荷静电嵌入

[Compare a molecule with and without external charges](../tools/qm_embedding.py)
at the same geometry. Use the [molecular setup](MOLECULAR-QM.md), a closed-shell
singlet and an explicit charge table. Run in the repository root.

```sh
python3 -m pip install pyscf==2.15.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qm_embedding.py tests/fixtures/qm-water.xyz \
  --charges tests/fixtures/qm-field.csv --method pbe > field.json
python3 -m unittest discover -s tests/python -p 'test_qm_embedding.py'
```

The [molecular table](../tests/fixtures/qm-field.csv) uses the XYZ coordinate
frame in angstrom. Two fixed charges of ±0.2 e sit 3 Å on either side of the
oxygen along z. PBE/def2-SVP gives a molecular z dipole of 1.936 D in vacuum
and 1.767 D in this field. The reported dipoles exclude the external sites.
For a charged QM region the absolute dipole depends on the coordinate origin.

## Extract from a HIVE frame · 从轨迹按 ID 提取

```sh
printf 'id,charge_e\n253,1\n107,-1\n' > neighbors.csv
python3 tools/qm_embedding.py docs/phase-gallery/frames/ionic-film.xyz.gz \
  --step 50000 --ids 0 227 --element Cl=Cl --element Na=Na \
  --angstrom-per-unit 1 --charges neighbors.csv > embedded-pair.json
```

Here the CSV carries only IDs and charges. The positions come from the same
snapshot. Each external ID must have one consistent minimum image relative to
all selected QM atoms. All other particles are omitted. The gallery mapping
and charges are hypothetical and serve only to demonstrate the interface.
For either input, external IDs must be unique and distinct from QM IDs.
The default minimum separation of 1 Å is a numerical guard. Check the physical
validity of the environment separately, especially for electron spill-out near
positive charges.

The energy change includes the electron response and the electrostatic
coupling to the fixed sites. Forces on those sites include nuclear and
electronic contributions. This finite embedding omits charge–charge self
energy of the environment, van der Waals interactions, periodic electrostatics,
polarizable MM sites and covalent boundary treatments. No forces feed back
into the simulator. Avoid cutting bonds through the QM region.

同一几何结构分别进行真空与外部点电荷计算，得到能量差、诱导偶极、原子电荷变化、
量子区域的力和外部位点受到的力。示例中的水分子沿 z 方向的偶极分量降低约 0.169 D。
普通 XYZ 需提供外部电荷坐标，HIVE 轨迹只需提供粒子 ID 与电荷，未列出的粒子不参与。
该模型只处理有限个固定点电荷，未包含环境自身相互作用、周期长程项或动力学反馈。

[PySCF QM/MM documentation](https://pyscf.org/user/qmmm.html)
