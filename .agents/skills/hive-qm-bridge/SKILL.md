---
name: hive-qm-bridge
description: Connect Particle/Dance reduced-unit simulations to defensible electronic-structure checks. Use for QM 片段、周期 xTB、势能拟合、分子光谱 and choice of quantum reference.
---

First identify the physical mapping. Check atom versus bead, charge, multiplicity, periodicity, ID mapping and length and energy calibration. Do not convert an OLED host, solvent bead or trap to a nucleus based on its name. If calibration is absent, restrict conclusions to model units and offer a separate reference molecule or the synthetic test below.

Choose the branch supported by the input. Work from the project root in a separate Python environment with the dependencies specified by the selected guide.

- **Compact fragment or molecular XYZ.** Follow docs/MOLECULAR-QM.md. Check broken bonds and the omitted environment before choosing embedding. For vibrational spectra optimize at the same level and inspect the projected Hessian. For excitation spectra use docs/QM-UVVIS.md. Keep SCF convergence, basis, functional and charge with the results.
- **Complete periodic cell.** Follow docs/PERIODIC-XTB.md. The synthetic silicon regression is `python tools/periodic_xtb.py tests/fixtures/qm-si8.xyz --steps 0 1 --atomic-number Si=14 --angstrom-per-unit 1`. Repeat with --method GFN1-xTB. Compare signed changes within each Hamiltonian, inspect restoring forces and flag disagreements before drawing conclusions.
- **Fit a model interaction.** Follow docs/QUANTUM-MORSE.md for the separated reference, holdout points and unit conversion. Recheck the minimum and a finite-difference force against the exported parameters. Quantify interpolation and test transferability separately.

If available and relevant, use a PubChem skill to disambiguate a real molecular identity, or an OpenAlex literature-search skill to locate primary parameter sources. Verify the actual source table, DOI and units. Keep private structures local unless the user authorizes sending them. Record unresolved assumptions and distinguish software regression fixtures from measurements.
