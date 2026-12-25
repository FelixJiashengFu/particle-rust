# Particle/Dance

**English** · [简体中文](README.zh-CN.md) · [Download v0.18.1](https://github.com/FelixJiashengFu/particle-rust/releases/tag/v0.18.1) · [Bilingual PDF manual](https://github.com/FelixJiashengFu/particle-rust/releases/latest/download/Particle-Dance-User-Guide.pdf) · [User guide](docs/USER-GUIDE.en.md) · [Technical reference](docs/REFERENCE.en.md)

Particle/Dance is a desktop application for **molecular dynamics and electrochemistry**. Simulate particles on the GPU, inspect a trajectory, or open **Energy Lab** to analyze electrolysis measurements, adsorption energies and battery cycling records. Studio and its command-line tools run locally.

![Four GPU simulations showing ionic order, a silicon network, colloidal domains and argon-like clusters](docs/phase-gallery/images/cover-en.webp)

**New in v0.18.1 · Larger studies, more reliable results.** `sweep` continues after a crash, splits a study over several computers and adds seeds until the error is small enough. Long runs have checkpoints. The same seed gives the same result to the last bit, on the CPU with any number of threads and on the same GPU. Runs that exploded or missed their temperature are marked in every report. [Large studies](docs/STUDIES.md) · [Release notes](docs/release-notes/v0.18.1.md)

**Constant pressure and fluid properties.** Load preset **31 · Constant-Pressure Fluid** and drag the pressure or the temperature while the box finds its new density. `particle-dance fluid state` measures density, compressibility, thermal expansion and heat capacity. `particle-dance fluid viscosity` measures shear viscosity and self-diffusion. Both write a bilingual offline report with standard errors.

![A Lennard-Jones fluid at constant pressure with pressure controls and the density curve](docs/assets/fluid-en.png)

Densities agree with NIST reference data within 0.2 %, and the viscosity near the triple point is 3.22 ± 0.08 against a published 3.26 ± 0.03. [Guide and validation](docs/FLUIDS.md) · [2D free-energy landscapes](docs/LANDSCAPE.md) · [1D WHAM](docs/UMBRELLA.md) · [DeePMD cyclohexane](docs/deepmd-cyclohexane.md)

## Start with a dataset

Download and extract the [release for your computer](#download). Open **Workbench → Presets → Energy Lab** or press **Ctrl + Shift + E** (**⇧⌘E** on macOS). The four built-in examples work offline with no Python installation. A **Synthetic example** label identifies the demonstration data.

1. Choose an analysis. Use **Import CSV** or drop one UTF-8 CSV into the workspace. Expand **CSV columns** for the expected headers.
2. Check the units and parameters. Select **Run analysis** after editing a setting. Switch between individual results and condition summaries, or isolate one trace.
3. Select **Export report** and choose a parent folder. A new folder contains a standalone HTML report, CSV tables, full JSON results and SHA-256 checksums. **Back to Studio** returns to the current simulation.

![Native Energy Lab with electrolysis input controls, four synthetic hydrogen traces and run-level results](docs/energy-cases/studio-en.png)

| Research question | Start with | Read out |
| --- | --- | --- |
| How much H₂ did the stack produce? | [Electrolysis CSV](tools/examples/energy/hydrogen.csv) | [Charge, collected gas, apparent Faradaic efficiency and DC energy per kg](docs/energy-hydrogen.md) |
| Which adsorption site is closest to thermoneutral? | [External energy table](tools/examples/energy/her.csv) | [ΔG for one H at 0 V vs RHE and sensitivity to the assumed bounds](docs/energy-her.md) |
| When was low capacity first detected? | [Cycling CSV](tools/examples/energy/battery.csv) | [Retention, coulombic efficiency, right censoring and optional trend checks](docs/energy-battery.md) |
| How sensitive is transport to the fit window? | [Charge-displacement CSV](tools/examples/energy/transport.csv) | [Collective and self slopes in reduced units](docs/energy-transport.md) |

## Case 1 · How much electricity does a kilogram of hydrogen take?

[Hodges et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924184/#Tab2) report **40.4 kWh/kg H₂** at 1.506 V and 0.5 A/cm² for a capillary-fed cell. We reconstructed four steady operating points as constant endpoints and integrated electrical power. At that voltage the ideal calculation gives **40.045 kWh/kg H₂**.

![Four paired points compare published electricity use of 39.4–42.2 kWh per kg H₂ with ideal values of 39.088–41.880](docs/energy-cases/hydrogen-en.png)

**Reproduce the calculation.** Open **Water electrolysis**, import [the reconstructed input](docs/energy-cases/hodges-2022.csv), leave **Series cells** at 1 and mark the input as synthetic. Read the **kWh/kg (FE 100%)** column. The model uses two electrons per H₂ and a molar mass of 2.01588 g/mol. The ideal values are 0.76–0.88% below the rounded table values. [Calculation, constants and sensitivity check](docs/energy-cases/README.md#hydrogen)

The source table supplies no synchronized gas readings for these input rows. Collected H₂ and apparent Faradaic efficiency therefore stay blank. To analyze gas recovery, supply the measured cumulative amount at both endpoints. The stack DC calculation excludes auxiliary loads.

## Case 2 · Does an 80% crossing mean a battery has failed?

For cell **B0005**, the first recorded discharge was 1.85649 Ah. Capacity first fell to or below 80% of that value on discharge **101**, rose above it on **103 and 104**, and first reached the original study’s 1.4 Ah endpoint on **125**. The definition of the endpoint changes the reported lifetime.

![Four capacity traces first touch or fall below 80% at discharges 101, 61, 124 and 75. An inset shows B0005 recovering above the threshold.](docs/energy-cases/battery-en.png)

The figure uses **636 discharges** from four [NASA Ames cells](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) obtained through a [pinned public mirror](https://github.com/changyeon99/Battery-Data-Set/tree/5301bd7e469dc8a1320b55719629571f2c02b6fc). Each trace uses its own initial capacity. The discharge cutoffs varied, so these cells do not constitute matched replicates.

**Try the early-data check.** [Rebuild the chart inputs](docs/energy-cases/README.md#rebuild), import `battery.csv` into **Battery cycle life**, then repeat with only B0005’s first 80 discharges. Enable **Test a linear projection**. Training on 60 readings and holding out 20 gives a mean absolute error of **4.54 percentage points**. The tool withholds the projection and keeps the cell right-censored. This retrospective check does not validate a lifetime prediction model.

## From particle motion to transport

Load [dilute salt](presets/15_electrolyte_dilute.yml) and [concentrated salt](presets/16_electrolyte_concentrated.yml) to compare ion coordination. Export unwrapped positions, compute charge displacement with `trajectory charge-transport`, then fit the CSV in **Charge transport**. [Simulation protocol](docs/ELECTROLYTE-PRESETS.md) · [Fit windows and limits](docs/energy-transport.md)

A short-time slope depends on sampling, model charges and the fit window. It cannot establish a battery's cycle count. Likewise, **Hydrogen adsorption** screens supplied electronic energies. Reaction rates require additional kinetic evidence.

## Download

| System | Archive | Launch |
| --- | --- | --- |
| Windows x86-64 | [ZIP](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-windows-x86_64.zip) | `particle-dance.exe` |
| macOS Apple Silicon | [TAR.GZ](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-macos-aarch64.tar.gz) | `Particle-Dance.app` |
| macOS Intel | [TAR.GZ](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-macos-x86_64.tar.gz) | `Particle-Dance.app` |
| Linux x86-64 · glibc 2.39+ | [TAR.GZ](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-linux-x86_64.tar.gz) | `./particle-dance` |

Check the [SHA-256 sums](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/SHA256SUMS.txt) before running. Windows binaries are unsigned. macOS apps are ad hoc signed and unnotarized. Studio needs a compatible graphics driver. Minimal Ubuntu desktops may also need `libxkbcommon-x11-0`.

## Reproducible runs

From the extracted directory, replace `./particle-dance` with `.\particle-dance.exe` on Windows. The native `energy` commands work without a display or GPU. Use a new output directory for each analysis.

```sh
./particle-dance gui --energy battery
./particle-dance energy hydrogen docs/energy-cases/hodges-2022.csv --cells 1 --synthetic --out out/h2
./particle-dance energy battery tools/examples/energy/battery.csv --eol-pct 80 --out out/cells
./particle-dance energy her tools/examples/energy/her.csv --out out/sites
./particle-dance energy transport tools/examples/energy/transport.csv --start 1 --stop 4 --out out/ions
```

Building from source? Run `cargo build --release --locked -p hive-app` and use `target/release/particle-hive-rs`. [Build dependencies](docs/REFERENCE.en.md#build) · [Python tools and report verification](docs/ENERGY.md) · [Release notes](docs/release-notes/v0.18.1.md)

## Explore the simulator

- **Studio** — [28 presets](docs/REFERENCE.en.md#presets), [physics gallery](docs/phase-gallery/README.md), [interactive controls](docs/REFERENCE.en.md#commands) and [YAML examples](docs/REFERENCE.en.md#yaml).
- **Model validation** — [force equations](docs/REFERENCE.en.md#equations), [sampling diagnostics](docs/SAMPLING.md), [scattering](docs/SCATTERING.md), [paired seeds and OpenMM checks](docs/RESEARCH.md).
- **Large studies** — [resume, several computers, more seeds later, a target precision](docs/STUDIES.md).
- **Fluids** — [constant pressure, compressibility, viscosity and diffusion](docs/FLUIDS.md).
- **Materials and molecules** — [lattice defects](docs/MATERIALS-LAB.md), [molecular quantum chemistry](docs/MOLECULAR-QM.md), [periodic tight binding](docs/PERIODIC-XTB.md) and [contact histories](tools/CONTACTS.md).
- **Automation** — [read-only research MCP](docs/RESEARCH-MCP.md), [research ecosystem](docs/RESEARCH-ECOSYSTEM.md) and [technical reference](docs/REFERENCE.en.md).

Free for noncommercial use only, under the [PolyForm Noncommercial License 1.0.0](LICENSE) · [What this means](docs/LICENSING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Figure data and sources](docs/energy-cases/README.md)
