# Particle/Dance v0.18.2 user guide

[Research workflows, cross-checks and agent tools](RESEARCH.md)

This guide covers Studio, its research workspaces and the command line. Start with installation and the first working session. To reproduce a result, keep inputs, program version, settings and outputs together.

Run commands in the extracted folder. In Windows PowerShell replace `./particle-dance` with `.\particle-dance.exe`. Multiline shell examples use a trailing backslash. In PowerShell remove the continuation backslashes and join the lines with spaces. From the source root, you may replace the executable with `cargo run --release -p hive-app --`.

Archives retain the `particle-hive-rs` entry point. Source builds use that binary name. Existing YAML, HIVE trajectories, `HIVE_BIN`, layouts and themes remain supported.

## Install and start

Download the [release](https://github.com/FelixJiashengFu/particle-rust-dance/releases) for your system and processor. Before extracting, compare the archive's SHA-256 with the matching filename in `SHA256SUMS.txt` from the same release. Keep the executable, presets, docs and tools together. Run these commands in the download directory after replacing the example filename.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\archive.zip
```

```sh
# macOS
shasum -a 256 archive.tar.gz
# Linux
sha256sum archive.tar.gz
```

Launch `./particle-dance` on Linux or macOS, or `.\particle-dance.exe` in Windows PowerShell. Studio and PNG rendering require a compatible adapter and driver. Supported backends include Metal on macOS, DirectX 12 or Vulkan on Windows and Vulkan on Linux. CPU-only numerical runs can omit the graphics adapter. Windows executables are unsigned.

For a source build, use a current stable Rust toolchain with the repository's lockfile. The [build reference](REFERENCE.en.md#build) lists prerequisites. Run these commands from the repository root.

```sh
cargo build --release --locked -p hive-app
./target/release/particle-hive-rs --help
cargo test --locked --workspace
```

On Debian or Ubuntu, the following packages support native compilation and X11 window creation. GPU integration tests need an adapter. A Mesa software Vulkan driver can help with functional testing, with lower throughput.

```sh
sudo apt-get update
sudo apt-get install -y pkg-config libfontconfig1-dev \
  libwayland-dev libxkbcommon-dev libxkbcommon-x11-0 \
  libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev
```

On macOS, open `Particle-Dance.app` in Finder or use the CLI beside it. The application has an ad hoc signature and is not notarized by Apple.

## First working session

Studio starts in English. To change the language, click **EN** at the top right or pass `--lang` at startup.

```sh
./particle-dance presets
./particle-dance validate presets/01_morse_liquids.yml
./particle-dance gui --preset 01_morse_liquids --lang en --fresh
```

![Select a workspace or preset at left, control playback above and inspect analytics at right.](assets/guide-v016-studio-en.png)

Select a preset, pause the run, adjust the live parameters, advance one step, and inspect a particle. Open Analytics to see sampled thermodynamics and structural measurements. Export an analytics bundle when you need both the numeric results and their provenance. Save YAML separately when you want to reproduce the simulation setup.

Check the CPU workflow without opening a graphics window.

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --steps 20 --thermo-every 2 \
  --out-dir results/smoke --out-xyz results/smoke.xyz
```

Check that `results/smoke/summary.json` and `results/smoke.xyz` exist. The trajectory option here saves a single final snapshot. This short run checks the workflow only. It cannot establish equilibrium or a phase.

## Use the Scientific Studio

The scene fills the window. The workbench contains Presets, Live Parameters, Annealing and YAML tabs. The inspector contains Visuals, Analytics and Appearance. The command palette (`Ctrl/⌘ K`) exposes actions that may be hidden by the current panel arrangement. `F1` opens the current shortcut sheet.

### Play, edit and reset

Pause/play with Space or the transport button. `.` advances one simulation step. `R` rebuilds the simulation from its current setup. Passes per frame control how many integration steps run in each displayed frame, not the integrator timestep. More passes can make the scene advance faster while lowering UI responsiveness.

Live Parameters exposes simulation controls and numeric force/species parameters. Fields declared with YAML `!param` tags receive their configured slider range. Timestep, velocity and force caps affect physics, whereas camera settings and coloring affect display. Some structural changes require a rebuild. Read validation messages and status toasts after applying a change.

Use **Clear** in the YAML tab to empty the draft and paste a new configuration. **Revert** restores the active YAML. The simulation keeps running with its current configuration until you apply a valid draft. Saving a dirty editor saves that editor text, including unapplied edits. Otherwise Save YAML serializes the effective setup including active overrides. YAML saves configuration, not a restart checkpoint containing positions, random-generator state or complete thermostat state.

Annealing stages set a target velocity-squared schedule over simulation steps. Use the Annealing tab to enable and inspect it. Time in the schedule follows simulated steps, not rendering or recording frame count. Thermostatted and annealed runs are not NVE energy-conservation experiments.

### Camera and particle tools

| Key | Tool / interaction |
| --- | --- |
| `1` | Orbit. Drag in 3D to rotate, in 2D to pan. |
| `2` | Inspect. Click a particle for its original ID and properties. |
| `3` | Attract brush. |
| `4` | Repel brush. |
| `5` | Vortex brush. |
| `6` | Heat brush. |
| `7` | Freeze brush. |
| `8` | Spawn particles of the selected species. |

Over the scene on a Mac trackpad, slide two fingers to pan, pinch to zoom and twist to rotate the view in its plane. Click and drag with Orbit selected to orbit a 3D scene. Native gesture availability on other devices depends on the driver.

With a mouse, drag the middle button or Shift+left to pan. Drag Alt/Option+left vertically to zoom, or Shift+Alt/Option+left horizontally to rotate in the view plane. The wheel zooms. Right-drag pans except with a 3D brush, where it orbits. With a brush selected, the wheel changes its radius and the unmodified primary button applies the brush. Spawn is rate-limited while held. Paused force brushes take effect when stepping. Spawn changes the particle collection directly.

`F` fits the scene, `O` toggles orthographic projection, `+/-` zoom, arrow keys orbit in 3D or pan in 2D, and Shift+arrows pan. Camera view buttons/palette provide isometric, XY, XZ and YZ views. `A` toggles auto-rotation, `N`/Shift+N cycle selected particles, and `G` toggles following the selected particle.

For keyboard brush control, select a brush and move focus away from buttons, sliders and editors. Arrow keys then move the brush reticle. Enter applies once. Shift+Enter toggles continuous actuation for a force brush. Shift+arrows still pan. Alt+Shift+Left or Right rolls a 3D view.

### Layout, appearance and shortcuts

Drag a panel's grip toward an edge to dock it, or away to float it. Resize the edge facing the scene. Two panels sharing an edge have a movable divider. A flick toward an edge collapses a panel to a peek tab. `[`/`]` toggle the two panels. Alt+arrows resize the active panel. Alt+`,` / Alt+`.` adjust the shared split. Layout presets and panel actions are also available through the palette.

Appearance offers themes, light/dark tone (`T`), accent colors, custom backdrops, transparency and motion preferences. These are interface settings, separate from simulation YAML. `--fresh` is useful when recovering an inconvenient saved layout. CLI help and some diagnostics remain in English. The GUI embeds the repository's `crates/hive-app/assets/fonts/LXGWWenKai-Regular.ttf` (LXGW WenKai, SIL Open Font License, see `OFL.txt`).

English is the default on every launch. Click **EN** in the upper right to cycle through **EN → 中文 → УКР → FR → DE → EN**. The tooltip always starts with **Switch language** and lists the five languages by their own names. Use `gui --lang fr` or `gui --lang de` to start directly in French or German.

Single-character shortcuts can be Enabled, Require Alt, or Disabled in the interface. Require Alt adds Alt to tool/play/reset/fit and other character shortcuts. Comma step-back remains available as a plain shortcut only in Enabled mode because Alt+comma controls the divider. Character shortcuts do not run while typing in a focused text editor. `Ctrl/⌘ K`, `Ctrl/⌘ O`, `Ctrl/⌘ S`, `Ctrl/⌘ Shift+S` and `F1` remain available regardless of the single-key mode. `Ctrl/⌘ O` opens YAML/trajectory, `Ctrl/⌘ S` opens Save YAML, and `Ctrl/⌘ Shift+S` saves a full studio screenshot.

#### Interface typeface

In **Appearance**, choose LXGW WenKai, Noto Sans CJK SC, Noto Serif CJK SC or ZCOOL XiaoWei. The interface previews the selected style immediately and remembers it when you reopen Studio. Scientific expressions use STIX Two Math for their variables, fractional rules and scripts.

### Visuals and linked analytics

Visuals controls particle coloring, colormap, scalar range, range lock/filtering, species visibility, rendering, bonds and scene appearance. A locked range makes successive images comparable. Without it a scalar color can change because the displayed range changed. Cluster and order colors require corresponding computed observables. Bonds are geometric render rules. Drawing a cylinder does not create a new force or chemical bond.

Analytics includes thermodynamics, speed histograms, RDF, MSD/diffusion, order metrics, clustering, structure factor and slab density. Adjust bin counts, RDF extent, density axis and DBSCAN radius/minimum points to suit the scale. Above 12,000 particles, automatic DBSCAN is paused. **Calculate** can still request it manually. The shared export pipeline omits DBSCAN above 20,000 particles by default and records the omission in the summary caveats. Linked plot selections can filter/highlight particles in the viewport. Clear the selection/filter before concluding particles disappeared physically.

### Material morphology

In **Analytics**, use the **Materials** shortcut to jump to **8. Material morphology** in the same panel. Choose species A and B, a contact cutoff, a profile axis and the number of slabs. Studio refreshes morphology automatically while Analytics is open and the snapshot fits the automatic-analysis limit, including when you scrub a trajectory. **Analyze latest snapshot** requests a refresh on demand.

Check **Sample step** before comparing results. When settings change, the previous plot remains visible with **Stale · Updating…** until a matching result arrives. **Save CSV** becomes available with a matching result. Drag horizontally across the composition profile to select a slab range in the viewport. A matching density plot shares the selection.

- **Contacts and coordination.** A pair closer than the cutoff counts once. For distinct species, $Z_{AB}=n_{AB}/N_A$ gives the mean number of B neighbors per A particle. Reverse coordination uses the B population. Periodic boxes use minimum-image distances. In preset 18, inspect the guest environment as host–guest affinity changes.
- **Aggregates.** Select the same species twice to count connected contact clusters, including singletons, and measure the largest cluster in particles. In preset 20 choose Emitter twice and use a cutoff of 1.5 to compare aggregation.
- **Interface overlap.** Bin both species along one axis, then normalize each profile by its species population. The overlap is $O=\sum_i\min(p_{A,i},p_{B,i})$. Zero means the species share no occupied slabs, and one means the normalized profiles along this axis are identical. In preset 19 use the y axis and compare the same number of slabs. A one-dimensional profile cannot resolve segregation perpendicular to that axis.

## Energy Lab

Use **Energy Lab** to analyze an electrolysis log, adsorption energies, cycling measurements or the charge displacements from a simulation. All four modes run locally in Rust. The built-in examples are synthetic and let you check the calculation before importing measurements.

### Start with a known result

1. Open **Workbench → Presets → Energy Lab**, press **Ctrl+Shift+E** (**⇧⌘E** on macOS) or run `./particle-dance gui --energy hydrogen`. Entering the workspace pauses Studio updates and stops an active recording.
2. Select a mode. Switching modes loads that mode’s example. Use **Load example** to return to it after working on your own data.
3. Expand **CSV columns**. Compare the header with your file, then use **Import CSV** or drop one file into the workspace. Import starts the analysis. Select **Mark as synthetic** for your own simulated data.
4. After editing **Analysis settings**, click **Run analysis**. Export stays disabled while changes are pending. Read **Data checks** before comparing rows.
5. Choose a metric and use **All traces** to isolate a run or restore the overview. The preview shows up to 12 traces together and 100 table rows. Export includes the complete results.

![Energy Lab showing four synthetic electrolysis runs and their measured and ideal hydrogen totals](energy-cases/studio-en.png)

Use a UTF-8 CSV with a single header, at most 32 MiB and 200,000 data rows. Keep the column names exactly as shown. Order may vary. Remove blank records, duplicate or extra columns, and units embedded in numeric cells. Leave unavailable optional values blank. Preserve the original CSV alongside the report.

The commands below start in the extracted release folder. On Windows use `.\particle-dance.exe` and join continued lines, removing the trailing backslashes. Use a fresh output path on each run.

### Water electrolysis

1. Select **Water electrolysis** and open [hydrogen.csv](../tools/examples/energy/hydrogen.csv). Set **Series cells** to **1**. Choose **Collected H₂ (mmol)**, then **Ideal H₂ (mmol)**.
2. Under **Individual results**, find S1. Its 600 C gives 3.10928 mmol of ideal hydrogen. The meter recorded 3.00978 mmol, giving 96.80% apparent Faradaic efficiency (FE). The stack used 0.31667 Wh.
3. Select **By condition**. The two Steady runs average 52.59 kWh per kg collected. The two Variable runs average 55.72. The synthetic comparison tests arithmetic. It cannot establish the effect of variable load in a real stack.

```sh
./particle-dance energy hydrogen tools/examples/energy/hydrogen.csv \
  --cells 1 --out hydrogen-en
```

#### Prepare a stack log

Group records by `condition` and `run_id`. Supply at least two readings per run, with strictly increasing nonnegative `time_s` in seconds, nonnegative `current_a` in amperes and total `stack_voltage_v` in volts. Voltage must be positive when current flows. Use one series count per file and account for parallel branches separately.

The program integrates current and instantaneous power by the trapezoidal rule. With N series cells and charge Q in coulombs, ideal H₂ in moles is NQ/(2F), where F ≈ 96,485.33 C/mol. Stack voltage already covers the entire stack.

The optional `cumulative_h2_mmol` column is the cumulative collection from all cells. Supply both endpoints or omit gas readings for that run. The initial reading is subtracted. Split a run at counter resets. Missing gas leaves FE undefined. If FE exceeds 100%, check timing, meter calibration and cell count. [Hydrogen calculation notes](energy-hydrogen.md)

### Hydrogen adsorption

1. Select **Hydrogen adsorption** and open [her.csv](../tools/examples/energy/her.csv). Each row describes one H adsorbed on a surface at 0 V versus the reversible hydrogen electrode (RHE). Supply the electronic energies and corrections from a consistent external calculation.
2. Read the point and vertical bounds in **ΔG (eV)**. For Surface A, the top site has ΔG = −0.03 ± 0.05 eV and the bridge site +0.06 ± 0.04 eV. Either can be closest to zero within those bounds.
3. Under **By condition**, check the nominal closest site. A blank site with multiple minima indicates a tie. In the export, `plausible_closest` flags each site that could be closest within the supplied bounds.

| Required fields | What to supply |
| --- | --- |
| `condition`, `site_id`, `reference_id` | Unique site per condition and a common reference across the file |
| `slab_ev`, `slab_h_ev`, `h2_ev` | Clean slab, slab with one H and H₂ energies in eV. Keep the clean slab energy fixed within a condition and H₂ energy fixed across the file |
| `delta_zpe_ev`, `t_delta_s_ev`, `other_ev` | Reaction zero-point correction, signed TΔS and other corrections in eV |
| `uncertainty_ev` | Nonnegative sensitivity bound in eV |

Compute ΔE = E(slab + H) − E(slab) − ½E(H₂), then ΔG = ΔE + ΔZPE − TΔS + other. For the top site, −0.28 + 0.04 − (−0.20) + 0.01 = −0.03 eV. Count each correction once. These bounds carry no confidence level. Near-zero ΔG alone cannot predict reaction rates. [Adsorption assumptions](energy-her.md)

```sh
./particle-dance energy her tools/examples/energy/her.csv \
  --out her-en
```

### Battery cycle life

1. Choose **Battery cycle life**, load [battery.csv](../tools/examples/energy/battery.csv) and set **Retention limit (%)** to **80**. Each cell starts at 100% of its first recorded discharge.
2. Compare **First at limit** with **EOL (interp.)**. B1 was above the limit at cycle 350 and first measured at or below it at 400. Linear interpolation estimates 354.05. B2 first reached the limit at 350.
3. Open **By condition**. Both A cells remained above the limit through cycle 400. These observations are **Right-censored**. Their subsequent lifetimes are unknown. With aligned inspections across at least two cells, **KM 50%** gives the Kaplan–Meier median detection cycle if reached.
4. Select **Test a linear projection** and rerun. For A1, the projected crossing near cycle 606 assumes unchanged fade. Keep that estimate separate from measured detections.

```sh
./particle-dance energy battery tools/examples/energy/battery.csv \
  --eol-pct 80 --project --out battery-en
```

Use one `condition` per `cell_id`, at least two strictly increasing nonnegative integer `cycle` values and `discharge_ah` in Ah. The first discharge must be positive. Divide mAh by 1,000. Optional `charge_ah` is the preceding positive charge. **CE (%)** is 100 times discharge divided by charge.

If a projection is blank, inspect `projection_status`. Only censored cells with at least eight readings qualify. Both fitted slopes must decline, full-fit R² must reach 0.95, and the held-out final quarter must have mean absolute error at most one percentage point. Extrapolation extends at most one observed cycle span beyond the last check. [Cycling methods](energy-battery.md)

### Charge transport

1. Select **Charge transport** and open [transport.csv](../tools/examples/energy/transport.csv). Set **First lag** to **1** and **Last lag** to **4**. The inclusive window contains seven sampled lag times. At least four are required.
2. Compare **MSD** and **σ(t)**. In **Fit**, the collective and self slopes are 12 and 24. Dividing by 2 × dimension × cell measure × kBT gives reduced conductivities of 0.4 and 0.8. The direct quotients at lag 1 are 0.5 and 1.0 because the fits have nonzero intercepts.
3. Review **Sensitivity (%)**. It compares the full fit with fits dropping the first or last quarter of lag points. Inspect changes above 20%, weak fits and low origin counts before interpreting a slope.

```sh
./particle-dance energy transport tools/examples/energy/transport.csv \
  --start 1 --stop 4 --out transport-en
```

#### From a simulated electrolyte to a fit

Use the unedited charge-displacement CSV from one neutral, fixed periodic cell with unwrapped positions. The following short CPU check uses preset 15. The first command saves positions every 20 steps. The second uses frames from step 600. The third selects eight lags in reduced time.

```sh
./particle-dance run presets/15_electrolyte_dilute.yml \
  --backend cpu --seed 42 --steps 1200 --xyz-every 20 \
  --thermo-every 20 --out-xyz dilute.xyz
./particle-dance trajectory charge-transport dilute.xyz \
  --charge Cation=1 --charge Anion=-1 --charge Solvent=0 \
  --kbt 0.5 --start-step 600 --max-lag 12 --out dilute-charge.csv
./particle-dance energy transport dilute-charge.csv \
  --start 0.12 --stop 0.40 --out dilute-fit
```

Keep the preset, seed, charge assignments and trajectory. Overlapping time origins are correlated. Repeat with independent seeds, larger boxes and longer trajectories to identify a diffusive regime. Reduced conductivity alone cannot establish SI conductivity or battery lifetime. [Transport checks](energy-transport.md)

### Save and verify a report

Choose **Export report** and select a parent folder. Studio creates a folder such as `energy-hydrogen`, adding a suffix if necessary. **Copy path** copies its location. Press **Esc** or **Back to Studio** to return.

| File | Use |
| --- | --- |
| `index.html` | Open the interactive report offline. Check for unpublished measurements before sharing |
| `summary.csv`, `conditions.csv` | Inspect individual results and grouped statistics, or fit metadata for transport |
| `results.json` | Recover parameters, warnings, series and source SHA-256 |
| `SHA256SUMS.txt` | Check the four output files against the saved hashes |

With Python 3.12 or later, verify the battery command’s report and its original input. A successful check prints `Checksums verified`. Use `--lang zh` on an energy analysis command to start the HTML report in Chinese.

```sh
python tools/energy.py verify battery-en \
  --source tools/examples/energy/battery.csv
```

## Cyclohexane with a neural potential

Follow the motion of a neutral, isolated C₆H₁₂ molecule near a chair conformation. Particle/Dance evaluates the embedded DeepPot-SE model on the CPU. No model download, Python environment or network connection is required.

![Cyclohexane chair, trajectory position and energy change.](assets/guide-v016-deepmd-en.png)

### Inspect one step, then a trajectory

1. Open **Workbench → Presets → DeePMD · Cyclohexane**, press **Ctrl+Shift+D** (**⇧⌘D** on macOS) or run `./particle-dance gui --deepmd`. Playback starts at 300 K. Click **Pause**, then **Restart** to return to step zero.
2. Select **Side view** and clear **Hydrogen** to see the carbon chair. Drag to rotate and scroll to zoom. Enable **Forces** to see projected arrows. Hiding hydrogens changes only the display.
3. Choose **Initial temperature (K)** between 50 and 450. Changing it clears the previous run and pauses. **One step** advances 0.5 fs. **Run** continues. The graph tracks **Mean C–C** across the six ring bonds.
4. Pause and drag **Trajectory step** to inspect a saved frame. Check **Total energy change** in meV relative to step zero. Returning to an earlier frame replays stored steps before integrating new ones.
5. Choose **Export XYZ + CSV** and a parent folder. The new `cyclohexane-deepmd` folder, possibly numbered, contains frames from step zero through the selected frame. Move the slider to the end first to export the entire run.

### Reproduce 500 fs of motion

```sh
./particle-dance deepmd --temperature 300 --steps 1000 \
  --out chair-run
```

The integrator uses velocity Verlet at 0.5 fs. The initial temperature rescales a fixed velocity pattern using 48 internal degrees of freedom. Energy then evolves under NVE conditions with no thermostat. Instantaneous temperature fluctuates. Repeating the same start does not produce an independent sample.

| File | Check |
| --- | --- |
| `cyclohexane.xyz` | Extended XYZ with 18 positions in Å and forces in eV/Å per frame |
| `observables.csv` | 1,001 rows including step zero. Time ends at 500 fs. Potential, kinetic and total energy are in eV |
| `metadata.json` | Model SHA-256, reference method, domain, units, step size and frame count |

In a v0.16.0 CPU run, the last mean C–C length was approximately 1.55772 Å and the total energy change was −1.7573 meV. The largest absolute change across the run was 2.5074 meV. Inspect the entire trace for drift. Energy conservation checks the integration and cannot establish agreement with electronic structure calculations.

### Evaluate one XYZ geometry

Generate one valid input from the bundled chair, then reevaluate its coordinates. Use new folders under an existing parent.

```sh
./particle-dance deepmd --steps 0 --out chair-zero
./particle-dance deepmd --xyz chair-zero/cyclohexane.xyz \
  --out chair-sp
```

1. Compare `potential_eV` from both commands. Both give about −6403.993039 eV. Small differences reflect coordinate rounding. The second calculation recomputes the forces.
2. For your own XYZ, use a single frame up to 64 KiB. Line one must be `18`. Line two is a comment. Follow with six C rows in ring order, then the two H atoms attached to C1, the two attached to C2 and so on. Begin each row with `C` or `H` and three Cartesian coordinates in Å.
3. Use `--xyz` alone or with `--out`. Omit both `--steps` and `--temperature`. A single point has no sampled velocities. Zero kinetic fields in its export do not describe a thermal ensemble.

### Model scope and stopped runs

The application performs inference with a fixed 42,882-parameter model. Training used 576 DPA-labeled configurations followed by 464 configurations labeled with PySCF DF-RKS PBE/def2-SVP energies and forces. A separate 64 frames guided model selection. The software does not retrain when you change temperature.

| Held-out chair frames | Relative energy RMSE (meV/atom) | Force-component RMSE (eV/Å) |
| --- | --- | --- |
| 32 later frames from the same trajectory | 0.953 | 0.0734 |
| 40 frames from an independent 450 K start | 1.957 | 0.0942 |

At **4,000 steps** the trajectory reaches its 2 ps limit. If the geometry warning appears earlier, Studio stops at the last valid frame. Check atom order and Å units. The guard tests ring puckering, bonded C–C distances of 1.31–1.77 Å, C–H distances of 0.90–1.28 Å and other pair distances of at least 1.32 Å. Passing these checks gives no error bound. The model excludes twist-boat structures, solvent effects and reactions. Do not use it to infer ring-flip barriers, rates or equilibrium populations. [Training, attribution and validation](deepmd-cyclohexane.md)

## Free Energy

Use **WHAM profiles** to reconstruct one collective variable (CV) from simulations with static harmonic restraints. Use **2D landscape** to compare populations from two coordinates sampled together at equilibrium. Both pages analyze CSV files and embedded examples offline. **Sampling & validation** adds eight one-dimensional tasks and five two-dimensional tasks through an optional Python environment.

### Measure a difference between two bins

1. Open **Workbench → Presets → Free Energy** or press **Ctrl+Shift+U** (**⇧⌘U** on macOS). From a terminal, use `./particle-dance gui --umbrella`. The **Double well** example runs automatically with 13 windows and 2,000 samples per window.
2. In **Analysis settings**, keep **Lower edge** −2, **Upper edge** 2, **Bins** 80 and **Coordinate** nm. Choose **Free energy**. Click near −1 nm, then **Set reference**. Select a bin near 0 nm. ΔF is the selected bin’s free energy minus the reference bin’s. Click the reference value to return to it.
3. Drag across the curve or adjust **Bin** to read the center, free energy, probability mass, raw count N and contributing windows. Switch to **Probability mass** to see how much probability lies inside each bin. **Bins near selection** gives the neighboring values. A gap means no observations.
4. Switch to **Confined LJ pair** for a radial example with 1,200 samples per window. Use 0.2–1.5 nm and 130 bins. The shared outer wall at 1.10 nm and the three-dimensional shell volume remain in the result. Interpret it as the separation distribution of this confined pair.

![The native WHAM curve, raw counts, comparison point and window overlaps](assets/umbrella-en.png)

The weighted histogram analysis method (WHAM) estimates the probability mass P of each equal-width bin after removing the window biases. It displays F / kBT = −ln(P / Pmax). Each curve has its own zero. Multiplying a dimensionless difference by RT gives a molar energy difference at temperature T. A maximum between two wells depends on the chosen coordinate and bin width.

### Bring in an umbrella simulation

Use a fixed temperature, the same underlying Hamiltonian and a single nonperiodic CV. Each production window must have sampled the stated restraint. Remove equilibration first. The ordinary particle simulator does not apply these umbrellas. Time-dependent bias, wrapped torsions or several simultaneous restraints fall outside this solver.

1. Prepare a plain UTF-8 CSV with this exact header, no byte order mark, quotes or blank lines. These four rows illustrate the fields only.

```csv
window,step,cv,center,kappa
w00,100,0.337,0.30,400
w00,200,0.344,0.30,400
w01,100,0.343,0.35,400
w01,200,0.372,0.35,400
```

2. Write each window as one contiguous block in increasing center order. Use unique labels of 1–64 ASCII letters, digits, underscores, dots or hyphens. Start with a letter, digit or underscore. Each window needs at least two rows with strictly increasing, uniformly spaced, nonnegative integer steps. Keep its center and positive stiffness fixed.
3. Use the same unit for `cv` and `center`. The reduced bias is κ(x − center)² / 2. Divide molar stiffness by RT in matching energy units before entering `kappa`. At 300 K, 1,000 kJ mol⁻¹ nm⁻² gives about 401 kBT nm⁻². To change nm to Å, multiply both coordinates by 10 and divide κ by 100.
4. On **WHAM profiles**, use **Import CSV** or drop one CSV onto the page. Keep any generated `windows.csv.json` beside `windows.csv`. Studio snapshots both files. If the original changes, import it again. Without metadata, change the default `reduced` label to `nm`, `angstrom` or `1` as appropriate. The label does no conversion.
5. Cover every sample with the bounds. Choose 2–16,384 equal bins. Interior edges go to the right bin and the last bin includes the upper edge. The file limit is 64 MiB, 1,000,000 observations and 2–256 windows. Select **Run analysis** after editing. **Reset settings** restores the input defaults.

The optional JSON must match the CSV’s SHA-256 digest and CV unit and specify a positive temperature. If supplied, `kappa_unit` must be `kBT / cv_unit^2`. Editing the CSV invalidates its original metadata. Regenerate both from the source.

### Decide whether the curve is usable

1. Expand **Window overlap**. Each bar sums the smaller normalized histogram masses shared with the next window. A value below 0.10 calls for inspection. A disconnected set of windows cannot establish relative offsets. Sample the missing range or add intermediate windows. Check results at several bin widths.
2. Review minima supported by fewer than 20 samples or only one window. Rare tail observations can set the zero. In **Solver settings**, the default tolerance is 10⁻⁹ for the largest change in a window offset, with 20,000 iterations. A small residual establishes numerical convergence only.
3. Enable **95% block bootstrap**. Try 200 replicates, 20 samples per block and seed 42 for the example, then **Run analysis**. For your own data, choose a block longer than the relevant correlation scale in retained frames. Leave at least four full blocks per window. Compare several lengths and independent runs.
4. Toggle **95%** to show the band. The solver draws circular blocks independently within each window, repeats WHAM and aligns results to the original minimum or a high-count bin if the minimum is weak. Each bin needs 90% valid draws out of 50–1,000 requested. The band shows pointwise 2.5th and 97.5th percentiles. Changing **Set reference** changes ΔF alone. The band cannot supply a confidence interval for an arbitrary pairwise difference.
5. Choose **Export report** and a parent folder. Open `free-energy-001/index.html` or the next numbered folder. It includes `windows.csv`, any sidecar, `profile.csv`, `overlap.csv`, `profile.json`, `SHA256SUMS.txt` and attached `mbar.json` or `analytic.json` when available. Export before switching data or rerunning. Inspect the included inputs before sharing.

### Set up Sampling & validation

Use a terminal in the extracted release folder containing `pyproject.toml` or the corresponding source root. Installation requires network access. Python 3.12 is the tested version. **For an existing 0.15 environment**, skip creation and point the second command at its interpreter. Install from the new folder to add the trajectory and landscape modules.

#### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade ".[umbrella]"
.\.venv\Scripts\python.exe -m pip show particle-hive-tools
```

#### macOS and Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade ".[umbrella]"
.venv/bin/python -m pip show particle-hive-tools
```

1. Open **Sampling & validation**. At **Trusted Python 3.12+ executable**, browse to the full path of `.venv\Scripts\python.exe` or `.venv/bin/python`. The environment variable `HIVE_GUI_PYTHON` can prefill this path before Studio starts.
2. Click **Check environment**. Verify the selected interpreter, a `particle-hive-tools` version matching the release and successful imports of OpenMM, PyMBAR, MDAnalysis, MDTraj, NumPy, SciPy and the study modules. Studio runs installed modules in isolated mode. If a module is missing, repeat the install with that exact interpreter. **Set up the optional tools** shows the install command.
3. Select an existing **Output folder**, then a **Research task**. Set its inputs and click **Run tool**. Each task creates a new subfolder with `run.log`. Use **Copy path** and **Run log** to find the output and diagnose errors. **Cancel** stops Python. During a multi-run study, the current native calculation may still finish. Treat cancelled output as incomplete.

The installed `particle-energy` command analyzes or verifies energy reports. Use `particle-distance` to extract a pair distance from a periodic HIVE trajectory. These commands display the accepted inputs.

```sh
particle-energy --help
particle-distance --help
```

### Run the eight one-dimensional tasks

#### Generate or convert windows

| Research task | What to enter | Result |
| --- | --- | --- |
| **OpenMM · Double well** | Start with seed 1729, 2,000 samples, 2,500 equilibration steps and 100 steps per sample. | 13 windows at 300 K, 4 fs step. |
| **OpenMM · Confined LJ pair** | Use seed 4739, 1,200 samples, 5,000 equilibration steps and stride 250. The 1 fs option doubles both step counts. | 13 windows. The 2 fs and 1 fs settings match in duration. |
| **PLUMED · Import COLVAR** | Browse to the window JSON manifest. Expand **Example manifest** and use **Copy JSON** to start. | Reads existing PRINT files and converts κ to reduced units. |
| **MDAnalysis · Pair distance** | Select a HIVE XYZ or XYZ.gz, two distinct persistent IDs, nm and ps per HIVE unit and inclusive step bounds. | `COLVAR` contains time in ps and distance in nm. `COLVAR.json` records validation. |

The first three tasks save `windows.csv` and its sidecar and load them into WHAM. The distance tool measures minimum-image distances in fixed orthorhombic films or bulk cells. Confirm the unit conversions and the time origin, since Time must equal Step × dt. Measuring a distance cannot add a restraint to an existing trajectory.

For PLUMED use a fixed harmonic RESTRAINT on one scalar, with zero slope. For files with header `#! FIELDS time d restraint.bias`, a manifest can read as follows.

```json
{
  "cv": "d", "cv_unit": "nm", "time_unit": "ps", "dt": 0.002,
  "temperature_k": 300, "energy_unit": "kJ/mol",
  "bias": "restraint.bias", "discard": 50,
  "windows": [
    {"label":"w0","file":"A/COLVAR","center":0.30,"kappa":1000},
    {"label":"w1","file":"B/COLVAR","center":0.35,"kappa":1000}
  ]
}
```

Keep relative paths inside the manifest folder. `dt` is the integration step in the time column’s unit, ps or fs. `discard` removes that many initial data rows per window. Use nm, angstrom or 1 for the CV and kJ/mol, kcal/mol or kBT for energy. The optional `bias` field checks the recorded energy against the spring. Print at least six decimal places. The importer reads files without running PLUMED.

#### Compare estimators and repeat studies

| Research task | Procedure and interpretation |
| --- | --- |
| **PyMBAR · Reweight** | Run WHAM first. Compare the identical CSV and grid. Enable optional RMSE and total variation (TV) limits. Tick independent-sample standard errors only with evidence for independence. Results in `mbar.json` overlay the curve. |
| **PyMBAR · Thin windows** | Each window needs at least eight nonconstant samples. Keep every ceil(g)-th sample using the estimated statistical inefficiency g. Studio loads `thinned.csv` on the same grid with bootstrap off. Compare again on that file. Keep the original sidecar with the original CSV. |
| **Analytic comparison** | Use an original OpenMM example with matching metadata. Inspect the overlay and `benchmark.json`. All core bins must be populated. Defaults allow 0.25 kBT core RMSE and 0.4 kBT double-well barrier error. |
| **Validation study · Four runs** | Select all cases or one of `well`, `well-replica`, `pair` and `pair-half`. For **Reanalyze saved windows**, select the prior `study` folder containing the named CSVs and sidecars. Inspect `study/study.json`, per-case reports and **Load CSV**. |

PyMBAR evaluates biases at each observation. The comparison covers all occupied bins after separately zeroing the minima. TV is half the sum of absolute probability differences. The study checks RMSE ≤0.05 kBT and TV ≤0.02. A second, offset-aligned result for bins with Kish ESS ≥20 helps expose tail sensitivity. It cannot turn a failed global check into a pass. Windows × retained samples must not exceed eight million.

The analytic check integrates each bin and fits one constant over the core, |x| ≤1.20 nm or 0.35–1.10 nm for the pair. The double well’s continuous barrier is 3 kBT. The 80-bin reference gives 2.98503 kBT because the bins average over finite widths. Neither the example nor its numerical tests establish a standard-state binding free energy.

### Reproduce a one-dimensional analysis in a terminal

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. The following blocks use shell line continuations. In PowerShell join continued lines and remove the terminal backslashes. Use `.\particle-dance.exe` in place of `./particle-dance`. Choose new output names for subsequent runs.

```sh
particle-windows openmm --seed 1729 --samples 10000 \
  --equil-steps 10000 --stride 100 --output well.csv
./particle-dance umbrella well.csv --min -2 --max 2 --bins 80 \
  --unit nm --bootstrap 200 --block-size 20 --seed 42 --out well
particle-mbar well.csv --min -2 --max 2 --bins 80 \
  --native well/profile.json --max-rmse 0.05 --max-tv 0.02 \
  --output mbar.json
particle-umbrella-benchmark well/profile.json well.csv.json \
  --output analytic.json
```

The longer four-run study creates the data needed for a saved-window replay. Open `study/well/index.html` after the first command.

```sh
particle-umbrella-study --binary ./particle-dance --out study
particle-umbrella-study --binary ./particle-dance \
  --saved study --case pair --out replay
```

## Two-coordinate landscapes

A two-dimensional map answers how often two coordinates occur together. Start with **Workbench → Presets → Free Energy → 2D landscape** or `./particle-dance gui --landscape`. The **Coupled rotors** example contains 36,000 independent draws from a five-site model. Bond lengths are 0.154 nm and angles are 112°. The two torsions are periodic. Frame numbers identify samples and carry no physical time.

![The four corners form region A on a periodic rotor landscape](assets/landscape-en.png)

### Compare two conformational regions

1. Choose **Inspect**. Click a cell or edit its X and Y bin indices. Switch among **Free energy**, **Probability** and **Weight ESS**. Grey cells have no positive weight. The top and right traces are marginal probabilities obtained by summing over the other axis.
2. Expand **Grid & sample range**. Use 36 bins per axis, −180° to 180°, with both axes periodic. The **Rows · 0-based** limits include both ends. For this example keep rows 0–35,999.
3. Enable **Compare regions A and B**. Use **Draw A** and **Draw B** to drag ordinary rectangles. To cross a seam enter bin indices directly. For A set X and Y to 33 → 2. This includes 33, 34, 35, 0, 1 and 2 on each axis. All four corners belong to the same region. For B use 21 → 26 on both axes. The regions must be disjoint.
4. Enable **95% interval for ΔF**. For these independent draws use 200 draws, block length 1 and seed 42. Select **Run analysis**. The old map remains visible until the new calculation completes. Check region bounds again after changing grid size. **Restore full grid** resets the choices.
5. Read **Region populations**. The difference ΔF / kBT = −ln[P(B) / P(A)] compares integrated probabilities. A positive value means B is less populated. It does not measure a transition barrier. Without positive mass in both regions, ΔF is undefined.

| Quantity | Known equilibrium | Seed 1729 |
| --- | ---: | ---: |
| P(A) | 17.6965% | 17.9583% |
| P(B) | 13.2720% | 12.8917% |
| ΔF / kBT | 0.28771 | 0.33147 |

The sample’s interval [0.29501, 0.37182] kBT misses the exact value even though the full-map TV of 0.06075 passes the 0.10 check. A map-wide test can miss a local discrepancy. Use independent repeats before interpreting a small difference.

### Import a paired CSV

Use **Import CSV** or drop one file onto the two-dimensional page. Each row describes the same frame for both coordinates. The header is exact. The following rows illustrate equal weights.

```csv
frame,time_ps,x,y,weight
0,0,-165.0,172.0,1
1,0.5,65.0,54.0,1
2,1.0,61.0,70.0,1
```

- Provide 2–1,000,000 rows within 128 MiB. Use strictly increasing uniform unsigned frame indices and uniformly increasing finite timestamps. Weights are finite, nonnegative linear relative weights with at least one positive value. Use 1 for ordinary equilibrium data. Biased data require justified reweighting before import.
- Keep a matching `paired.csv.json` beside `paired.csv`. Its digest binds the CSV to axis labels, units and periodicity. Without metadata both axes default to dimensionless linear coordinates. For signed torsions, enable **Periodic** on each appropriate axis and enter one full period. Metadata locks periodicity.
- Choose 2–512 equal bins per axis. A linear maximum belongs to the final bin. A periodic maximum wraps to the minimum. A linear observation outside the range fails the analysis. JSON cell order is Y × number of X bins + X, indexed from the lower left.

### Use the five two-dimensional tasks

#### Task 9 · 2D · Import trajectory

1. Select **Extract from trajectory…** or choose this task under **Sampling & validation**. To rehearse, tick **Use bundled rotor PDB and XTC**. For your own data, untick it and browse to the single-model PDB and matching XTC, DCD or TRR. Resolve alternate locations and verify atom order. Matching atom counts alone cannot prove identity.
2. Enter comma-separated indices using PDB file order starting at 1, independent of serial numbers. Two atoms give distance in nm, three an angle in degrees, four a signed torsion in [−180°, 180°). The bundled X and Y use `1,2,3,4` and `2,3,4,5`.
3. For external data, set **ps per input frame** to the spacing between saved frames before striding. Start is zero-based and inclusive. **Stop before frame** is exclusive. Stride 2 keeps every second frame. Time equals the original frame index multiplied by the supplied spacing.
4. Enable **PBC** only with valid orthorhombic boxes. Minimum images in space and angular wraparound are independent choices. The bundled file uses index spacing 1 and no spatial PBC.
5. Click **Run tool**. MDAnalysis and MDTraj evaluate the same coordinates. Differences above 0.00001 nm or 0.03° stop conversion. Check atom ordering, units, boxes and collinear torsions. Successful conversion loads `coordinates.csv` and its metadata.

#### Tasks 10–13 · Generate, check and export

| Research task | Action and output |
| --- | --- |
| **2D · Coupled rotors** | Enter seed 1729 and 36,000 frames, then run. The `rotors` folder contains PDB, XTC, CSV and JSON. Studio loads the CSV and remembers the generated files. |
| **2D · Rotor benchmark** | Select **Check rotors…** on the full example. Keep TV ≤0.10. The tool replays counts and compares against the discrete 720 × 720 Boltzmann grid. Read `benchmark.json`, missing probability mass and exact ΔF. Use the default grid if edges intersect discrete states. |
| **2D · Export PDB pair** | After comparing two populated regions, choose **Export A/B PDB…** and select the original matching files or the bundled pair. Open `representatives/A.pdb`, `B.pdb` and `frames.json`. |
| **2D · Interval coverage** | Use 20 independent seeds, 36,000 frames each and 200 bootstrap draws. The `coverage` folder contains `protocol.json`, `seeds.csv` and `coverage.json`. This task samples rotor coordinates directly. |

A representative is the positive-weight observation closest to the center of the most probable cell in its region, using bin widths as distance scales. Cell ties follow row-major order, then the earliest row wins. The example returns zero-based frames 26,716 and 14,894. The tool checks hashes, frame mapping and region membership. It writes raw coordinates rounded to 0.001 Å, without alignment or unwrapping. An arbitrary CSV alone cannot identify the original frames.

### Check support and save the analysis

Under **Sampling**, inspect connected components, the first-half versus last-half TV and the largest weight. Kish ESS = (Σw)² / Σw² identifies concentration of weight. It does not account for time correlation. Review split TV above 0.20 or undefined, multiple four-neighbor components, any weight above 10% of total, or over 5% of mass in cells with ESS below 5. Finer grids can raise split TV.

For a time series, discard equilibration, then choose blocks longer than the correlation scale with at least four blocks. Circular resampling keeps coordinates and weights together. At least 90% of 50–1,000 draws must support both regions. The interval treats the selected regions and weights as fixed. It cannot account for a state that was never sampled.

Across seeds 1729–1748, 19 of 20 intervals covered the known difference. The first seed was already examined and remains included. The 95% Wilson interval of 76.4%–99.1% describes uncertainty in the coverage rate. Real trajectories can have different coverage.

Select **Export report**, choose a parent folder and open `landscape-001/index.html`. The folder includes `paired.csv`, optional metadata, `cells.csv`, `marginals.csv`, `landscape.json`, any attached benchmark and `SHA256SUMS.txt`. Representative structures and the coverage study live in their separate task folders.

### Reproduce the rotor study

Run from the extracted release directory with the optional environment activated. The first command works without Python. Use the bundled PDB and XTC to recover the representatives.

```sh
./particle-dance landscape --example --out rotors \
  --bootstrap 200 --block-size 1 --seed 42
particle-rotors check --profile rotors/landscape.json \
  --output rotor-check.json
particle-frames --topology tools/examples/landscape/rotors.pdb \
  --trajectory tools/examples/landscape/rotors.xtc \
  --profile rotors/landscape.json --out representatives
particle-coverage --binary ./particle-dance --out coverage \
  --seeds 20 --frames 36000 --bootstrap 200
```

To test the entire file round trip, generate a fresh ensemble and extract its two torsions. For an external trajectory change the paths, atom indices and spacing, adding `--pbc` only for compatible periodic boxes.

```sh
particle-rotors generate --out fresh --seed 1729 --frames 36000
particle-cv --topology fresh/rotors.pdb --trajectory fresh/rotors.xtc \
  --x 1,2,3,4 --y 2,3,4,5 --frame-ps 1 --output paired.csv
./particle-dance landscape paired.csv --out mapped \
  --region-a 33,2,33,2 --region-b 21,26,21,26
```

## Molecular workbench and ZAO

Choose **Workbench → Presets → ZAO Workbench · Molecules**, use Ctrl+Shift+Z (⇧⌘Z on macOS) or run `./particle-dance gui --zao`. Studio pauses until you return. Select a conformer from the bundled aspirin example. Drag to rotate, right-drag to pan and scroll to zoom. Hover over a site for coordinates. Click two, three or four sites in sequence for a distance, angle or dihedral. Distances use Å.

![The offline aspirin example in ZAO Workbench.](assets/guide-v016-zao-en.png)

**Offline inspection.** Use **Open bundle** to reopen an exported ZAO directory, or **Open SDF/XYZ** for local coordinates. The local reader accepts up to 64 records in a V2000 SDF (4 MiB) or XYZ (2 MiB). Check atom order and inferred XYZ connectivity before comparing conformers. The plain XYZ reader assumes molecular coordinates in Å. For periodic HIVE replay, open the file in Studio instead.

```sh
./particle-dance gui --zao-bundle molecule.sdf
```

**Compare conformers.** The study shelf keeps multiple structures in the current session. Select a conformer and enable **Overlay ref**. Kabsch RMSD compares matched atom positions to the first conformer. With energies available, **Boltz %** uses relative energies in kcal/mol at 298.15 K. The percentages only describe the supplied candidates. Missing conformers, entropy and solvent effects can change physical populations.

**Local generation.** To generate new coordinates from a molecular string, connect to the separate Workbench application.

1. Start [ZAO Workbench](https://github.com/FelixJiashengFu/zao-workbench) locally. On macOS the panel can launch a copy installed in Applications. The client connects only to `127.0.0.1` on port 8765 by default. Change it with `gui --zao --zao-port N` or `zao --port N`.
2. Enter one connected SMILES, choose 1–8 candidates and click **Generate 3D conformers**. Alternatively, `gui --zao --zao-smiles CCCC` submits the request at startup. Workbench uses RDKit to embed, prune and optimize with MMFF94s or UFF. Pruning can reduce the count. Check convergence and unspecified stereocenters before comparing energies. ΔE is relative to the lowest returned energy.
3. Optionally click **Encode this molecule**. Workbench records a local job and its SMILES. ZAO samples its own conformers for a single 2048-dimensional molecular embedding. Model access is required and the first run may download weights. Some structures are filtered. Butane, for example, supports geometry generation but falls below the model’s molecular weight range. The panel retains the geometry on encoding failure.
4. **Copy XYZ** copies the selected geometry. **Export bundle** creates a new folder with one XYZ per conformer, an SDF with bonds, an energy table, metadata and SHA-256 checksums. Successful encoding adds `embedding.csv`. Feed angstrom coordinates into [molecular QM](MOLECULAR-QM.md) after checking charge and spin multiplicity. Reduced-unit coordinates need independent calibration. Embeddings do not supply simulation forces.

```sh
./particle-dance zao --smiles CCO --out ethanol
./particle-dance zao --smiles 'CC(=O)Oc1ccccc1C(=O)O' --count 6 \
  --encode --out aspirin
```

The CLI requires a new `--out` directory. With `--encode` it publishes only a complete bundle with a finite embedding. Omit the flag for geometry alone.

## Materials lab

Choose **Presets → Materials lab** or use ⌘ L on macOS and Ctrl L on Windows or Linux. Studio holds the original simulation. **Back to Studio** returns to it. Export any results you want to keep before leaving the lab or changing models.

![Real-space structure and reciprocal-space section of the graphene preset.](assets/guide-v016-lab-en.png)

```sh
./particle-dance gui --lab --preset 21 --lang en
```

### Structure probe and ruler

Start with preset 21. Click two of the 392 carbon sites to measure separation. Click a third to read the angle at the middle site. Click empty space to clear the ruler. Distances use minimum images and all physical coordinates, including depth in 3D projections. If two sites coincide on screen, change the section and preview again. The projection omits links crossing a periodic face while the analysis counts them.

In **Neighbor shell**, set center and neighbor species and a strict distance cutoff. The mismatch fraction counts centers whose coordination differs from the chosen target. Set the target to zero to disable this test. Check the radius, target and angle after changing species. The angular quantity is RMS deviation from the reference angle. A ring marks a geometric deviation, which can also reflect thermal motion or a free surface.

The reciprocal section uses unit weights. It omits the origin and shows both signs of each wavevector. With preset 30 at step zero and XY order 12, compare the full cell against Ni alone. The (6, 0) mode changes from approximately zero to 216. The full-cell intensity at (12, 0) is 432. Experimental diffraction requires additional information such as scattering factors.

### Vacancies, substitutions and strain

```sh
./particle-dance crystal --preset 22 --tiles 2,1,1 --strain=2,-1,0 \
  --from S --edits 10 --seed 73 --out mos2-vac.yml
./particle-dance gui mos2-vac.yml --lab --lang en
./particle-dance crystal --preset 24 --from Cr --to Ni --edits 12 \
  --out substituted.yml
```

The first sample doubles the cell along x, stretches x by 2%, compresses y by 1% and removes ten S sites. At step zero, using a Mo–S radius of 2.22, 173 Mo centers have six neighbors, 24 have five and three have four. The mean is 5.85. The alloy example replaces 12 Cr sites with Ni. Check the interactions and composition. Editing adds no missing force parameters, charge compensation or relaxation.

The editor needs an orthorhombic periodic `initialCell`. Each repeat multiplier must be 1–12. Each diagonal strain must be within ±15%. For films keep the z multiplier at one and z strain at zero. Defects support up to 4,096 sites before editing. A saved, explicitly labelled basis keeps the same occupancy across velocity seeds. **Save model YAML** stores a setup. **Load into Studio** starts a new GPU run. Resolve unsaved YAML edits before replacing the active model.

### Comparisons and reports

```sh
./particle-dance lab --preset 21 --values 4,28,65 --seeds 17,42,73 \
  --steps 3000 --discard 1000 --samples 8 --out graphene-lab
```

In **Experiments**, choose a parameter, range, number of conditions, seeds and sampling window. The GUI uses evenly spaced values. The CLI accepts distinct values in a specified order. For a model with several sliders, pass the full `--param` path. The example samples every 250 steps from 1,250 to 3,000 inclusive. Average frames within each trajectory first, then across the three seeds. The change from the first condition uses paired differences per seed. Error bars are standard errors across seeds. One seed cannot provide an estimated SEM.

Select a result to view sampled frames. **First seed · last frame** is an actual snapshot. Previews and comparisons use step zero as reference. The local nonaffine residual D²min sums squared errors after fitting the best local linear transformation to the original neighbors. Insufficient or rank-deficient shells are excluded. An isolated Studio capture has no time reference.

The lab supports up to 8,192 sites. Matched runs require fixed species. The CLI accepts up to 12 conditions, the GUI up to nine. Other limits are 16 seeds, 64 retained frames per run, 100,000 steps, 500 million particle steps and 96 neighbors per center. Keep the cutoff below half the shortest periodic length. Use `run` or `sweep` for large or reactive systems.

Open `index.html` locally to change metric, condition and color mode. Rerun `condition-*.yml` with the chosen seed. The export includes `summary.csv` for condition comparisons, `samples.csv` for frame readings, `sites.csv` and `modes.csv` for example frames, and `study.json` for the plan and results. Check coordination and temperature before interpreting angles. At angular strength 8 the diamond model can lose fourfold coordination.

### Crystal scans and selected frames

Use `lab --sweep` to compare `strain-x`, `strain-y`, `strain-z`, `strain-iso` or `defect-count` on compatible crystals. Use `--param` for a model slider instead. A defect scan requires `--from`. Add `--to` for a substitution or omit it for vacancies. Keep `--edit-seed` fixed to control defect placement and `--seeds` for velocity replicas. The short scan below tests three strains in percent, two seeds and three samples per run.

```sh
./particle-dance lab --preset 21 --sweep strain-x \
  --values=0,1,2 --baseline 0 --seeds 17,42 \
  --steps 24 --discard 12 --samples 3 \
  --export-seed 42 --export-step 20 --out strain-test
```

The retained steps are 16, 20 and 24. `--baseline 0` selects the first condition for paired differences. `--export-seed` and `--export-step` choose one of the retained frames for `sites.csv` and `modes.csv`. Use `--center`, `--neighbor`, `--cutoff`, `--target` and `--angle` to define the shell. `--plane`, `--order` and `--scatter-species` select the reciprocal section. Open the saved study with `gui --bundle strain-test`.

## Contact mixing across species

In **Analytics → Material morphology**, set the contact cutoff and calculate. For mixtures, read unlike contacts, the random baseline, the largest same-species domain and the selected pair’s enrichment. **Copy all pairs as CSV** includes both like and unlike pairs. Recalculate after changing the settings.

Periodic trajectories use minimum images. Each unordered pair strictly inside the cutoff counts once. The cutoff may not exceed half the shortest periodic side. Random relabeling preserves positions and species counts. With N particles, the expected share of unlike pair i,j is `2 nᵢ nⱼ / [N (N−1)]`. Enrichment divides the measured share by this reference. A dash marks an undefined quantity, including zero denominators. Domains connect only like particles and include isolated particles as singletons.

```sh
./particle-dance trajectory mixing \
  docs/phase-gallery/frames/colloid-demixing.xyz.gz \
  --cutoff 3.6 --format html --out mixing.html
```

Open the report offline. Drag the slider or click the curve, switch metrics and change language. At steps 0, 2000 and 12000, unlike contacts account for 49.155%, 12.669% and 0.927%. A drop alone cannot establish phase separation. Check the spatial distribution, cutoff sensitivity and independent seeds.

The default is a per-frame CSV. Use `--pairs` for pair CSV or `--format json` for all measurements. Both step bounds, `--start-step` and `--stop-step`, are inclusive. `--every K` samples from the first retained frame. `--out` creates a new file.

## Constant pressure, viscosity and diffusion

Use this chapter for the density a fluid takes at a given pressure, its compressibility and heat capacity, its shear viscosity and its self-diffusion. The method, a comparison with published data and the limits are in the [fluid guide](FLUIDS.md).

![Preset 31 in Studio. Left, the barostat settings. Right, the density curve of the running fluid.](assets/fluid-en.png)

1. Load preset 31 and open **Params**. The first slider sets the squared speed, three times the temperature. The second sets the pressure. Watch the box outline, and the density curve in **Analytics**.
2. In your own model choose **Barostat → Cell rescaling (NPT)** and a **Target pressure**. Constant pressure needs periodic boundaries, an active thermostat and a finite cutoff for every interaction. `validate` explains what is missing.
3. Set **Compressibility estimate** near the real value. A liquid has about 0.05–0.3 in reduced units, a dilute gas about 1/P. The estimate and **Barostat time** change the pace of the box, not the averages.

### Equation of state with `fluid state`

```sh
./particle-dance fluid state --preset 31 --backend cpu \
  --temperature 1.0 --pressure 0.9132 --seeds 1,2,3,4 \
  --equilibrate 5000 --steps 20000 --out results/state
```

Open `results/state/index.html`. It lists density, energy, enthalpy, compressibility, thermal expansion, heat capacity and two checks, the internal pressure and the kinetic temperature. `samples.csv` holds every sample and `final_seed1.xyz` the last frame of the first run. Read the warnings before the numbers. Fluctuation quantities need much longer runs than the density.

### Viscosity with `fluid viscosity`

```sh
./particle-dance fluid viscosity --preset 31 --backend cpu \
  --temperature 1.0 --density 0.7 --seeds 1,2,3,4 \
  --equilibrate 5000 --steps 20000 --window 3 --out results/viscosity
```

The runs equilibrate with a thermostat and continue at constant energy in a fixed box. In the report, the running integral must level off well before the end of the window. `viscosity.csv` and `displacement.csv` hold the curves. Self-diffusion is listed per species, and for cubic boxes also extrapolated to an infinite system. This short example has an error near 10%. Use the default eight seeds and 100,000 steps for a result.

## Statistics and interpretation

Thermodynamic plots include kinetic/potential/total energy, temperature, mean squared velocity and pressure. The summary records analysis settings, effective configuration and provenance. Statistical cards include sample counts, means, standard deviations/block estimates, drift diagnostics and ensemble-dependent quantities such as heat capacity. Samples from nearby steps are correlated. Many samples do not automatically imply many independent observations.

The default equilibration discard is 20% of thermodynamic samples. Increase it only with a physical reason and inspect drift. MSD uses unwrapped motion across periodic boundaries. Diffusion is derived from a late-window linear fit with the dimensional factor. The default skips the first 30% of the time span. Inspect slope, fit quality and anomalous exponent before interpreting a diffusion coefficient. Very short runs, ballistic motion, confinement, changing populations and strong driven motion can make it misleading.

2D order uses $\psi_4$ and $\psi_6$, and 3D uses Steinhardt $q_4$ and $q_6$. Differently oriented crystallites can have high local order but low global order. The neighbor cutoff matters. RDF shells and coordination numbers depend on binning and cutoff. Structure factor depends on the sampled spatial arrangement. DBSCAN is a geometric grouping with noise labels, not a chemical species detector.

Values use the configuration's simulation units. The program does not infer SI conversions from names such as water or NaCl. Consult [the equations and conventions](REFERENCE.en.md#equations) and [architecture](ARCHITECTURE.md) before using results quantitatively.

## Rewind, trajectories, saves and exports

The live timeline captures snapshots with a default stride of 50 simulation steps and a 256 MiB ring-buffer budget. Old frames are evicted. It is not an unlimited recording of every integration step. Comma steps backward, the timeline seeks recorded frames, and Play in replay mode advances buffered frames at approximately 30 fps. Return/Resume Live restores the live tip. Historical viewing does not append replayed frames to live thermodynamic/MSD history.

Open or drag in `.xyz`, `.extxyz`, `.xyz.gz` or `.extxyz.gz`. Studio reads available Extended XYZ fields such as unwrapped coordinates, local counts, cluster IDs, species masses and radii, and embedded order parameters. On load it populates thermodynamics and MSD history, plus order history when the trajectory contains order data. Scrubbing backward preserves the loaded order series.

**Imported pressure is kinetic only.** XYZ frames omit the interaction virial. The thermodynamics panel and export provenance identify the affected imported samples. Use the original run’s thermodynamics export for pressure including interactions. Keep the original YAML and provenance for the physical setup, because coordinates alone cannot recover the force field or stochastic and integrator state.

The file and decoded trajectory each have a 256 MiB loading limit. The in-memory timeline budget can further limit the frames available for scrubbing.

| Save/export | What it preserves |
| --- | --- |
| YAML | Setup and parameter values. Dirty editor text takes precedence. |
| Extended XYZ snapshot | Current coordinates, IDs/species and supported particle properties. Optional cached analysis columns are included after recomputation for the exported coordinates, within the size guard. |
| Extended XYZ trajectory | Only frames still buffered or loaded. |
| Thermodynamics CSV | Recorded time series. |
| Individual analytics CSV | The corresponding computed curve or assignments. Compute/refresh first. |
| JSON summary | Configuration/provenance, current observables and available history statistics. |
| Analytics bundle | `manifest.json`, `summary.json` and available CSV measurements. Inspect the manifest and warnings for omissions. |
| Scene PNG | Offscreen particle scene, normally `1920 × 1080` from the GUI Save PNG action. |
| Studio screenshot | The full interface including panels. |
| PNG recording | A sequence of scene images, not an encoded video or restart file. |

**Export scope.** Choose **Active selection** for Extended XYZ snapshots and trajectories, JSON summaries and analytics bundles. Each trajectory frame is filtered separately. Summary and bundle exports describe the selected particles in the current frame. Pressure uses only the kinetic term in the full box volume. Potential energy sums the selected particles’ stored contributions, which can include interactions with their surroundings. No system-wide MSD or diffusion fit is copied into that selection. Order and DBSCAN filters require at most 20,000 particles per input frame. For larger frames use a species, position or speed filter, or select **All particles**.

With **All particles**, summary and bundle histories end at the displayed frame. Exporting leaves later frames available for replay. Cluster CSVs contain one row per particle, including noise, sorted by original ID.

GUI analytics bundle/JSON export refreshes missing or stale observables subject to size guards, even when Analytics is closed. Individual CSV exports use their currently computed curves. Snapshot observables and history statistics have different time coverage. Inspect provenance and sample counts.

PNG recording asks for a directory, starts playback, and captures every second rendered frame, up to 600 accepted frames by default. Encoding uses a bounded queue of six frames. Capture skips frames under backpressure. Stopping drains pending writes and reports success or a disk error. Recording pauses with the simulation. Use an empty directory because frame names start at `frame_00000.png` and can overwrite matching previous names. Constant simulation time between recorded images is not guaranteed. For a deterministic time cadence, export XYZ with `run --xyz-every` instead.

## Command reference

Run `./particle-dance --version` to identify the executable. Use `--help` after a command or subcommand, such as `trajectory mixing --help`. With no subcommand the program launches Studio. Preset lookup accepts an ID, short name, numeric prefix or substring. Use a full ID in scripts because substring lookup takes the first match. For simulations, supply either a YAML file or `--preset`.

### `gui [FILE]`

Use a YAML model, Extended XYZ trajectory or study directory as `FILE`. For trajectory replay, supply the matching YAML or preset if available. Check species and geometry if Studio rejects a mismatch.

| Option | Meaning |
| --- | --- |
| `--preset ID` | Initial built-in preset. Default is `01_morse_liquids`. |
| `--config PATH` | Supply a YAML model, including when opening a trajectory. Conflicts with `--preset` and with a positional YAML file. |
| `--bundle DIR` | Open a `hive-study/2` directory containing `manifest.json`. |
| `--landscape` | Open Free Energy directly on the two-coordinate landscape. |
| `--umbrella` | Open Free Energy on the one-coordinate WHAM page. |
| `--deepmd` | Open the built-in cyclohexane workspace. |
| `--energy [MODE]` | Open Energy Lab in `hydrogen` (default), `her`, `battery` or `transport` mode. |
| `--energy-csv PATH` | Load a CSV at startup. Requires `--energy`. |
| `--zao` | Open ZAO Workbench. Add `--zao-smiles TEXT` or `--zao-port N` for a local request. |
| `--zao-bundle PATH` | Open a saved ZAO directory or local molecular file offline. |
| `--lab` | Open Materials lab. If no source is specified, start with 21, graphene. |
| `--lang en\|zh\|uk\|fr\|de` | Choose English (default), Chinese, Ukrainian, French or German for this session. |
| `--fresh` | Ignore saved interface preferences and do not overwrite them. |
| `--theme ID` | Initial theme. List choices with `themes`. An unknown GUI theme logs a warning. |
| `--layout NAME` | `classic`, `mirrored`, `bottom-drawer`, `stacked-right`, `floating`, or `focus`. |
| `--exit-after-frames N` | Exit after N rendered frames. Simulation steps per frame may vary. |
| `--screenshot PATH` | Save a live-window screenshot before automated exit. Use together with `--exit-after-frames`. |

```sh
./particle-dance presets/07_ionic_nacl_crystal.yml --lang en
./particle-dance gui --preset 18_oled_host_guest \
  --theme rice_paper --layout bottom-drawer
./particle-dance gui --fresh --exit-after-frames 30 \
  --screenshot studio.png
```

Choose one startup workspace. Use `gui --landscape`, `gui --umbrella` or `gui --deepmd` on their own, without a Studio model or file argument. To switch workspaces, return to Studio and open **Workbench → Presets**. Entering a workspace stops active PNG recording.

Automated sessions count rendered frames, skip saving preferences and can request a full-window PNG. On a capture failure Studio may fall back to a scene-only PNG. Check the file before using it as an interface screenshot. The hidden `--ui-demo` option supports `palette`, `help`, `analytics`, `brush`, `inspect`, `appearance`, `stats`, `materials`, `lab-scan` and `params`.

### `run [CONFIG_YML]`

Supply a file or `--preset ID`. Default backend is GPU, seed is `42`, and length is `1000` steps.

| Option | Meaning |
| --- | --- |
| `--backend cpu\|gpu` | Simulation execution backend. |
| `--steps N`, `--seed N` | Step count and deterministic random seed. |
| `--start-from PATH` | Start from a saved Extended XYZ frame. The file supplies particles, box, velocities, unwrapped positions and step. An explicit zero velocity means rest. Only a missing velocity column triggers thermal initialization. `--set` cannot change what the frame decides. |
| `--start-frame INDEX\|last` | Frame of that file. The default is `last`. |
| `--checkpoint PATH` | Save the complete run at the start, about every 5 minutes and at the end. |
| `--checkpoint-every K` | Save it every K steps instead. |
| `--resume` | Continue from the checkpoint, or start if there is none yet. |
| `--overwrite` | Replace a trajectory or checkpoint that already exists. |
| `--set PATH=VALUE` | Repeatable numeric parameter override. |
| `--out-xyz PATH` | Final Extended XYZ snapshot, or trajectory with `--xyz-every K`. |
| `--xyz-every K` | For positive K, write the initial frame, every K steps and the final frame. Omit for final only. |
| `--xyz-include-analytics` | Include per-particle order and cluster fields on regularly exported XYZ frames. This adds computation and disk usage. |
| `--out-csv PATH` | Thermodynamics time series. |
| `--thermo-every K` | Sample interval. Default aims for about 400 intervals. Zero selects automatic sampling. |
| `--order-every K` | Sample order history every K steps. Automatic sampling targets about 64 intervals aligned with thermodynamic sampling. |
| `--out-json PATH` | Run summary and statistics. |
| `--out-speeds PATH` | Speed histogram and Maxwell–Boltzmann reference curve. |
| `--out-rdf PATH` | Total and species-pair radial distribution curves. |
| `--out-msd PATH` | Mean squared displacement versus elapsed time. |
| `--out-clusters PATH` | DBSCAN assignments indexed by original particle ID. |
| `--out-sq PATH` | Static structure factor. |
| `--out-density PATH` | Density profile. |
| `--out-materials PATH` | Material morphology CSV with contact counts, coordination, aggregates or overlap, and slab profiles. |
| `--out-mixing PATH` | Contact mixing CSV by species pair for the final configuration. |
| `--out-dir DIR` | Complete analytics bundle with manifest, summary, and available curve CSVs. |
| `--include-curves` | Include raw curve arrays inside the summary JSON. |
| `--equilibration-discard FRAC` | Fraction of thermodynamic samples discarded initially. Default `0.2`, allowed `0..=0.9`. Also accepts `--stats-discard`. |
| `--msd-fit-skip FRAC` | Fraction of the MSD time span skipped before fitting. Default `0.3`, allowed `0..=0.9`. |
| `--render-png PATH` | Render the final state. Requires a GPU even with CPU stepping. |
| `--width W`, `--height H` | Final PNG size, default `1280 × 720`. Each dimension `1..=16384`, subject to adapter limits. |

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=128 --set simulation.targetVelocity=1.5 \
  --steps 1000 --seed 7 --thermo-every 10 --xyz-every 100 \
  --out-xyz results/liquid.xyz --out-dir results/liquid --include-curves
```

A long run can survive a crash, a power cut or a time limit. Give it a checkpoint and start it with `--resume` every time.

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu --steps 20000 \
  --thermo-every 50 --order-every 500 --checkpoint results/long.ckpt --resume \
  --out-dir results/long
```

A resumed run writes the same files as an uninterrupted one, apart from the measured `wall_seconds`. A checkpoint of another configuration, seed, backend, sampling or program version is refused, and the message names the difference. On other hardware the run continues with a warning. A larger `--steps` extends a run. Set `--thermo-every` and `--order-every` in that case, because their defaults depend on the length. Use a separate file for each output and keep the original trajectory compression when resuming. Only one process can work on a checkpoint. `--start-from` does something else: it begins a new run from one frame and does not keep the state of a Nosé–Hoover thermostat.

All output paths are checked before the first step. An existing trajectory is replaced only with `--overwrite`. If an export fails at the end, the others are still written and the exit code is not zero. The progress of runs longer than five seconds appears on stderr.

At the end `run` warns if the system exploded or missed the target temperature. [How these signs are found](STUDIES.md)

Simulation time is the accumulated integration timestep, not wall-clock time. XYZ cadence and thermodynamic cadence are independent. `--steps 0` exports the initial state. A single state cannot provide a meaningful diffusion fit or time-series uncertainty.

### `fluid state` and `fluid viscosity`

Both take a YAML file or `--preset ID` and write a new directory, given by `--out`, with a bilingual report, tables, JSON, the exact configuration, RO-Crate metadata and checksums.

| Option | Default and meaning |
| --- | --- |
| `--temperature T` | Temperature. Without it, `targetVelocity`/d of the configuration. |
| `--seeds S1,S2,...` | `1,2,3,4,5,6,7,8`. One independent run per seed. |
| `--equilibrate N`, `--steps N` | `20000` and `100000`. Steps before sampling, and sampled steps, of each run. `viscosity` adds half as many steps before sampling to find the mean energy. |
| `--backend gpu\|cpu`, `--set PATH=VALUE` | As in `run`. |
| `--pressure P` | `state` only. Imposed pressure. Required if the configuration has no `targetPressure`. |
| `--density RHO` | `viscosity` only. Scales the box to this number density. Required for a constant-pressure configuration. |
| `--sample-every N` | Steps between samples, `20` for `state` and `5` for `viscosity`. |
| `--window TIME` | `viscosity` only, `5`. Upper limit of the Green–Kubo integral. |
| `--diffusion-window TIME` | `viscosity` only. Longest displacement time, by default a tenth of the sampled time. |

`particle-fluid-benchmark --binary ./particle-dance --out checks` repeats the comparison with NIST reference data. To run other checks, name them before the options. `response` tests the volume fluctuations, `openmm` compares with OpenMM and `transport` with published viscosities.

### `analyze TRAJECTORY_XYZ`

Use this CPU analysis path to measure a saved trajectory without rerunning dynamics. It supersedes `trajectory bundle`. The following commands use `results/liquid.xyz` from the preceding example.

```sh
./particle-dance analyze results/liquid.xyz \
  --preset 01_morse_liquids --start-step 200 --stop-step 800 \
  --frame 3 --out-dir results/replay \
  --out-mixing results/mixing.csv
./particle-dance gui results/liquid.xyz --preset 01_morse_liquids
```

1. Use the matching `--config PATH` or `--preset ID`. Without either, the reader builds a minimal model from the file. A mismatch in an explicit model can stop the import. Use `--seed` to record the original seed and `--set` to match numeric overrides. These options leave the saved coordinates unchanged.
2. `--start-step` and `--stop-step` select an inclusive step range. `--frame` counts from zero **after** that filter. Here, saved frames are 100 steps apart. Index 3 selects step 500. Static measurements refer to step 500 and the retained histories cover steps 200–500. Use `--frame last` for the full retained range.
3. Select the same numeric CSV, JSON or directory targets as `run`. Check `summary.json` for the effective settings, history length and caveats. XYZ omits the interaction virial, so imported pressure is kinetic only.

### Shared measurement controls

Use these flags with `run`, `analyze` and `sweep`. Use the same settings on both sides of a comparison.

| Options | What to check |
| --- | --- |
| `--rdf-r-max R`, `--rdf-bins N` | Positive radial limit and 8–2,000 bins for the pair distribution. |
| `--sq-q-points N` | 16–2,000 wavevector samples for S(q). Use `trajectory structure-factor` for directional modes. |
| `--density-axis AXIS`, `--density-bins N` | Axis x, y or z (0, 1 or 2). Use x or y for a film. Choose 4–400 slabs. |
| `--velocity-bins N` | Use 8–512 speed bins. |
| `--dbscan-radius R`, `--dbscan-min-points N` | Positive neighborhood radius and at least one point per core neighborhood. |
| `--dbscan-species LIST`, `--order-species LIST` | Restrict the respective calculation by species name or zero-based index. Use comma-separated lists or repeat the flag. |
| `--order-min-neighbors N` | A site needs at least N neighbors to contribute to order. N must be positive. |
| `--max-heavy-particles N` | Set the export cutoff for expensive analyses. Increasing the limit also increases memory and runtime. |

Keep the raw trajectory when changing the RDF grid, clustering parameters or order selection. Reanalyze it into a separate directory so any difference reflects the measurement settings.

### Material morphology in `run`, `analyze` and `sweep`

| Option | Meaning |
| --- | --- |
| `--materials-species-a NAME`, `--materials-species-b NAME` | Species name or zero-based index in the YAML `particles` list. Select the same species for aggregates. |
| `--materials-cutoff D` | Positive, finite contact cutoff in simulation length units. |
| `--materials-axis x\|y\|z` | Profile direction. Also accepts `0`, `1`, `2`. Two-dimensional runs accept x or y. |
| `--materials-slabs N` | Number of slabs, from 2 to 400. Alias `--materials-bins`. |

```sh
./particle-dance run --preset 18_oled_host_guest --backend cpu \
  --steps 100 --materials-species-a Host --materials-species-b Guest \
  --materials-axis y --materials-slabs 32 --out-dir results/host-guest
```

When morphology is available, the bundle includes `materials.csv`, its manifest entry, and the `materials` section in `summary.json`. To write a standalone CSV, use `run --out-materials PATH`. Check the summary caveats if the result is omitted.

### `sweep [CONFIG_YML]`

Run a Cartesian product of numeric parameter values and random seeds. A file or preset and `--out-dir DIR` are required. CPU is the default backend. Default run length is `1000` and default seed is `42`.

| Option | Meaning |
| --- | --- |
| `--param PATH=V1,V2,...` | Repeatable explicit axis. |
| `--linspace PATH=START:END:N` | Repeatable evenly spaced axis including endpoints. `N=1` uses START. |
| `--set PATH=VALUE` | Fixed override. A sweep axis on the same path takes precedence. |
| `--seeds S1,S2,...` | Explicit unique seeds. |
| `--seed-count N --seed-start S` | N sequential seeds, starting at S (default start `1`). Conflicts with `--seeds`. |
| `--sizes N1,N2,...` | Particle counts at constant density. The box grows with the count. |
| `--steps N --backend cpu\|gpu` | Per-run simulation controls. |
| `--time T` | Simulated time instead of a number of steps, to compare different time steps. Conflicts with `--steps`. |
| `--out-dir DIR` | Destination for per-run JSON, `sweep_summary.json`, and `sweep_table.csv`. While computing, the sweep works in `DIR.partial`. |
| `--resume` | Continue an interrupted sweep, or start it if there is nothing to continue. Seeds can be added. |
| `--allow-failures` | Publish the study even if runs failed, without the conditions they belong to. |
| `--jobs N` | Runs at the same time with the CPU backend. The default is one per core. |
| `--shard K/N` | Compute only part K of N. |
| `--reuse DIR...` | Take over matching runs of earlier sweeps, parts or `.partial` directories and compute only what is missing. |
| `--target METRIC=X --max-seeds N` | Add seeds until the 95 % confidence interval reaches at most X to each side, given as a number or in percent, or until there are N seeds. |
| `--out-materials` | Write a `*_materials.csv` file for each run with morphology data. Use the same morphology settings across the sweep. |
| `--out-bundles` | Save one analytics directory with a manifest and CSVs per run. |
| `--out-xyz`, `--xyz-every K` | Save `run_cXXX_sY.xyz.gz` for each run. Here `--out-xyz` is a switch. Include a positive cadence for time series. |
| `--xyz-include-analytics` | Include order and cluster fields on periodic saves. |
| `--include-curves` | Embed curve data in each run summary. |
| `--thermo-every`, `--order-every` | Set thermodynamic and order sampling strides as in `run`. |
| `--equilibration-discard`, `--msd-fit-skip` | Set the same discard and diffusion-fit fractions across the sweep. |

```sh
./particle-dance sweep --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --param simulation.targetVelocity=1,2 \
  --seed-count 3 --seed-start 1 --steps 100 \
  --out-xyz --xyz-every 10 --out-dir results/sweep
```

This produces six runs. CPU jobs run in parallel and GPU jobs one after another. [Large studies](STUDIES.md) explains how to continue after an interruption, use several computers, add seeds later and stop at a given precision. The limits are 10,000 values per axis, 10,000 seeds, 100,000 runs, and 10,000 conditions with up to three species, fewer with more species. Duplicate axis paths and seeds, zero seed counts and overflowing seed sequences are rejected. Every combination must validate. Use a new or empty directory. The sweep rejects a nonempty destination. Sweeps without axes are valid multi-seed ensembles.

At the end the sweep names the conditions that cannot be trusted as they stand, at most 20 of them, while the report marks all: runs that exploded, that missed the target temperature or that were too short for the drift test, and observables with too few independent samples. Raise `--steps`, or `--equilibration-discard` if the runs still settle. The table and the report show the same signs and the 95 % interval of every mean.

### Reopen a study in Studio

Open `results/sweep/index.html` for a local overview or run `./particle-dance gui --bundle results/sweep`. In Analytics select the condition, then the seed. Check the loaded parameters, frame range and **Diagnostics**. A saved trajectory enables replay. A run with only a summary or thermodynamics CSV can show recorded data without a particle movie.

Keep the whole `hive-study/2` directory intact, including `manifest.json`, `diagnostics.json`, `SHA256SUMS.txt`, the per-run files and any trajectories. Lab and ZAO studies open in their own workspaces. A single `run --out-dir` or `analyze --out-dir` analytics export uses a different manifest. To replay one of those runs, open its separately saved XYZ.

### `compare BASELINE_PATH... --against CANDIDATE_PATH...`

Each side accepts run-summary JSON files or a directory. For a sweep directory, `compare` reads the run files listed in `sweep_summary.json`. If the sweep has several conditions, select one with `--baseline-condition INDEX` or `--against-condition INDEX`. Use `--pool-conditions` when you intend to combine runs across conditions. Indices are the `condition_index` values in the manifest. The following command compares the two conditions in the preceding sweep.

```sh
./particle-dance compare results/sweep --baseline-condition 0 \
  --against results/sweep --against-condition 1 \
  --out-json results/comparison.json --out-csv results/comparison.csv
```

The report summarizes thermodynamics, order, clustering and materials measurements. Each side reports the source of its standard error. With two or more contributing runs, the estimate comes from the variation between runs. For one run, a thermodynamic mean can use its recorded blocked standard error. A missing uncertainty stays unavailable, and a z-score requires a positive combined standard error. Use distinct runs on the two sides, with comparable units, sampling and analysis windows.

Use `--all-conditions` on one sweep to compare every other condition to the baseline (index 0 by default). `--filter` accepts a case-insensitive substring or glob. Repeat it to match any of several filters. `--sort-by` accepts `name`, `abs-z`, `abs-delta` or `abs-rel-delta`. `--top N` limits the displayed **and exported** rows. `--strict` returns a failure status for compatibility, drift, noncanonical, unstable, off-target, untested or unconverged results. The comparison below is a screening table. For inference with matched seeds, use `paired-sweep`.

```sh
./particle-dance compare results/sweep --all-conditions \
  --filter '*temperature*' --sort-by abs-z --top 5 \
  --out-md results/effects.md
```

### `bench`

`--backend gpu|cpu` defaults to GPU. `--counts N1,N2,...` defaults to `1000,10000,50000,100000`, `--steps` defaults to `300`, `--seed` defaults to `42`, and `--preset ID` defaults to `10_benchmark_100k`. Box dimensions scale with particle count to approximately preserve density, subject to a minimum box size. A warmup precedes timing. Output reports wall milliseconds, milliseconds per step, and millions of particle-steps per second. GPU timing waits for completion. Small systems measure dispatch overhead as well as physical calculation cost.

```sh
./particle-dance bench --backend cpu --counts 64,128 --steps 10
```

### `render [CONFIG_YML]`

Render with the GPU. To run a simulation first, supply a positional YAML file, `--config PATH` or `--preset ID`. To render a saved trajectory directly, use `--from-xyz`. Both workflows require `--out PATH`.

| Option | Default / choices |
| --- | --- |
| `--steps N`, `--seed N` | `500`, `42`. |
| `--from-xyz PATH` | Use saved coordinates without stepping. Omit `--steps`, `--seed` and `--set`. |
| `--frame INDEX` | Select a zero-based frame with `--from-xyz`. The default is `last`. |
| `--width W --height H` | `1440 × 900`. Dimensions `1..=16384`, adapter limits also apply. |
| `--color-mode MODE` | `type` (default), `speed`, `force`, `energy`, `neighbors`, `cluster`, `order`. |
| `--colormap MAP` | `inferno` (default), `viridis`, `plasma`, `magma`, `turbo`, `coolwarm`. |
| `--bonds` | Draw configured dynamic bond cylinders. |
| `--camera VIEW` | `iso`, `xy`, `xz`, `yz`, selected automatically for dimensionality when omitted. |
| `--backdrop MODE` | `solid` (default) or `gradient`. |
| `--theme ID` | Theme backdrop override. List IDs with `themes`. |
| `--set PATH=VALUE` | Repeatable numeric override. |

```sh
./particle-dance render --preset 20_oled_emitter_aggregation --steps 100 \
  --bonds --camera xy --theme nebula \
  --width 1280 --height 800 --out results/oled-emitters.png
./particle-dance render --from-xyz results/liquid.xyz \
  --frame 3 --camera xy --out results/frame-3.png
```

### `validate`, `presets`, `themes`

`validate FILE...` parses and validates one or more UTF-8 YAML files and reports errors/warnings. It does not run a simulation or guarantee numerical stability. `presets` lists IDs, dimensionality, counts, boundaries and descriptions. `themes` lists the built-in appearance choices. These discovery commands are useful before a long run.

### `trajectory` analyses

Use periodic HIVE Extended XYZ files with particle IDs, species, times and box geometry. Gzip is supported. Use the same composition, box and sampling grid for replicas. `--start-step` and `--stop-step` include both endpoints. Lagged analyses need equally spaced observations. If a run ended between regular saves, set `--stop-step` to the last regular step.

| Analysis | Required information and interpretation |
| --- | --- |
| `mixing` | Use `--cutoff`. Inspect species counts, contact enrichment and same-species domains. |
| `contact-survival` | Set `--tracer`, `--site` and `--cutoff`. Continuous survival excludes broken contacts even when they re-form by the endpoint. |
| `tracer-dynamics` | Choose `--species`. Use velocities and unwrapped coordinates for velocity correlations and displacement moments. |
| `charge-transport` | Supply `--charge Species=Q` for every species, including neutral particles. Require neutrality, unwrapped coordinates and positive `--kbt` in model units. |
| `structure-factor` | Use `--k-max` and `--bins` for radial S(k) or `--per-mode` for each ±k pair. `--species` restricts normalization to the selected particles. |
| `silicon-order` | In 3D check coordination, tetrahedral order and neighbor changes. Defaults are species Si and cutoff 2.8. Use `--per-site` for individual sites. |

For contact survival, tracer dynamics and charge transport, `--max-lag` counts saved frames. Use `--with-provenance` for CSV comments or `--format json` for replica statistics and provenance. `--omit-curves` reduces the JSON size. HTML is available for mixing. These short examples test file handling and units. They cannot establish residence times or long-time conductivity.

```sh
./particle-dance run --preset 17 --backend cpu --steps 40 \
  --xyz-every 4 --out-xyz results/ions.xyz
./particle-dance trajectory contact-survival results/ions.xyz \
  --tracer Li --site Site --cutoff 2 --max-lag 4 \
  --out results/contact.csv
./particle-dance trajectory tracer-dynamics results/ions.xyz \
  --species Li --max-lag 4 --out results/tracer.csv
./particle-dance run --preset 15 --backend cpu --steps 40 \
  --xyz-every 4 --out-xyz results/salt.xyz
./particle-dance trajectory charge-transport results/salt.xyz \
  --charge Cation=1 --charge Anion=-1 --charge Solvent=0 \
  --kbt 0.5 --max-lag 4 --out results/charge.csv
```

```sh
./particle-dance trajectory structure-factor \
  docs/phase-gallery/frames/ionic-film.xyz.gz \
  --k-max 2 --per-mode --out results/ionic.csv
./particle-dance trajectory silicon-order \
  docs/phase-gallery/frames/silicon-cycle.xyz.gz \
  --format json --out results/si.json
```

### `paired-sweep` and matched replicas

Match baseline and candidate conditions by seed in an existing sweep directory. Use `--baseline INDEX` with repeated `--candidate INDEX` or `--all-conditions`. Specify one or more `--metric` paths, or use `--all-metrics` to discover finite observables common to the runs and report partial ones in `skipped_metrics`.

For trajectory metrics, first generate a sweep with `--out-xyz --xyz-every K`. The `--sweep-dir` command **updates the study in place** using its recorded trajectories. Keep an unmodified copy if needed. Omit positional trajectory paths and `--out` during this step. The following example adds the peak of S(k) to the six runs above, then compares the two conditions.

```sh
./particle-dance trajectory structure-factor \
  --sweep-dir results/sweep --k-max 2
./particle-dance paired-sweep results/sweep \
  --baseline 0 --candidate 1 \
  --metric trajectory.structure_factor.s_k_peak \
  --out results/sq.json --out-csv results/sq.csv \
  --out-md results/sq.md
```

- Inspect `power` and `caveats` first. Fewer than six seeds trigger `low_seed_power`. Three seeds here demonstrate pairing only.
- The version 2 JSON report identifies baseline parameters, candidates, metrics, comparison count and observable tiers. Each comparison reports paired differences, a 95% interval, Student's t statistic, degrees of freedom, a t-test p-value and an exact sign-test p-value when defined.
- `--p-adjust holm` is the default family-wise correction. `--p-adjust bh` selects Benjamini–Hochberg false discovery rate control. Adjusted results are provided for both tests.
- `--fail-on-caveats` writes the requested reports, then returns a failure status for unstable runs, a missed target temperature, significant or untested drift, unconverged observables, noncanonical fluctuations, omitted observables, missing caveat records or mismatched analysis settings.

## 28 built-in presets

| ID | Intended exploration |
| --- | --- |
| `01_morse_liquids` | 2D Morse liquid and two-species mixing. |
| `05_tersoff_covalent` | 2D simplified Tersoff coordination network. |
| `06_stillinger_weber_3d` | 3D angular tetrahedral interactions. |
| `07_ionic_nacl_crystal` | 3D screened ionic interactions and ordering. |
| `08_gravity_sedimentation` | 2D heavy/light sedimentation under gravity. |
| `09_catalytic_reaction` | 2D proximity reactions and spontaneous conversion. |
| `10_benchmark_100k` | Large 2D Morse throughput benchmark. |
| `11_ionic_film` | An ionic film forms chains and square domains during cooling. |
| `12_silicon_cycle` | Heat and quench a Stillinger–Weber network to compare local tetrahedral order. |
| `13_colloid_demixing` | Track demixing and local sixfold order in a two-species colloid. |
| `14_argon_film` | Compare near-neighbor counts as an argon-like film cools and reheats. |
| `15_electrolyte_dilute` | Measure anion and solvent neighbors around cations at the lower salt fraction. |
| `16_electrolyte_concentrated` | Repeat the electrolyte experiment at higher salt fraction in the same box and thermal bath. |
| `17_dynamic_ion_traps` | Vary binding strength and compare tracer contacts with mobile sites and finite-lag displacement. |
| `18_oled_host_guest` | 3D periodic emitting layer with 200 host and 16 guest beads. |
| `19_oled_bilayer_interface` | 3D confined interface with 120 HTL and 120 ETL beads. |
| `20_oled_emitter_aggregation` | 2D periodic film with 192 host and 64 emitter beads. |
| [`21_graphene`](../presets/21_graphene.yml) | Vary the angular penalty in a three-coordinated honeycomb sheet. |
| [`22_mos2`](../presets/22_mos2.yml) | Rotate the S–Mo–S slab to see the two sulfur planes around Mo. |
| [`23_cspbbr3`](../presets/23_cspbbr3.yml) | Adjust the Cs–Br stiffness in a cubic framework of PbBr₆ octahedra. |
| [`24_cantor_alloy`](../presets/24_cantor_alloy.yml) | Compare Cr–Ni distances in a seeded, equiatomic FCC mixture. |
| [`25_cof_pores`](../presets/25_cof_pores.yml) | Vary guest affinity for the linkers in a flexible square net. |
| [`26_kagome`](../presets/26_kagome.yml) | Track fluctuations in the edges of corner-sharing triangles. |
| [`27_hbn_sheet`](../presets/27_hbn_sheet.yml) | Tune B–N stiffness in a two-species honeycomb. |
| [`28_diamond`](../presets/28_diamond.yml) | Measure tetrahedral carbon angles and track departures from fourfold coordination. |
| [`29_fluorite`](../presets/29_fluorite.yml) | Compare the eight Ca–F and four F–Ca neighbors. |
| [`30_nial_b2`](../presets/30_nial_b2.yml) | Compare the reciprocal section of Ni with the equal-weight projection of both sublattices. |
| [`31_constant_pressure_fluid`](../presets/31_constant_pressure_fluid.yml) | Drag the pressure or the temperature and watch a Lennard-Jones fluid find its new density. |

Choose **Presets → Advanced materials** for 21–30, then open **Params** to adjust the slider. Run `particle-dance gui --preset 21` to open graphene directly. These presets specify the lattice through `simulation.initialCell`. [Gallery, unit cells and comparisons](advanced-materials/README.md)

In Studio, open **Presets** and load a card by its number. From the CLI, run `particle-dance gui --preset 15_electrolyte_dilute`. Use the same seed when comparing presets 15 and 16. For 17, vary the Li–Site Morse well depth in Live Parameters. [Gallery and snapshots](phase-gallery/README.md) · [Electrolyte experiment](ELECTROLYTE-PRESETS.md) · [Ion trapping experiment](ION-TRAPS.md)

The names describe model intent. Visible ordering or a preset name alone does not demonstrate the thermodynamic phase or reproduce a published result. CPU/GPU trajectories can diverge numerically even with the same seed.

### OLED film morphology

- **18 · Host–guest dispersion.** Change the Host–Guest Morse well depth `De` (default 1.2, range 0–2.5) and compare the Host–Guest and Guest–Guest radial distribution functions at the same guest loading. In Analytics, enable **Per-pair** and click **Compute RDF**.
- **19 · Bilayer interface.** Initially mixed hole-transport-layer (HTL) and electron-transport-layer (ETL) beads experience opposite forces along the **y** axis in a confined box. These forces prepare the interface. For a control, set both species’ gravity-force controls to zero and restart with the same seed. In Studio, choose **Analytics → Density → y** and compare the species profiles to see where the two populations overlap. For a CLI y profile add `--density-axis y --density-bins 32 --out-density density.csv` to `run`. Set `--materials-axis y` separately for composition overlap.
- **20 · Emitter aggregation.** Vary the Emitter–Emitter Morse well depth `De` (default 3.0, range 0–5) at the fixed 25% emitter number fraction. Compare the Emitter–Emitter radial distribution function, or count emitter pairs with a periodic minimum-image separation below 1.5 in XYZ snapshots. The bond overlay draws these contacts as lines. A zero well depth gives a control with the WCA repulsive core retained.

These models represent the film with neutral, isotropic beads in reduced units. They describe packing and mixing. The layer-preparation forces are mechanical. Electronic states, charge and exciton transport, emission spectra and device efficiency are outside the model.

## Configuration and parameter paths

Start with a copy of a shipped preset. Validate it after editing these YAML sections.

- `simulation` sets `count`, `dT`, `size`, `threeDimensions`, `passesPerFrame`, boundaries, integration, thermostat targets and force or velocity caps. `initialCell` can specify a periodic lattice.
- `particles` defines each species, including color, radius, mass, charge, distribution and optional spontaneous `convertTo`.
- `interactions` defines pair potentials and external forces. Pair families include Lennard-Jones, force-shifted Lennard-Jones, Morse, simplified Tersoff, Yukawa/Coulomb, WCA, Buckingham, Harmonic, Mie and Gaussian. Stillinger–Weber adds three-body angles. External terms include gravity, electric and magnetic fields, vortices and harmonic traps.
- `annealing` defines named stages with `duration_steps`, `start_target_v2`, `end_target_v2` and `strength`.
- `reactions` specifies reactants, products, cutoff, probability and energy barrier.
- `bond_rules` sets the visible pair names, cutoff, cylinder style, color and radius.

Boundary choices are `periodic`, `softWall`, `reflect`. Integrators are `velocityVerlet`, `langevin`, `minimize`. Thermostats are `none`, `berendsen`, `langevin`, `noseHoover`. Barostats are `none` and `cellRescale`, with `targetPressure`, `barostatTau`, `compressibility` and `barostatEvery`. Minimize is energy relaxation rather than thermal real-time dynamics. Do not interpret minimized steps as a physical diffusion trajectory.

Use canonical dotted parameter paths for numeric overrides.

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu --steps 10 \
  --set simulation.count=32 --set simulation.dT=0.002 \
  --set particles.ligand.mass=2 \
  --set interactions.morse.ligand-monomer.De=8
```

CLI `--set` is numeric. Change string/enum settings such as boundary or thermostat in YAML/the GUI. Quote paths or filenames containing shell-special characters. `!param;min=0.1;max=15.0 2.5` makes a numeric field a live slider with bounds and default 2.5. Live updates to `particles.<Species>.mass` and `particles.<Species>.radius` take effect on existing particles without resetting positions, velocities, step count or simulated time. The effective mass has a floor of `0.0001`. Record when the change occurs if you interpret statistics spanning the edit. A slider range is not proof that every combination is stable. See the shipped presets and [YAML example](REFERENCE.en.md#yaml) for complete configurations.

## Limits and troubleshooting

- Limits in this source include one million particles, 256 species, one MiB YAML input, 200 passes per frame, and GPU spatial-grid capacity checks. Adapter memory/texture/storage limits can fail below these bounds. Validation errors explain invalid sizes, species references and parameter combinations.
- Automatic periodic heavy analytics is guarded above 12,000 particles. Full export heavy analytics is omitted above 20,000 by default. Missing measurements should be read as unavailable, not as zero. Explicit individual analysis/export behavior can differ from the bundle's guard.
- No automatic GPU-to-CPU fallback is promised. If the GUI/GPU command cannot create an adapter, update the graphics driver and verify Metal/Vulkan/DX12 availability. Use `run --backend cpu` for numerical work. Omit PNG options on GPU-less systems.
- If the GUI is hidden or panels are awkward, restart with `gui --fresh --layout classic`. Use `F1` and the palette if character shortcuts are disabled or conflict with the current input focus.
- On a GPU lock/readback failure the studio pauses and reports a fault. Save useful setup data and reset/restart after checking the driver. A failed readback must not be taken as a successful export.
- If a YAML file fails, run `validate FILE`. Check UTF-8 encoding, indentation, force names and species-pair spelling. Files above the YAML size limit are rejected. Warnings still deserve review even when validation succeeds.
- Exploding energies, capped velocities or unstable patterns call for a smaller timestep, less extreme forces, sensible initialization and thermostat review. Force/velocity caps change the modeled dynamics and can obscure a bad setup.
- Empty/short histories and omitted large-system measurements cannot support uncertainty or diffusion claims. Increase run duration and inspect equilibration, drift and fit diagnostics.
- Output paths are relative to the working directory. Use writable destinations and separate directories per run. Existing outputs may be overwritten, except a trajectory of `run`, which needs `--overwrite`. A failed export can leave partial files. Check the status, manifest and actual file contents.
- If a background analysis fails, Studio clears the pending request and reports the error. Reset the simulation to retry a disconnected analysis worker.
- Enable diagnostic logging with `RUST_LOG=info ./particle-dance ...` on macOS/Linux, or `$env:RUST_LOG='info'` before launching from PowerShell. Include the command, YAML, backend, adapter, seed and full error text when reporting a bug.

### Troubleshooting the research workspaces

| Symptom | What to check |
| --- | --- |
| A workspace is missing | Run `./particle-dance --version` from the extracted folder. Check the executable path used by an older shortcut. Open Workbench → Presets or use the shortcuts on the contents page. |
| Energy CSV rejected | Select the correct mode, compare the column names with the bundled example and check every numeric field. Move units into the header where required. Use a fresh output directory. |
| Cyclohexane playback stops | Check the step limit and the geometry message. For a single point supply 18 atoms in the documented order. A twist-boat structure is outside the validated domain. |
| Python cannot import a module | In Sampling & validation verify the absolute interpreter path. In the extracted folder use that interpreter with `-m pip install --upgrade ".[umbrella]"`. Repeat Check environment. |
| WHAM reports disconnected windows | Inspect the first and last samples and the overlap table when available. Check the CV and stiffness units. Collect intermediate windows if coverage is missing. |
| A comparison fails after editing | Run native analysis again. Use the same CSV and bounds in both estimators. If the input changed, regenerate its metadata. Compare thinned data only with the matching thinned analysis. |
| The map contains gaps | Gray cells have no positive weight. Examine counts, time ranges and sample support before refining the grid. Never interpolate across a gap to claim a barrier. |
| No representative PDB is exported | Apply both regions, check their counts and provide the original matching PDB and trajectory. For the bundled example enable the bundled-files option. |
| Cancellation left files behind | Inspect the log and final status. An individual native calculation inside a study may finish after cancellation. Keep incomplete folders separate from completed studies. |

### What to keep with a result

Save the program version, unmodified input and its metadata, coordinate units, frame interval, random seeds and all analysis settings. Keep each exported HTML report together with its CSV, JSON and checksum files. On another machine, open the report offline and compare one numerical result with the original before starting a new study.
