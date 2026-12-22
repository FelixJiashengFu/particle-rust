# Particle/Dance v0.16.0 user guide

[Research workflows, cross-checks and agent tools](RESEARCH.md)

This guide describes the native `particle-dance` application and the commands implemented in `crates/hive-app`. Commands below use the executable in the current directory; on Windows use `.\particle-dance.exe` in place of `./particle-dance`. Source users can replace that prefix with `cargo run --release -p hive-app --`. Run commands from the extracted release directory or repository root so relative preset paths resolve. Multiline examples use POSIX shell backslash continuations; in PowerShell join them onto one line, or replace the trailing backslash with a PowerShell backtick.

Release archives provide both `particle-dance` and the original `particle-hive-rs` command. Source builds retain `particle-hive-rs`. Existing YAML, HIVE trajectories, `HIVE_BIN` and saved layouts and themes continue to work.

## Two-coordinate landscapes

Choose **Workbench → Presets → Free Energy → 2D landscape** or run `./particle-dance gui --landscape`. The initial synthetic example contains 36,000 independent five-site conformations. Frame numbers here have no physical clock.

1. Select a cell to read its probability, weight ESS and relative free energy. Side plots show marginal probabilities. Grey cells have no positive weight.
2. Enable A/B comparison and draw two disjoint regions. For a periodic seam enter reversed bin limits, e.g. 33 to 2. Run analysis after editing. Read integrated populations, ΔF and representative frame numbers. Optionally enable block resampling.
3. Under **Sampling & validation**, import a trajectory, check the rotor model or recover A.pdb and B.pdb from matching files. Users upgrading from 0.15 need to refresh the optional `.[umbrella]` environment.
4. **Export report** saves an input snapshot, cells, marginal probabilities, checksums and a bilingual interactive chart.

[Data contract and 20-seed coverage study](LANDSCAPE.md)

## Free Energy

Choose **Workbench → Presets → Free Energy**, press **Ctrl+Shift+U** (**⇧⌘U** on macOS), or run `./particle-dance gui --umbrella`. Native WHAM starts on the bundled double-well data.

1. Select a sample or drop one window CSV. Check coordinate units, bounds and bin count. Optionally enable the 95% block bootstrap. Select **Run analysis**.
2. Switch between free energy and probability mass. Click or drag to inspect a bin. Set the reference to compare ΔF. Check sample counts and overlap before interpreting the profile.
3. Under **Sampling & validation**, select the interpreter with `.[umbrella]` installed, check the environment, choose an output folder and run a task. Generated windows load automatically. PyMBAR and analytic comparisons overlay the active profile.
4. Select **Export report** and choose a parent folder. A new directory holds index.html, input windows, result tables, JSON and checksums. Rerun after changing settings before exporting.

[Data contract, optional tools and limitations](UMBRELLA.md)

## Cyclohexane with a neural potential

Open **Workbench → Presets → DeePMD · Cyclohexane** or press **Ctrl+Shift+D** (**⇧⌘D** on macOS). Start with a side view and hide hydrogen to see the chair. Set the initial kinetic temperature, then run or step the trajectory and export XYZ and CSV. Use `./particle-dance deepmd --steps 1000 --temperature 300 --out chair-run` for a 500 fs trajectory in a new directory. The embedded model is limited to vibrations near a neutral, isolated chair. [Model scope and tests](deepmd-cyclohexane.md).

## Energy Lab

In Workbench → Presets, select **Energy Lab** or press Ctrl+Shift+E (⇧⌘E on macOS). Choose water electrolysis, adsorption, battery cycling or charge transport. Import a CSV or drop it into the workspace. Change the parameters, run the analysis and export a self-contained report. Studio suspends simulation steps and stops any active recording when you enter a workspace. Return with Esc or **Back to Studio**. [Inputs, native commands and interpretation](ENERGY.md) · [Research examples](energy-cases/README.md)

## Install and start

Download the archive matching your operating system and architecture from the project's [releases](https://github.com/FelixJiashengFu/particle-rust/releases). Extract the complete archive. Keep its presets and documentation together. Check its SHA-256 against the release's `SHA256SUMS.txt` before running it. macOS uses Metal, Windows uses DirectX 12 or Vulkan, and Linux uses Vulkan. A compatible graphics adapter and driver are required by the GUI and offscreen rendering. CPU simulation commands do not require a GPU unless image rendering is also requested.

On macOS/Linux launch `./particle-dance`; on Windows launch `particle-dance.exe`. If macOS blocks an unsigned download, verify its origin and checksum and use the operating system's explicit Open/Privacy & Security flow. The project does not provide a signing guarantee merely because an archive downloaded successfully.

To build from source, install a Rust toolchain compatible with the workspace dependencies (the repository README records Rust 1.95+), then:

```sh
cargo build --release -p hive-app
./target/release/particle-hive-rs --help
cargo test --workspace
```

On Debian/Ubuntu the native GUI build also needs `pkg-config libfontconfig1-dev libwayland-dev libxkbcommon-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev`. GPU integration tests require a usable adapter; Mesa Vulkan software drivers can be used for functional checks, with substantially lower throughput. A minimal Ubuntu X11 runtime additionally needs `libxkbcommon-x11-0` (confirmed by a native-window launch test):

```sh
sudo apt-get update
sudo apt-get install -y libxkbcommon-x11-0
```

On macOS, open `Particle-Dance.app` in Finder or use the CLI beside it. The application has an ad hoc signature and is not notarized by Apple.

## First working session

Studio starts in English. To change the language, click **EN** at the top right or pass `--lang` at startup.

```sh
./particle-dance presets
./particle-dance validate presets/01_morse_liquids.yml
./particle-dance gui --preset 01_morse_liquids --lang en --fresh
```

Select a preset, pause the run, adjust the live parameters, advance one step, and inspect a particle. Open Analytics to see sampled thermodynamics and structural measurements. Export an analytics bundle when you need both the numeric results and their provenance. Save YAML separately when you want to reproduce the simulation setup.

For a GPU-independent numerical smoke test:

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --steps 20 --thermo-every 2 \
  --out-dir results/smoke --out-xyz results/smoke.xyz
```

This short run checks the workflow; it is too short for equilibrium or phase conclusions.

## Molecular workbench and ZAO

Choose **Presets → ZAO Workbench · Molecules** or run `./particle-dance gui --zao`. Studio pauses your simulation until you return. Rotate the bundled aspirin example offline, select a conformer number, or hover over an atom to read coordinates. The scale bar uses angstroms.

1. Start [ZAO Workbench](https://github.com/FelixJiashengFu/zao-workbench) locally. We tested v0.9.0. On macOS the panel can launch a copy installed in Applications. The client connects only to `127.0.0.1` on port 8765 by default. Change it with `gui --zao --zao-port N` or `zao --port N`.
2. Enter one connected SMILES, choose 1–8 candidates and click **Generate 3D conformers**. Alternatively, `gui --zao --zao-smiles CCCC` submits the request at startup. Workbench uses RDKit to embed, prune and optimize with MMFF94s or UFF. Pruning can reduce the count. Check convergence and unspecified stereocenters before comparing energies. ΔE is relative to the lowest returned energy.
3. Optionally click **Encode this molecule**. Workbench records a local job and its SMILES. ZAO samples its own conformers for a single 2048-dimensional molecular embedding. Model access is required and the first run may download weights. Some structures are filtered. Butane, for example, supports geometry generation but falls below the model’s molecular weight range. The panel retains the geometry on encoding failure.
4. **Copy XYZ** copies the selected geometry. **Export bundle** creates a new folder with one XYZ per conformer, an SDF with bonds, an energy table, metadata and SHA-256 checksums. Successful encoding adds `embedding.csv`. Feed angstrom coordinates into [molecular QM](MOLECULAR-QM.md) after checking charge and spin multiplicity. Reduced-unit coordinates need independent calibration. Embeddings do not supply simulation forces.

```sh
./particle-dance zao --smiles CCO --out ethanol
./particle-dance zao --smiles 'CC(=O)Oc1ccccc1C(=O)O' --count 6 \
  --encode --out aspirin
```

The CLI requires a new `--out` directory. With `--encode` it publishes only a complete bundle with a finite embedding. Omit the flag for geometry alone.

## Contact mixing across species

In **Analytics → Material morphology**, set the contact cutoff and calculate. For mixtures, read unlike contacts, the random baseline, the largest same-species domain and the selected pair’s enrichment. **Copy all pairs as CSV** includes both like and unlike pairs. Recalculate after changing the settings.

Periodic trajectories use minimum images. Each unordered pair strictly inside the cutoff counts once. The cutoff may not exceed half the shortest periodic side. Random relabeling preserves positions and species counts. With N particles, the expected share of unlike pair i,j is `2 nᵢ nⱼ / [N (N−1)]`. Enrichment divides the measured share by this reference. A dash marks an undefined quantity, including zero denominators. Domains connect only like particles and include isolated particles as singletons.

```sh
./particle-dance trajectory mixing docs/phase-gallery/frames/colloid-demixing.xyz.gz \
  --cutoff 3.6 --format html --out mixing.html
```

Open the report offline. Drag the slider or click the curve, switch metrics and change language. At steps 0, 2000 and 12000, unlike contacts account for 49.155%, 12.669% and 0.927%. A drop alone cannot establish phase separation. Check the spatial distribution, cutoff sensitivity and independent seeds.

The default is a per-frame CSV. Use `--pairs` for pair CSV or `--format json` for all measurements. Both step bounds, `--start-step` and `--stop-step`, are inclusive. `--every K` samples from the first retained frame. `--out` creates a new file.

## Materials lab

Choose **Presets → Materials lab** or use ⌘ L on macOS and Ctrl L on Windows or Linux. Studio holds the original simulation. **Back to Studio** returns to it. Export any results you want to keep before leaving the lab or changing models.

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

## Command reference

`--help` and `--version` work at the top level. Each subcommand also has `--help`. Running the executable without a subcommand launches the GUI. A YAML filename without a subcommand also launches the GUI. Built-in preset queries accept an ID, its short name, numeric prefix, or substring; use complete IDs in scripts because substring matching selects the first match. If both a file and a preset are given, the file takes precedence.

### `gui [FILE_YML]`

| Option | Meaning |
| --- | --- |
| `--preset ID` | Initial built-in preset; default is `01_morse_liquids`. |
| `--lab` | Open Materials lab. If no source is specified, start with 21, graphene. |
| `--lang en\|zh\|uk\|fr\|de` | Choose English (default), Chinese, Ukrainian, French or German for this session. |
| `--fresh` | Ignore saved interface preferences and do not overwrite them. |
| `--theme ID` | Initial theme; list choices with `themes`. An unknown GUI theme logs a warning. |
| `--layout NAME` | `classic`, `mirrored`, `bottom-drawer`, `stacked-right`, `floating`, or `focus`. |
| `--exit-after-frames N` | QA mode: exit after the requested number of GUI frames. These are render frames, not simulation steps. |
| `--screenshot PATH` | Save a live-window screenshot before automated exit; use together with `--exit-after-frames`. |

```sh
./particle-dance presets/07_ionic_nacl_crystal.yml --lang en
./particle-dance gui --preset 18_oled_host_guest --theme rice_paper --layout bottom-drawer
./particle-dance gui --fresh --exit-after-frames 30 --screenshot results/studio.png
```

Automated-exit sessions do not persist preferences. If native window capture is unavailable, QA mode can fall back to a scene-only PNG after a grace period; inspect the actual image before treating it as a full-interface screenshot. The hidden `--ui-demo` QA flag can open `palette`, `help`, `analytics`, `brush`, `inspect`, `appearance`, or `stats`; it is not needed for ordinary use.

### `run [CONFIG_YML]`

Supply a file or `--preset ID`. Default backend is GPU, seed is `42`, and length is `1000` steps.

| Option | Meaning |
| --- | --- |
| `--backend cpu\|gpu` | Simulation execution backend. |
| `--steps N`, `--seed N` | Step count and deterministic random seed. |
| `--set PATH=VALUE` | Repeatable numeric parameter override. |
| `--out-xyz PATH` | Final Extended XYZ snapshot, or trajectory with `--xyz-every K`. |
| `--xyz-every K` | Write the initial frame and every K steps, plus the final frame. A zero value behaves as final-only. |
| `--out-csv PATH` | Thermodynamics time series. |
| `--thermo-every K` | Sample interval; default aims for about 400 intervals. Zero selects automatic sampling. |
| `--out-json PATH` | Run summary and statistics. |
| `--out-speeds PATH` | Speed histogram and Maxwell–Boltzmann reference curve. |
| `--out-rdf PATH` | Total and species-pair radial distribution curves. |
| `--out-msd PATH` | Mean squared displacement versus elapsed time. |
| `--out-clusters PATH` | DBSCAN assignments indexed by original particle ID. |
| `--out-sq PATH` | Static structure factor. |
| `--out-density PATH` | Density profile. |
| `--out-materials PATH` | Material morphology CSV with contact counts, coordination, aggregates or overlap, and slab profiles. |
| `--out-dir DIR` | Complete analytics bundle with manifest, summary, and available curve CSVs. |
| `--include-curves` | Include raw curve arrays inside the summary JSON. |
| `--equilibration-discard FRAC` | Fraction of thermodynamic samples discarded initially; default `0.2`, allowed `0..=0.9`. Alias: `--stats-discard`. |
| `--msd-fit-skip FRAC` | Fraction of the MSD time span skipped before fitting; default `0.3`, allowed `0..=0.9`. |
| `--render-png PATH` | Render the final state; requires a GPU even with CPU stepping. |
| `--width W`, `--height H` | Final PNG size, default `1280 × 720`; each dimension `1..=16384`, subject to adapter limits. |

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=128 --set simulation.targetVelocity=1.5 \
  --steps 1000 --seed 7 --thermo-every 10 --xyz-every 100 \
  --out-xyz results/liquid.xyz --out-dir results/liquid --include-curves
```

Simulation time is the accumulated integration timestep, not wall-clock time. XYZ cadence and thermodynamic cadence are independent. `--steps 0` exports the initial state. A single state cannot provide a meaningful diffusion fit or time-series uncertainty.

### Material morphology options for `run` and `sweep`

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

Run a Cartesian product of numeric parameter values and random seeds. A file or preset and `--out-dir DIR` are required. CPU is the default backend; default run length is `1000` and default seed is `42`.

| Option | Meaning |
| --- | --- |
| `--param PATH=V1,V2,...` | Repeatable explicit axis. |
| `--linspace PATH=START:END:N` | Repeatable evenly spaced axis including endpoints. `N=1` uses START. |
| `--set PATH=VALUE` | Fixed override; a sweep axis on the same path takes precedence. |
| `--seeds S1,S2,...` | Explicit unique seeds. |
| `--seed-count N --seed-start S` | N sequential seeds, starting at S (default start `1`); conflicts with `--seeds`. |
| `--steps N --backend cpu\|gpu` | Per-run simulation controls. |
| `--out-dir DIR` | Destination for per-run JSON, `sweep_summary.json`, and `sweep_table.csv`. |
| `--out-materials` | Write a `*_materials.csv` file for each run with morphology data. Use the same morphology settings across the sweep. |

```sh
./particle-dance sweep --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --param simulation.targetVelocity=1,2 \
  --seed-count 3 --seed-start 1 --steps 100 --out-dir results/sweep
```

This produces six runs. CPU jobs use Rayon in parallel and GPU jobs run sequentially. The limits are 10,000 values per axis, 10,000 seeds and 100,000 total jobs. Duplicate axis paths and seeds, zero seed counts and overflowing seed sequences are rejected. Every combination must validate. A failed job can leave earlier output files, so use a new directory for each experiment. Reusing a directory can overwrite matching run names and leave unrelated older runs there. Sweeps without axes are valid multi-seed ensembles.

### `compare BASELINE_PATH... --against CANDIDATE_PATH...`

Each side accepts run-summary JSON files or a directory. For a sweep directory, `compare` reads the run files listed in `sweep_summary.json`. If the sweep has several conditions, select one with `--baseline-condition INDEX` or `--against-condition INDEX`. Use `--pool-conditions` when you intend to combine runs across conditions. Indices are the `condition_index` values in the manifest. For example, compare the two conditions produced by the preceding sweep with:

```sh
./particle-dance compare results/sweep --baseline-condition 0 \
  --against results/sweep --against-condition 1 \
  --out-json results/comparison.json --out-csv results/comparison.csv
```

The report summarizes thermodynamics, order, clustering and materials measurements. Each side reports the source of its standard error. With two or more contributing runs, the estimate comes from the variation between runs. For one run, a thermodynamic mean can use its recorded blocked standard error. A missing uncertainty stays unavailable, and a z-score requires a positive combined standard error. Use distinct runs on the two sides, with comparable units, sampling and analysis windows.

### `bench`

`--backend gpu|cpu` defaults to GPU. `--counts N1,N2,...` defaults to `1000,10000,50000,100000`; `--steps` defaults to `300`; `--seed` defaults to `42`; `--preset ID` defaults to `10_benchmark_100k`. Box dimensions scale with particle count to approximately preserve density, subject to a minimum box size. A warmup precedes timing. Output reports wall milliseconds, milliseconds per step, and millions of particle-steps per second. GPU timing waits for completion. Small systems measure dispatch overhead as well as physical calculation cost.

```sh
./particle-dance bench --backend cpu --counts 64,128 --steps 10
```

### `render [CONFIG_YML]`

GPU simulation followed by offscreen PNG rendering. Supply a file or `--preset ID` and required `--out PATH`. There is no CPU-backend option for this command.

| Option | Default / choices |
| --- | --- |
| `--steps N`, `--seed N` | `500`, `42`. |
| `--width W --height H` | `1440 × 900`; dimensions `1..=16384`, adapter limits also apply. |
| `--color-mode MODE` | `type` (default), `speed`, `force`, `energy`, `neighbors`, `cluster`, `order`. |
| `--colormap MAP` | `inferno` (default), `viridis`, `plasma`, `magma`, `turbo`, `coolwarm`. |
| `--bonds` | Draw configured dynamic bond cylinders. |
| `--camera VIEW` | `iso`, `xy`, `xz`, `yz`; otherwise selected for dimensionality. |
| `--backdrop MODE` | `solid` (default) or `gradient`. |
| `--theme ID` | Theme backdrop override; list IDs with `themes`. |
| `--set PATH=VALUE` | Repeatable numeric override. |

```sh
./particle-dance render --preset 20_oled_emitter_aggregation --steps 100 \
  --bonds --camera xy --theme nebula \
  --width 1280 --height 800 --out results/oled-emitters.png
```

### `validate`, `presets`, `themes`

`validate FILE...` parses and validates one or more UTF-8 YAML files and reports errors/warnings. It does not run a simulation or guarantee numerical stability. `presets` lists IDs, dimensionality, counts, boundaries and descriptions. `themes` lists the built-in appearance choices. These discovery commands are useful before a long run.

### `trajectory` and `paired-sweep`

`trajectory` reads one or more periodic HIVE Extended XYZ trajectories with IDs and times, including gzip. Choose `mixing`, `contact-survival`, `charge-transport`, `tracer-dynamics`, `structure-factor` or `silicon-order`. Use `--with-provenance` to prepend `# ` provenance comments to CSV output, or pass `--format json --out summary.json` across one or more replicate files to export provenance, derived scalars, and cross-seed mean, SD, and SEM. Direct S(k) with `--per-mode` preserves directional information.

`paired-sweep` reads an existing `sweep` output folder. Baseline and candidate conditions must share the same seeds. Pass repeatable `--metric` flags or `--all-metrics` (to auto-discover all common finite numeric observables and record partially available ones in `skipped_metrics`) together with `--candidate` or `--all-conditions`. Both single-condition and multi-condition runs emit a unified `schema_version: 2` JSON envelope containing `steps`, `baseline_condition`, `baseline_params`, `metrics`, `candidate_conditions`, `comparison_count`, `p_adjust_method`, `power` (flagging `low_seed_power` when `seed_count < 6`), `caveats`, `skipped_metrics`, and `comparisons` (each with `observable_tier`, paired 95% CI `ci95`, Student-t `t_stat`/`t_df`/`t_test_p`, exact `sign_test_p`, and Holm-Bonferroni / Benjamini-Hochberg adjusted p-values for both tests). Use `--out report.json`, `--out-csv report.csv`, and `--out-md report.md` to write JSON, CSV, and GitHub-flavored Markdown tables in one command, and `--fail-on-caveats` to write all requested outputs and exit non-zero when any compared run has non-canonical fluctuations, significant drift, omitted observables, missing `caveats` metadata (`missing_caveats`), or mismatched `analytics_params`. A lab study already includes paired differences in `summary.csv`.

```sh
./particle-dance trajectory structure-factor \
  docs/phase-gallery/frames/ionic-film.xyz.gz --k-max 2 --per-mode
./particle-dance trajectory silicon-order \
  seed1.xyz.gz seed2.xyz.gz --format json --out silicon-summary.json
./particle-dance paired-sweep --help
```

## 27 built-in presets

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

Choose **Presets → Advanced materials** for 21–30, then open **Params** to adjust the slider. Run `particle-dance gui --preset 21` to open graphene directly. These models need a build with `simulation.initialCell` support. The v0.9.0 release lacks this feature. [Gallery, unit cells and comparisons](advanced-materials/README.md)

In Studio, open **Presets** and load a card by its number. From the CLI, run `particle-dance gui --preset 15_electrolyte_dilute`. Use the same seed when comparing presets 15 and 16. For 17, vary the Li–Site Morse well depth in Live Parameters. [Gallery and snapshots](phase-gallery/README.md) · [Electrolyte experiment](ELECTROLYTE-PRESETS.md) · [Ion trapping experiment](ION-TRAPS.md)

The names describe model intent. Visible ordering or a preset name alone does not demonstrate the thermodynamic phase or reproduce a published result. CPU/GPU trajectories can diverge numerically even with the same seed.

### OLED film morphology

- **18 · Host–guest dispersion.** Change the Host–Guest Morse well depth `De` (default 1.2, range 0–2.5) and compare the Host–Guest and Guest–Guest radial distribution functions at the same guest loading. In Analytics, enable **Per-pair** and click **Compute RDF**.
- **19 · Bilayer interface.** Initially mixed hole-transport-layer (HTL) and electron-transport-layer (ETL) beads experience opposite forces along the **y** axis in a confined box. These forces prepare the interface. For a control, set both species’ gravity-force controls to zero and restart with the same seed. In Studio, choose **Analytics → Density → y** and compare the species profiles to see where the two populations overlap. The CLI density CSV uses the x axis. For y profiles from a CLI run, bin the Extended XYZ coordinates by species and y.
- **20 · Emitter aggregation.** Vary the Emitter–Emitter Morse well depth `De` (default 3.0, range 0–5) at the fixed 25% emitter number fraction. Compare the Emitter–Emitter radial distribution function, or count emitter pairs with a periodic minimum-image separation below 1.5 in XYZ snapshots. The bond overlay draws these contacts as lines. A zero well depth gives a control with the WCA repulsive core retained.

These models represent the film with neutral, isotropic beads in reduced units. They describe packing and mixing. The layer-preparation forces are mechanical. Electronic states, charge and exciton transport, emission spectra and device efficiency are outside the model.

## Use the Scientific Studio

The scene fills the window. The workbench contains Presets, Live Parameters, Annealing and YAML tabs. The inspector contains Visuals, Analytics and Appearance. The command palette (`Ctrl/⌘ K`) exposes actions that may be hidden by the current panel arrangement. `F1` opens the current shortcut sheet.

### Play, edit and reset

Pause/play with Space or the transport button. `.` advances one simulation step; `R` rebuilds the simulation from its current setup. Passes per frame control how many integration steps run in each displayed frame, not the integrator timestep. More passes can make the scene advance faster while lowering UI responsiveness.

Live Parameters exposes simulation controls and numeric force/species parameters. Fields declared with YAML `!param` tags receive their configured slider range. Timestep, velocity and force caps affect physics, whereas camera settings and coloring affect display. Some structural changes require a rebuild. Read validation messages and status toasts after applying a change.

Use **Clear** in the YAML tab to empty the draft and paste a new configuration. **Revert** restores the active YAML. The simulation keeps running with its current configuration until you apply a valid draft. Saving a dirty editor saves that editor text, including unapplied edits; otherwise Save YAML serializes the effective setup including active overrides. YAML saves configuration, not a restart checkpoint containing positions, random-generator state or complete thermostat state.

Annealing stages set a target velocity-squared schedule over simulation steps. Use the Annealing tab to enable and inspect it. Time in the schedule follows simulated steps, not rendering or recording frame count. Thermostatted and annealed runs are not NVE energy-conservation experiments.

### Camera and particle tools

| Key | Tool / interaction |
| --- | --- |
| `1` | Orbit; drag in 3D to rotate, in 2D to pan. |
| `2` | Inspect; click a particle for its original ID and properties. |
| `3` | Attract brush. |
| `4` | Repel brush. |
| `5` | Vortex brush. |
| `6` | Heat brush. |
| `7` | Freeze brush. |
| `8` | Spawn particles of the selected species. |

Over the scene on a Mac trackpad, slide two fingers to pan, pinch to zoom and twist to rotate the view in its plane. Click and drag with Orbit selected to orbit a 3D scene. Native gesture availability on other devices depends on the driver.

With a mouse, drag the middle button or Shift+left to pan. Drag Alt/Option+left vertically to zoom, or Shift+Alt/Option+left horizontally to rotate in the view plane. The wheel zooms. Right-drag pans except with a 3D brush, where it orbits. With a brush selected, the wheel changes its radius and the unmodified primary button applies the brush. Spawn is rate-limited while held. Paused force brushes take effect when stepping; spawn changes the particle collection directly.

`F` fits the scene, `O` toggles orthographic projection, `+/-` zoom, arrow keys orbit in 3D or pan in 2D, and Shift+arrows pan. Camera view buttons/palette provide isometric, XY, XZ and YZ views. `A` toggles auto-rotation; `N`/Shift+N cycle selected particles; `G` toggles following the selected particle.

### Layout, appearance and shortcuts

Drag a panel's grip toward an edge to dock it, or away to float it. Resize the edge facing the scene. Two panels sharing an edge have a movable divider. A flick toward an edge collapses a panel to a peek tab. `[`/`]` toggle the two panels. Alt+arrows resize the active panel; Alt+`,` / Alt+`.` adjust the shared split. Layout presets and panel actions are also available through the palette.

Appearance offers themes, light/dark tone (`T`), accent colors, custom backdrops, transparency and motion preferences. These are interface settings, separate from simulation YAML. `--fresh` is useful when recovering an inconvenient saved layout. CLI help and some diagnostics remain in English. The GUI embeds the repository's `crates/hive-app/assets/fonts/LXGWWenKai-Regular.ttf` (LXGW WenKai, SIL Open Font License; see `OFL.txt`).

English is the default on every launch. Click **EN** in the upper right to cycle through **EN → 中文 → УКР → FR → DE → EN**. The tooltip always starts with **Switch language** and lists the five languages by their own names. Use `gui --lang fr` or `gui --lang de` to start directly in French or German.

Single-character shortcuts can be Enabled, Require Alt, or Disabled in the interface. Require Alt adds Alt to tool/play/reset/fit and other character shortcuts; comma step-back remains available as a plain shortcut only in Enabled mode because Alt+comma controls the divider. Character shortcuts do not run while typing in a focused text editor. `Ctrl/⌘ K`, `Ctrl/⌘ O`, `Ctrl/⌘ S`, `Ctrl/⌘ Shift+S` and `F1` remain available regardless of the single-key mode. `Ctrl/⌘ O` opens YAML/trajectory; `Ctrl/⌘ S` opens Save YAML; `Ctrl/⌘ Shift+S` saves a full studio screenshot.

#### Interface typeface

In **Appearance**, choose LXGW WenKai, Noto Sans CJK SC, Noto Serif CJK SC or ZCOOL XiaoWei. The interface previews the selected style immediately and remembers it when you reopen Studio. Scientific expressions use STIX Two Math for their variables, fractional rules and scripts.

### Visuals and linked analytics

Visuals controls particle coloring, colormap, scalar range, range lock/filtering, species visibility, rendering, bonds and scene appearance. A locked range makes successive images comparable; without it a scalar color can change because the displayed range changed. Cluster and order colors require corresponding computed observables. Bonds are geometric render rules; drawing a cylinder does not create a new force or chemical bond.

Analytics includes thermodynamics, speed histograms, RDF, MSD/diffusion, order metrics, clustering, structure factor and slab density. Adjust bin counts, RDF extent, density axis and DBSCAN radius/minimum points to suit the scale. Above 12,000 particles, automatic DBSCAN is paused. **Calculate** can still request it manually. The shared export pipeline omits DBSCAN above 20,000 particles by default and records the omission in the summary caveats. Linked plot selections can filter/highlight particles in the viewport; clear the selection/filter before concluding particles disappeared physically.

### Material morphology

In **Analytics**, use the **Materials** shortcut to jump to **8. Material morphology** in the same panel. Choose species A and B, a contact cutoff, a profile axis and the number of slabs. Studio refreshes morphology automatically while Analytics is open and the snapshot fits the automatic-analysis limit, including when you scrub a trajectory. **Analyze latest snapshot** requests a refresh on demand.

Check **Sample step** before comparing results. When settings change, the previous plot remains visible with **Stale · Updating…** until a matching result arrives. **Save CSV** becomes available with a matching result. Drag horizontally across the composition profile to select a slab range in the viewport. A matching density plot shares the selection.

- **Contacts and coordination.** A pair closer than the cutoff counts once. For distinct species, $Z_{AB}=n_{AB}/N_A$ gives the mean number of B neighbors per A particle. Reverse coordination uses the B population. Periodic boxes use minimum-image distances. In preset 18, inspect the guest environment as host–guest affinity changes.
- **Aggregates.** Select the same species twice to count connected contact clusters, including singletons, and measure the largest cluster in particles. In preset 20 choose Emitter twice and use a cutoff of 1.5 to compare aggregation.
- **Interface overlap.** Bin both species along one axis, then normalize each profile by its species population. The overlap is $O=\sum_i\min(p_{A,i},p_{B,i})$. Zero means the species share no occupied slabs, and one means the normalized profiles along this axis are identical. In preset 19 use the y axis and compare the same number of slabs. A one-dimensional profile cannot resolve segregation perpendicular to that axis.

## Statistics and interpretation

Thermodynamic plots include kinetic/potential/total energy, temperature, mean squared velocity and pressure. The summary records analysis settings, effective configuration and provenance. Statistical cards include sample counts, means, standard deviations/block estimates, drift diagnostics and ensemble-dependent quantities such as heat capacity. Samples from nearby steps are correlated; many samples do not automatically imply many independent observations.

The default equilibration discard is 20% of thermodynamic samples. Increase it only with a physical reason and inspect drift. MSD uses unwrapped motion across periodic boundaries. Diffusion is derived from a late-window linear fit with the dimensional factor; the default skips the first 30% of the time span. Inspect slope, fit quality and anomalous exponent before interpreting a diffusion coefficient. Very short runs, ballistic motion, confinement, changing populations and strong driven motion can make it misleading.

2D order uses $\psi_4$ and $\psi_6$, and 3D uses Steinhardt $q_4$ and $q_6$. Local and global order answer different questions: differently oriented crystallites can have high local order but low global order. The neighbor cutoff matters. RDF shells and coordination numbers depend on binning and cutoff; structure factor depends on the sampled spatial arrangement. DBSCAN is a geometric grouping with noise labels, not a chemical species detector.

Values use the configuration's simulation units. The program does not infer SI conversions from names such as water or NaCl. Consult [the equations and conventions](REFERENCE.en.md#equations) and [architecture](ARCHITECTURE.md) before using results quantitatively.

## Rewind, trajectories, saves and exports

The live timeline captures snapshots with a default stride of 50 simulation steps and a 256 MiB ring-buffer budget. Old frames are evicted; it is not an unlimited recording of every integration step. Comma steps backward, the timeline seeks recorded frames, and Play in replay mode advances buffered frames at approximately 30 fps. Return/Resume Live restores the live tip. Historical viewing does not append replayed frames to live thermodynamic/MSD history.

Open or drag in `.xyz`, `.extxyz`, `.xyz.gz` or `.extxyz.gz`. Studio reads available Extended XYZ fields such as unwrapped coordinates, local counts, cluster IDs, species masses and radii, and embedded order parameters. On load it populates thermodynamics and MSD history, plus order history when the trajectory contains order data. Scrubbing backward preserves the loaded order series.

**Imported pressure is kinetic only.** XYZ frames omit the interaction virial. The thermodynamics panel and export provenance identify the affected imported samples. Use the original run’s thermodynamics export for pressure including interactions. Keep the original YAML and provenance for the physical setup, because coordinates alone cannot recover the force field or stochastic and integrator state.

The file and decoded trajectory each have a 256 MiB loading limit. The in-memory timeline budget can further limit the frames available for scrubbing.

| Save/export | What it preserves |
| --- | --- |
| YAML | Setup and parameter values; dirty editor text takes precedence. |
| Extended XYZ snapshot | Current coordinates, IDs/species and supported particle properties. Optional cached analysis columns are included after recomputation for the exported coordinates, within the size guard. |
| Extended XYZ trajectory | Available buffered or loaded frames; not missing/evicted steps. |
| Thermodynamics CSV | Recorded time series. |
| Individual analytics CSV | The corresponding computed curve or assignments; compute/refresh first. |
| JSON summary | Configuration/provenance, current observables and available history statistics. |
| Analytics bundle | `manifest.json`, `summary.json` and available CSV measurements. Inspect the manifest and warnings for omissions. |
| Scene PNG | Offscreen particle scene, normally `1920 × 1080` from the GUI Save PNG action. |
| Studio screenshot | The full interface including panels. |
| PNG recording | A sequence of scene images, not an encoded video or restart file. |

**Export scope.** Choose **Active selection** for Extended XYZ snapshots and trajectories, JSON summaries and analytics bundles. Each trajectory frame is filtered separately. Summary and bundle exports describe the selected particles in the current frame. Pressure uses only the kinetic term in the full box volume. Potential energy sums the selected particles’ stored contributions, which can include interactions with their surroundings. No system-wide MSD or diffusion fit is copied into that selection. Order and DBSCAN filters require at most 20,000 particles per input frame. For larger frames use a species, position or speed filter, or select **All particles**.

With **All particles**, summary and bundle histories end at the displayed frame. Exporting leaves later frames available for replay. Cluster CSVs contain one row per particle, including noise, sorted by original ID.

GUI analytics bundle/JSON export refreshes missing or stale observables subject to size guards, even when Analytics is closed. Individual CSV exports use their currently computed curves. Snapshot observables and history statistics have different time coverage; inspect provenance and sample counts.

PNG recording asks for a directory, starts playback, and captures every second rendered frame, up to 600 accepted frames by default. Encoding uses a bounded queue of six frames; capture skips frames under backpressure. Stopping drains pending writes and reports success or a disk error. Recording pauses with the simulation. Use an empty directory: frame names start at `frame_00000.png` and can overwrite matching previous names. Constant simulation time between recorded images is not guaranteed. For a deterministic time cadence, export XYZ with `run --xyz-every` instead.

## Configuration and parameter paths

Start from a shipped preset and validate the edited copy. Important YAML groups are:

- `simulation`: `count`, `dT`, `size`, `threeDimensions`, `passesPerFrame`, boundary, integrator, thermostat, velocity/force limits and thermostat targets.
- `particles`: named species with color, radius, mass, charge, distribution and optional spontaneous `convertTo`.
- `interactions`: pair potentials and external forces. Supported pair families are Lennard-Jones, Morse, simplified Tersoff, Yukawa/Coulomb, WCA, Buckingham, Harmonic, Mie and Gaussian. Stillinger–Weber adds three-body angular interactions. External forces include gravity, electric/magnetic fields, vortex and harmonic trap.
- `annealing`: named stages with `duration_steps`, `start_target_v2`, `end_target_v2` and `strength`.
- `reactions`: reactants/products, cutoff, probability and energy barrier.
- `bond_rules`: pair names, cutoff, cylinder style/color/radius for rendering.

Boundary choices are `periodic`, `softWall`, `reflect`; integrators are `velocityVerlet`, `langevin`, `minimize`; thermostats are `none`, `berendsen`, `langevin`, `noseHoover`. Minimize is energy relaxation rather than thermal real-time dynamics. Do not interpret minimized steps as a physical diffusion trajectory.

Numeric CLI overrides use canonical dotted paths. Examples:

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu --steps 10 \
  --set simulation.count=32 --set simulation.dT=0.002 \
  --set particles.ligand.mass=2 \
  --set interactions.morse.ligand-monomer.De=8
```

CLI `--set` is numeric; change string/enum settings such as boundary or thermostat in YAML/the GUI. Quote paths or filenames containing shell-special characters. `!param;min=0.1;max=15.0 2.5` makes a numeric field a live slider with bounds and default 2.5. Live updates to `particles.<Species>.mass` and `particles.<Species>.radius` take effect on existing particles without resetting positions, velocities, step count or simulated time. The effective mass has a floor of `0.0001`. Record when the change occurs if you interpret statistics spanning the edit. A slider range is not proof that every combination is stable. See the shipped presets and [YAML example](REFERENCE.en.md#yaml) for complete configurations.

## Limits and troubleshooting

- Limits in this source include one million particles, 256 species, one MiB YAML input, 200 passes per frame, and GPU spatial-grid capacity checks. Adapter memory/texture/storage limits can fail below these bounds. Validation errors explain invalid sizes, species references and parameter combinations.
- Automatic periodic heavy analytics is guarded above 12,000 particles. Full export heavy analytics is omitted above 20,000 by default. Missing measurements should be read as unavailable, not as zero. Explicit individual analysis/export behavior can differ from the bundle's guard.
- No automatic GPU-to-CPU fallback is promised. If the GUI/GPU command cannot create an adapter, update the graphics driver and verify Metal/Vulkan/DX12 availability. Use `run --backend cpu` for numerical work; omit PNG options on GPU-less systems.
- If the GUI is hidden or panels are awkward, restart with `gui --fresh --layout classic`. Use `F1` and the palette if character shortcuts are disabled or conflict with the current input focus.
- On a GPU lock/readback failure the studio pauses and reports a fault. Save useful setup data and reset/restart after checking the driver. A failed readback must not be taken as a successful export.
- If a YAML file fails, run `validate FILE`; check UTF-8 encoding, indentation, force names and species-pair spelling. Files above the YAML size limit are rejected. Warnings still deserve review even when validation succeeds.
- Exploding energies, capped velocities or unstable patterns call for a smaller timestep, less extreme forces, sensible initialization and thermostat review. Force/velocity caps change the modeled dynamics and can obscure a bad setup.
- Empty/short histories and omitted large-system measurements cannot support uncertainty or diffusion claims. Increase run duration and inspect equilibration, drift and fit diagnostics.
- Output paths are relative to the working directory. Use writable destinations and separate directories per run. Existing CLI outputs may be overwritten. A failed export can leave partial files; check the status, manifest and actual file contents.
- If a background analysis fails, Studio clears the pending request and reports the error. Reset the simulation to retry a disconnected analysis worker.
- Enable diagnostic logging with `RUST_LOG=info ./particle-dance ...` on macOS/Linux, or `$env:RUST_LOG='info'` before launching from PowerShell. Include the command, YAML, backend, adapter, seed and full error text when reporting a bug.
