# Particle/Dance

**English** · [简体中文](README.zh-CN.md) · [Download v0.12.1](https://github.com/FelixJiashengFu/particle-rust/releases/tag/v0.12.1) · [User manual (PDF)](docs/Particle-Dance-User-Guide.pdf)

## v0.12.1 · Selection and replay exports

Export selected particles from Studio, keep replay statistics aligned with the displayed frame, and preserve non-contiguous particle IDs in cluster tables. [Release notes](docs/release-notes/v0.12.1.md)

## v0.12.0 · French and German interfaces

English is the default on every launch. Click **EN** in the upper right to cycle through **EN → 中文 → УКР → FR → DE → EN**. The tooltip always starts with **Switch language** and lists the five languages by their own names. The materials lab, molecular workbench and both interactive HTML reports also support all five languages. [Release notes](docs/release-notes/v0.12.0.md)

## How particles order and disperse

<picture>
  <source media="(max-width: 600px)" srcset="docs/phase-gallery/images/cover-en-mobile.webp">
  <img src="docs/phase-gallery/images/cover-en.webp" alt="Particle/Dance simulation details showing square ionic domains, a silicon network, two colloidal species, and cold argon-like clusters">
</picture>

Against Starry Sky, ions form chains and then square domains, while red and blue colloids separate into ordered patches. Against Sunset, silicon regains local tetrahedral order after a quench and cold clusters in an argon-like film disperse on reheating. The cover shows details from four simulation captures. Each three-frame sequence below follows one GPU trajectory. [Gallery, measurements, and reproduction commands](docs/phase-gallery/README.md)

| Experiment | Evidence from the pictured states | Config |
| --- | --- | --- |
| 2D ionic film | Mean unlike-ion coordination rises from 0.85 to 2.21 to 3.31. About 37% of sites meet the local square-order criterion in the last frame. | [YAML](presets/11_ionic_film.yml) |
| 3D silicon | Mean tetrahedral order falls from 0.693 to 0.436 during heating, then recovers to 0.746 after quenching. | [YAML](presets/12_silicon_cycle.yml) |
| 2D binary colloid | Unlike neighbors fall from 49.2% to 12.7% to 0.9% of counted pairs. Local sixfold order rises from 0.454 to 0.679 to 0.964. | [YAML](presets/13_colloid_demixing.yml) |
| 2D argon-like film | The mean neighbor count rises from 1.30 when hot to 4.25 after cooling, then falls to 1.44 on reheating. | [YAML](presets/14_argon_film.yml) |

Open Presets and load 11–14 to run the four gallery models. Search **OLED** for the three film morphology models (18–20). Search **battery** to find presets 15–17. Use 15 and 16 to compare electrolyte coordination at two salt fractions, or 17 to study how binding strength changes tracer trapping. [Electrolyte comparison](docs/ELECTROLYTE-PRESETS.md) · [Dynamic ion trapping](docs/ION-TRAPS.md) · [Pair survival and return](tools/CONTACTS.md)

**[Research quick start](docs/RESEARCH.md)** · [25 upstream tools and references](docs/RESEARCH-ECOSYSTEM.md) · [Read-only MCP](docs/RESEARCH-MCP.md) · [Release notes](docs/release-notes/v0.12.1.md)

Run three seeds from one YAML, check forces and energies with OpenMM and inspect sampling uncertainty, local order and scattering in an offline report. Direct [S(k)](docs/SCATTERING.md) runs in the native executable. The optional Python 3.12 workflow includes a [reproducible LJ example](tools/examples/shifted-lj.yml) and three project skills.

<details>
<summary>Show all four three-frame sequences</summary>

**Ionic film · hot dispersion → chains → square-ordered domains**

![Three states of the ionic film showing a hot dispersion, chains, and square-ordered domains](docs/phase-gallery/images/ionic-film.webp)

**Silicon · initial network → loss of local order on heating → quenched network**

![Three states of Stillinger–Weber silicon before heating, at high temperature, and after quenching](docs/phase-gallery/images/silicon-cycle.webp)

**Binary colloid · mixed particles → growing domains → locally hexagonal domains**

![Three states of the binary colloid showing demixing and the growth of locally ordered domains](docs/phase-gallery/images/colloid-demixing.webp)

**Argon-like film · hot dispersion → cold clusters → reheated dispersion**

![Three states of the argon-like film showing dispersed particles, cold clusters, and dispersion on reheating](docs/phase-gallery/images/argon-film.webp)

</details>

[![GitHub Release](https://img.shields.io/github/v/release/FelixJiashengFu/particle-rust?label=Release&color=10b981)](https://github.com/FelixJiashengFu/particle-rust/releases/latest)
[![CI](https://github.com/FelixJiashengFu/particle-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/particle-rust/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Particle/Dance runs 2D and 3D particle simulations in Rust. Use the native Studio to inspect particles, adjust forces and plot measurements, or run the same YAML from the CLI for CPU/GPU simulations, parameter sweeps and comparisons across independent runs.

Use `gui --lang` with `en`, `zh`, `uk`, `fr` or `de` to set the language for one session. Studio bundles LXGW WenKai for Chinese text in panels, plots and the YAML editor. CLI help and some low-level diagnostics use English.

[English user guide](docs/USER-GUIDE.en.md) · [中文操作手册](docs/USER-GUIDE.zh-CN.md) · [Mathematical derivations](docs/THEORY.md) · [Architecture and shaders](docs/ARCHITECTURE.md)

---

## ⬇️ Release Download & Quickstart

Download the archive for your platform. Each package contains the executable, 27 YAML presets, research tools, sample inputs, the bilingual user guide and license notices. [Release v0.12.1](https://github.com/FelixJiashengFu/particle-rust/releases/tag/v0.12.1)

On macOS, open `Particle-Dance.app` in Finder or use the CLI beside it. The application has an ad hoc signature and is not notarized by Apple.

| Platform | Architecture / GPU Backend | Archive |
| --- | --- | --- |
| **Windows** | `x86_64` (Vulkan / DirectX 12) | [`Particle-Dance-v0.12.1-windows-x86_64.zip`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-windows-x86_64.zip) |
| **macOS** | Apple Silicon `aarch64` (Metal) | [`Particle-Dance-v0.12.1-macos-aarch64.tar.gz`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-macos-aarch64.tar.gz) |
| **macOS** | Intel `x86_64` (Metal) | [`Particle-Dance-v0.12.1-macos-x86_64.tar.gz`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-macos-x86_64.tar.gz) |
| **Linux** | `x86_64` (Vulkan), glibc ≥ 2.39 (Ubuntu 24.04+) | [`Particle-Dance-v0.12.1-linux-x86_64.tar.gz`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-linux-x86_64.tar.gz) |
| **Checksums** | SHA-256 verification | [`SHA256SUMS.txt`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/SHA256SUMS.txt) |

On Debian or Ubuntu, the X11 window needs the `libxkbcommon-x11-0` runtime package. On a minimal desktop, install it with `sudo apt-get install libxkbcommon-x11-0` before launching the Studio.

**Unzip and launch**

```powershell
# Windows (PowerShell)
Expand-Archive .\Particle-Dance-v0.12.1-windows-x86_64.zip -DestinationPath .
cd .\Particle-Dance-v0.12.1-windows-x86_64
.\particle-dance.exe
```

```bash
# Apple Silicon macOS (use the matching archive name above on Intel macOS or Linux)
tar -xzf Particle-Dance-v0.12.1-macos-aarch64.tar.gz
cd Particle-Dance-v0.12.1-macos-aarch64
./particle-dance
```


## How the simulator is organized

Edges group responsibilities. During a run, `hive-app` loads YAML and `hive-core` validates and initializes the model. The CPU backend advances this state directly. The GPU backend packs the model for `hive-gpu`. `hive-analytics` computes observables from snapshots, stable particle IDs or reduced statistics for the Studio and CLI exports.

```mermaid
flowchart LR
    A["Particle/Dance"]
    A --> B["Inputs and configuration"]
    B --> C["YAML, !param, presets<br/>Parse, validate, apply overrides"]
    B --> D["Seeded initialization<br/>Particle state and stable IDs"]
    A --> E["Simulation step"]
    E --> F["CPU reference · Rayon<br/>Grid, forces, integrator, reactions"]
    E --> G["GPU compute · WGSL<br/>Grid counts, scan, scatter, neighbor forces<br/>Update state and reduce statistics"]
    A --> H["Measurement"]
    H --> I["Statistics and snapshots<br/>Kinetic energy, potential energy, virial"]
    H --> J["Structure and transport<br/>RDF, order, MSD, clusters, density"]
    A --> K["Interaction and output"]
    K --> L["Native Studio · egui and wgpu<br/>Camera, brushes, replay, plots"]
    K --> M["CLI and export<br/>Runs, sweeps, comparison, benchmarks<br/>XYZ, CSV, JSON and PNG"]
```

[Model and physics](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-core/src/lib.rs) · [GPU dispatch](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-gpu/src/engine.rs) · [Analysis pipeline](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/pipeline.rs) · [Application entry point](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-app/src/main.rs)


## Visual & Physics Gallery

| Chinese · appearance panel in WenKai | Ukrainian · analytics panel |
| --- | --- |
| ![中文](docs/assets/studio-v040-zh.jpg) | ![Українська](docs/assets/studio-v040-uk.jpg) |


### Liquid Glass Studio (v0.3.0)

![particle-hive-rs Liquid Glass Studio](docs/assets/studio_gui.png)

*The simulation fills the window; the dock, the tool rail, the panels, the camera capsule and the status bar float over it as dark frosted glass that refracts and mirrors the particles beneath and beside it (`01_morse_liquids`, command palette open). Screenshots in this section were captured on Mesa's software rasterizer (`llvmpipe`), hence the single-digit FPS readout; display rate depends on the device, scene and passes per frame.*

#### 30 themes, light or dark

![Six of the thirty themes](docs/assets/studio_themes_grid.png)

*Six of the thirty themes (`gui --theme <id>`, or *Appearance* in the inspector; `particle-hive-rs themes` lists them). Themes follow the four background families of Yejian PDF — solid, gradient, texture (linen, paper grain, marble, wood, terrazzo, charcoal) and atmosphere (starry sky, candlelight, rain on a window, tundra mist, sunset, blank space) — plus six studio themes made for particles. Light themes get light glass, ink text and darker accents, all contrast-checked (text ≥ 7:1 on its panel in a unit test).*

<details>
<summary><b>The Appearance tab: swatch cards, group filters, accents, a custom backdrop (<code>--theme rice_paper --lang zh</code>)</b></summary>

![Appearance tab on the Rice Paper theme](docs/assets/studio_themes.png)

</details>

#### Panels that dock anywhere

![Workbench on the left, inspector as a bottom drawer, on the Linen theme](docs/assets/studio_drawer.png)

*Drag a panel by the grip on its top edge: near an edge it docks there (a preview shows where), anywhere else it floats. Two panels on one edge share it with a divider; the edge facing the scene resizes; a fast flick toward an edge puts a panel away and leaves a small tab there to pull it back. The camera glides so the scene stays centred in whatever space is left. Arrangements: `--layout classic | mirrored | bottom-drawer | stacked-right | floating | focus`, the ▦ Layout menu, or the command palette.*

<details>
<summary><b>Statistics in the Analytics tab (<code>--lang zh</code>)</b></summary>

![Statistics card with block-averaged errors](docs/assets/studio_gui_zh.png)

</details>

<details>
<summary><b>Particle inspector, and the brush popover on the Graphite theme</b></summary>

![Inspector and glass cards over the NaCl crystal](docs/assets/studio_inspect.png)

![Brush popover next to the tool rail](docs/assets/studio_brush.png)

</details>

### Quantum chemistry tools

[Fit a Morse pair](docs/QUANTUM-MORSE.md) from an H₂ full configuration interaction scan or an external energy table. The optional Python tool reports held-out errors and converts fitted parameters to model units. Related work on [molecular HF and DFT](docs/MOLECULAR-QM.md) and [periodic tight binding](docs/PERIODIC-XTB.md) uses saved snapshots.

### New in v0.8.0

Run [matched-seed comparisons](docs/THEORY.md#matched-seeds-in-a-parameter-sweep--同种子配对比较) with `paired-sweep`. The `trajectory` command measures contact survival, charge transport, tracer dynamics and tetrahedral order. All five analyses run directly in the Rust executable.

Run the example from the extracted archive. Quantum chemistry tools use optional Python dependencies. [Molecules and spectra](docs/MOLECULAR-QM.md) · [CUDA setup](docs/QM-ENGINE.md) · [Release notes](docs/release-notes/v0.8.0.md)

```sh
particle-hive-rs trajectory silicon-order docs/phase-gallery/frames/silicon-cycle.xyz.gz
particle-hive-rs trajectory --help
```

### Studio v0.6.0 screenshots

| Thermodynamic quantities and heat capacity | Material morphology measurements |
| :---: | :---: |
| ![Native mathematical typesetting in the thermodynamics panel](docs/assets/studio-v060-analytics.webp) | ![Coordination and species profiles at an OLED interface](docs/assets/studio-v060-materials.webp) |

[View the interface typeface picker](docs/assets/studio-v060-appearance.webp)

### Advanced materials

Select **Advanced materials** below the preset search box, then search by number or name. Select **All** to include other groups. The images show step 260 on an Apple M2 GPU with seed 42. These reduced-unit models illustrate structural changes. [Measurements and model limits](docs/advanced-materials/README.md)

| 21 · Graphene | 22 · MoS₂ monolayer | 23 · CsPbBr₃ perovskite |
| :---: | :---: | :---: |
| [![Graphene](docs/advanced-materials/21.webp)](presets/21_graphene.yml) | [![MoS₂ monolayer](docs/advanced-materials/22.webp)](presets/22_mos2.yml) | [![CsPbBr₃ perovskite](docs/advanced-materials/23.webp)](presets/23_cspbbr3.yml) |

| 24 · Cantor alloy | 25 · Porous COF | 26 · Kagome lattice |
| :---: | :---: | :---: |
| [![Cantor alloy](docs/advanced-materials/24.webp)](presets/24_cantor_alloy.yml) | [![Porous COF](docs/advanced-materials/25.webp)](presets/25_cof_pores.yml) | [![Kagome lattice](docs/advanced-materials/26.webp)](presets/26_kagome.yml) |

| 27 · h-BN | 28 · Diamond | 29 · Fluorite | 30 · B2 NiAl |
| :---: | :---: | :---: | :---: |
| [![h-BN](docs/advanced-materials/27.webp)](presets/27_hbn_sheet.yml) | [![Diamond](docs/advanced-materials/28.webp)](presets/28_diamond.yml) | [![Fluorite](docs/advanced-materials/29.webp)](presets/29_fluorite.yml) | [![B2 NiAl](docs/advanced-materials/30.webp)](presets/30_nial_b2.yml) |

### OLED film morphology

In **Analytics**, the materials section shows species-pair contact counts, mean coordination, connected aggregates and directional profile overlap. It refreshes when you change the species or analysis settings. Each measurement identifies its sampling step and can be exported as CSV. [User guide](docs/USER-GUIDE.en.md#material-morphology)

For textbook-style quantities and a live typeface picker, open the Analytics and Appearance tabs. UI typefaces include LXGW WenKai, Noto Sans, Noto Serif and ZCOOL XiaoWei. Variables and equations use STIX Two Math.

Search **OLED** in the Studio Presets panel for three reduced-unit bead models. Each particle represents a material component. The outputs describe spatial organization and contacts. Predicting light output or device efficiency requires electronic and optical models.

| 18 · Host–guest emissive layer | 19 · Transport-layer interface | 20 · Emitter aggregation |
| :---: | :---: | :---: |
| ![Host and guest beads in the emissive-layer model](docs/assets/oled_host_guest.webp) | ![Two transport materials across the prepared interface](docs/assets/oled_bilayer_interface.webp) | ![Emitter contacts in the host matrix](docs/assets/oled_emitter_aggregation.webp) |
| Examine the distribution of dilute guests in a host matrix. [YAML](presets/18_oled_host_guest.yml) | Start from a mixture and drive the two species toward opposite sides of a confined film to form an interface. [YAML](presets/19_oled_bilayer_interface.yml) | Vary the attraction between emitters and compare their nearest-neighbor contacts. [YAML](presets/20_oled_emitter_aggregation.yml) |

All three images show step 2,000 on an Apple M2 GPU with seed 42. Colors identify the bead species. Lines in preset 20 mark emitter pairs within 1.5 reduced length units. Experimental context for guest aggregation is available in [Role of Guest Materials in the Lower Stability of Solution-Coated versus Vacuum-Deposited Phosphorescent OLEDs](https://pubmed.ncbi.nlm.nih.gov/35119829/).

In a paired CPU run at seed 42, the mean ETL minus HTL position along y after 2,400 steps was 4.53 reduced length units with the preparation forces and 0.12 with both forces set to zero. Allow the initially random configurations to relax before sampling.

<details>
<summary>Ionic NaCl crystal from preset 07</summary>

![Ionic NaCl crystal from preset 07](docs/assets/ionic_nacl.png)

[Preset 07](presets/07_ionic_nacl_crystal.yml), 1,500 steps on the RTX 2080.

</details>

---

## Simulation capabilities

| Component | Implemented behavior |
| --- | --- |
| Force field | Nine radial interaction types, including simplified coordination-dependent Tersoff, plus angular Stillinger–Weber and five external fields. The theory section specifies derivatives, cutoffs and clamping. |
| Integration | Velocity Verlet, Langevin BAOAB and energy minimization. Boundary choices are periodic, reflecting or soft wall. The model supports annealing, mass-dependent reaction barriers and species conversion. |
| Backends | The Studio advances on a compute-capable GPU. Headless runs and sweeps offer a Rayon CPU reference. Benchmarks report the selected backend and particle count. |
| Rendering | Analytic sphere impostors, dynamic bond cylinders, three bond styles, seven color modes, six colormaps, clipping and species visibility. Rendered bonds follow the YAML distance rules. |
| Measurement | Energy, temperature, virial pressure, speed distributions, RDF, MSD, bond-orientational order, DBSCAN, structure factors and density profiles. |
| Experiment records | Seeded runs, parameter sweeps, ensemble comparisons, Extended XYZ trajectories, curve CSVs, summary JSON, offscreen PNGs and Studio frame sequences. |

## Historical Performance Benchmarks (RTX 2080 vs Rayon CPU)

Historical measurements from the project, recorded with `target\release\particle-hive-rs.exe bench` on `10_benchmark_100k` (constant-density 2D Morse argon, box scaled by $`\sqrt{N}`$). Hardware: **NVIDIA GeForce RTX 2080** GPU vs **AMD Ryzen 9 9950X3D (16 cores / 32 threads)** Rayon CPU.

| Particle Count $`N`$ | Backend | Steps | Wall Time (ms) | ms / step | Throughput (M particle-steps/s) | GPU vs CPU Speedup (Same $`N`$) |
| ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `1,000` | GPU (RTX 2080) | 300 | `73.70` | `0.2457` | `4.07` | `0.97×` *(dispatch-bound)* |
| `1,000` | CPU (Rayon 32T) | 100 | `23.73` | `0.2373` | `4.21` | `1.00×` |
| `10,000` | GPU (RTX 2080) | 300 | `83.53` | `0.2784` | `35.91` | **`5.30×`** |
| `10,000` | CPU (Rayon 32T) | 100 | `147.50` | `1.4750` | `6.78` | `1.00×` |
| `50,000` | GPU (RTX 2080) | 300 | `245.24` | `0.8175` | `61.17` | — |
| `100,000` | GPU (RTX 2080) | 300 | `422.45` | `1.4082` | **`71.01`** | — |

---

## Mathematical Formulation

The equations below describe the implemented models in reduced MD units. [Theory and source guide](docs/THEORY.md) gives the derivations, CPU/WGSL correspondence, and limits of the numerical and statistical conventions.

### 1. Sign & Minimum Image Convention

For particles $`i`$ and $`j`$, let $`\mathbf{r}_{ij} = \mathbf{x}_i - \mathbf{x}_j`$. Under `Periodic` boundaries, the Minimum Image Convention (MIC) wraps each active axis:

```math
\Delta x_\alpha \leftarrow \Delta x_\alpha - L_\alpha \mathrm{round}\left(\frac{\Delta x_\alpha}{L_\alpha}\right), \qquad r = \|\mathbf{r}_{ij}\|, \qquad \hat{\mathbf{r}}_{ij} = \frac{\mathbf{r}_{ij}}{r}
```

Positive scalar force $`F(r) \gt 0`$ is **repulsive** (pushes $`i`$ along $`+\hat{\mathbf{r}}_{ij}`$), and negative $`F(r) \lt 0`$ is **attractive**:

```math
F(r) = -\frac{\mathrm{d}V(r)}{\mathrm{d}r}, \qquad \mathbf{F}_{ij} = F(r)\,\hat{\mathbf{r}}_{ij}, \qquad U_i \mathrel{+}= \frac{1}{2}V(r), \qquad W_i \mathrel{+}= \frac{1}{2}r F(r)
```

For a radial potential, the chain rule gives $\nabla_i V=(dV/dr)\hat{\mathbf r}_{ij}$. The half factors count each symmetric pair once in the energy and virial sums. The force pass searches the same and adjacent cells, so an unbounded term such as Lennard–Jones has a grid-dependent evaluated range. A finite radial cutoff should fit inside the shortest active cell width. Distance and exponent guards and force clipping can change the applied force–energy relationship.

### 2. All 9 Pairwise Potentials

1. **Lennard-Jones (12-6)** (`lennardJones`):

```math
V_{\text{LJ}}(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right], \qquad F_{\text{LJ}}(r) = \frac{24\varepsilon}{r}\left[2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right]
```

Both backends guard the radius with $r\ge10^{-4}$ and cap $\sigma/r$ at 20.

2. **Morse** (`morse`, shifted by $`-D_e`$ so $`V(\infty) = 0`$ and $`V(r_e) = -D_e`$):

```math
V_{\text{Morse}}(r) = D_e\left[\left(1 - e^{-a(r - r_e)}\right)^2 - 1\right], \qquad F_{\text{Morse}}(r) = -2 a D_e e^{-a(r - r_e)}\left(1 - e^{-a(r - r_e)}\right)
```

3. **Simplified Bond-Order Tersoff** (`tersoff_simple`):  
   Smooth cutoff $`f_c(r)`$ with `cutoffR` $`= R`$ and `cutoffD` $`= D`$:

```math
f_c(r) = \begin{cases} 1, & r \le R - D \\ \dfrac{1}{2} - \dfrac{1}{2}\sin\left(\dfrac{\pi}{2}\dfrac{r - R}{D}\right), & R - D < r < R + D \\ 0, & r \ge R + D \end{cases}
```

   Local coordination number $`z_i = \sum_{j \ne i} f_c(r_{ij})`$ and bond-order factor $`b_{ij}(z_i) = \left(1 + (\beta z_i)^n\right)^{-1/(2n)}`$:

```math
V_{\text{Tersoff}}(r, z_i) = f_c(r)\left(A e^{-\lambda_1 r} - b_{ij}(z_i) B e^{-\lambda_2 r}\right), \qquad F_{\text{Tersoff}}(r, z_i) = -\left.\frac{\partial V_{\text{Tersoff}}}{\partial r}\right|_{z_i}
```

   The coordination sum uses the global cutoff parameters, while the pair potential may use its own cutoff. Holding $z_i$ fixed omits its chain-rule contribution. If $z_i\ne z_j$, the two directed forces can have different magnitudes.

4. **Screened Coulomb / Yukawa** (`yukawa` / `coulomb`):  
   When YAML specifies `coulomb: { k }` without an explicit `strength`, `hive-core` sets $`S = k q_a q_b`$ and $`\kappa = 0`$.

```math
V_{\text{Yukawa}}(r) = \begin{cases} S\dfrac{e^{-\kappa r}}{r} - V_{\text{shift}}, & r < r_{\text{cut}} \text{ or } r_{\text{cut}} \le 0 \\ 0, & r \ge r_{\text{cut}} > 0 \end{cases}, \qquad F_{\text{Yukawa}}(r) = S\frac{e^{-\kappa r}}{r}\left(\frac{1}{r} + \kappa\right)
```

   where $`V_{\text{shift}} = S e^{-\kappa r_{\text{cut}}} / r_{\text{cut}}`$ when $`r_{\text{cut}} \gt 0`$, and $`0`$ otherwise.

5. **Weeks–Chandler–Andersen (WCA)** (`wca`):

```math
r_{\text{cut}} = 2^{1/6}\sigma, \qquad V_{\text{WCA}}(r) = \begin{cases} V_{\text{LJ}}(r) + \varepsilon, & r < r_{\text{cut}} \\ 0, & r \ge r_{\text{cut}} \end{cases}, \qquad F_{\text{WCA}}(r) = \begin{cases} F_{\text{LJ}}(r), & r < r_{\text{cut}} \\ 0, & r \ge r_{\text{cut}} \end{cases}
```

6. **Buckingham (exp-6) with Soft-Core Wall Guard** (`buckingham`):  
   For $`r \ge r_{\min}`$:

```math
V_{\text{Buck}}(r) = A e^{-Br} - \frac{C}{r^6}, \qquad F_{\text{Buck}}(r) = A B e^{-Br} - \frac{6C}{r^7}
```

   Below a positive guard radius $r_{\min}$, a quadratic wall uses $F_0=\max(F_{\rm Buck}(r_{\min}),10)$. The energy joins continuously. Its derivative also joins continuously when $F_{\rm Buck}(r_{\min})\ge10$.

```math
V_{\text{wall}}(r) = V_{\text{Buck}}(r_{\min}) + F_0(r_{\min} - r) + 250(r_{\min} - r)^2, \qquad F_{\text{wall}}(r) = F_0 + 500(r_{\min} - r)
```

7. **Harmonic Spring** (`harmonic`, active for $`r \lt r_{\text{cut}}`$ or all $`r`$ if $`r_{\text{cut}} \le 0`$):

```math
V_{\text{Harm}}(r) = \frac{1}{2}k(r - r_0)^2, \qquad F_{\text{Harm}}(r) = -k(r - r_0)
```

8. **Generalized Mie** $`(n, m)`$ (`mie`, falls back to $`(12, 6)`$ if $`n, m \le 0`$ or $`|n - m| \lt 10^{-3}`$):

```math
C(n, m) = \frac{n}{n - m}\left(\frac{n}{m}\right)^{\frac{m}{n - m}}, \qquad V_{\text{Mie}}(r) = C\varepsilon\left[\left(\frac{\sigma}{r}\right)^n - \left(\frac{\sigma}{r}\right)^m\right], \qquad F_{\text{Mie}}(r) = \frac{C\varepsilon}{r}\left[n\left(\frac{\sigma}{r}\right)^n - m\left(\frac{\sigma}{r}\right)^m\right]
```

9. **Gaussian Core / Well** (`gaussian`):

```math
V_{\text{Gauss}}(r) = A \exp\left(-\frac{(r - r_0)^2}{2\sigma^2}\right), \qquad F_{\text{Gauss}}(r) = A \frac{r - r_0}{\sigma^2} \exp\left(-\frac{(r - r_0)^2}{2\sigma^2}\right)
```

### 3. True 3-Body Stillinger–Weber (`stillinger_weber`)

Within cutoff $`r_{\text{cut}} = a\sigma`$, Stillinger–Weber sums a two-body term $`V_2(r)`$ and a three-body angular term $`V_3(\mathbf{u}, \mathbf{v})`$ around apex $`i`$ with neighbors $`j, k`$ ($`\mathbf{u} = \mathbf{x}_j - \mathbf{x}_i`$, $`\mathbf{v} = \mathbf{x}_k - \mathbf{x}_i`$, $`\cos\theta_{jik} = \hat{\mathbf{u}}\cdot\hat{\mathbf{v}}`$):

```math
V_2(r) = \varepsilon A \left[B\left(\frac{r}{\sigma}\right)^{-p} - \left(\frac{r}{\sigma}\right)^{-q}\right]\exp\left(\frac{\sigma}{r - a\sigma}\right)
```

```math
V_3(\mathbf{u}, \mathbf{v}) = \varepsilon \lambda \exp\left(\frac{\gamma\sigma}{r_{ij} - a\sigma} + \frac{\gamma\sigma}{r_{ik} - a\sigma}\right)\left(\cos\theta_{jik} - \cos\theta_0\right)^2
```

Let $c=\hat{\mathbf u}\cdot\hat{\mathbf v}$, $r_u=\lVert\mathbf u\rVert$, $r_c=a\sigma$, and $C$ be the prefactor in $V_3=C(c-\cos\theta_0)^2$. Since $\nabla_{\mathbf u}c=(\hat{\mathbf v}-c\hat{\mathbf u})/r_u$, the product rule gives

```math
\nabla_{\mathbf u} V_3 =
- V_3\frac{\gamma\sigma}{(r_u-r_c)^2}\hat{\mathbf u}
+2C(c-\cos\theta_0)\frac{\hat{\mathbf v}-c\hat{\mathbf u}}{r_u}.
```

The second gradient exchanges the arms. Before clipping, the force on the apex is the negative sum of the arm forces. The virial is $W_3=\mathbf u\cdot\mathbf F_j+\mathbf v\cdot\mathbf F_k$, and each particle contributes $V_3/3$ to the energy tally. One global parameter set gives a common model across both backends. Mixed-species scopes are packed by the first two names, so they cannot express arbitrary triplet-specific terms. A CPU test compares the forces against a finite-difference gradient and checks a particular NVE trajectory against a 0.3% drift tolerance. [Physics tests](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-core/tests/physics_and_yaml.rs)

### 4. All 5 Individual / External Forces

1. **Gravity** (`gravity`): $`\mathbf{F} = m\mathbf{g}`$, $`V = -m\mathbf{g}\cdot\mathbf{x}`$ (scalar `force` acts along $`Y`$ for `ConstantForce` compatibility).
2. **Electric Field** (`electric_field`): $`\mathbf{F} = q_{\text{eff}}\mathbf{E}`$, $`V = -q_{\text{eff}}\mathbf{E}\cdot\mathbf{x}`$, where $`q_{\text{eff}} = q`$ if $`|q| \gt 10^{-6}`$, else $`1`$.
3. **Magnetic field** (`magnetic_field`) applies $\mathbf F=q_{\rm eff}(\mathbf v\times\mathbf B)$ and contributes zero potential energy. The continuous force does zero work. The explicit velocity update can still change the discrete kinetic energy.
4. **Vortex** (`vortex`): Swirls around the $`Z`$ axis centered at $`\mathbf{c}`$, with $`\mathbf{d}_{xy} = (x - c_x, y - c_y, 0)`$ and $`\rho = \sqrt{\max(\|\mathbf{d}_{xy}\|^2, 1)}`$:

```math
\mathbf{F}_{\text{vortex}} = s_{\text{tang}}\frac{(-d_y, d_x, 0)}{\rho} - s_{\text{inward}}\frac{\mathbf{d}_{xy}}{\rho}
```

5. **Harmonic Trap** (`harmonic_trap`): $`\mathbf{F} = -k(\mathbf{x} - \mathbf{c})`$, $`V = \frac{1}{2}k\|\mathbf{x} - \mathbf{c}\|^2`$ ($`z`$ zeroed in 2D).

### 5. Integrators & Thermostats

With $`k_B=1`$ and $`d\in\{2,3\}`$, `targetVelocity` is the target unweighted mean squared speed for Berendsen coupling. BAOAB and Nosé–Hoover use the same setting to define temperature $`T_*=\texttt{targetVelocity}/d`$. At this temperature a species of mass $`m`$ has expected squared speed $`dT_*/m`$.

- **`VelocityVerlet`** applies a half-kick, full drift, and a half-kick using the newly evaluated force. For conservative position-dependent forces with inactive guards, this is the conventional second-order symplectic integrator.
- **`Langevin` (BAOAB)**: Splitting $`\text{B}(\Delta t/2) \to \text{A}(\Delta t/2) \to \text{O} \to \text{A}(\Delta t/2) \to \text{B}(\Delta t/2)`$, where the O-step applies exact Ornstein–Uhlenbeck noise:

```math
c_1 = e^{-\mathrm{clamp}(\gamma \Delta t,0,40)}, \qquad \mathbf{v} \leftarrow c_1\mathbf{v} + \sqrt{(1 - c_1^2)\frac{T_*}{m}}\,\boldsymbol{\eta}, \qquad \boldsymbol{\eta} \sim \mathcal{N}(0, I_d)
```

- **`Minimize`** moves along $\Delta t\mathbf F/m$, caps the displacement at $\min(v_{\max}\Delta t,\texttt{minGridSize}/4)$, and sets $\mathbf v=\mathbf 0$.
- **Thermostats** (active under `VelocityVerlet`):
  - **Berendsen**:

```math
\lambda = \sqrt{\max\left(1 + \Delta t \cdot s_{\text{couple}}\left(\frac{v_{\text{target}}^2}{\max(\langle v^2 \rangle, 0.1)} - 1\right),\, 0.01\right)}, \qquad \mathbf{v} \leftarrow \lambda\mathbf{v}
```

  - **Nose–Hoover**:

```math
Q = \max\left(d N \max(T_*, 0.05)\cdot 10,\, 1\right), \qquad \dot{\xi} = \frac{2K - d N T_*}{Q}, \qquad \xi \leftarrow \mathrm{clamp}(\xi + \Delta t\,\dot{\xi}, -10, 10)
```

```math
\mathbf{v} \leftarrow \exp\left(\mathrm{clamp}(-\xi\Delta t, -0.5, 0.5)\right)\mathbf{v}
```

  - **Langevin**: Applies the OU velocity update at the end of each Verlet step.

Pair reactions with an energy barrier compare it with the energy of relative motion. Writing $\mu=(1/m_i+1/m_j)^{-1}$ gives $K_{\rm rel}=\mu\lVert\mathbf v_i-\mathbf v_j\rVert^2/2$. A regression test places a pair of masses 2 and 8 in range with relative speed 2. The pair reacts at barrier 2 and remains unchanged at barrier 4, consistent with $K_{\rm rel}=3.2$. [CPU regression test](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-core/tests/physics_and_yaml.rs#L2179)

### 6. Statistical Mechanics & Structural Analytics

- **Thermodynamics & Virial Pressure** ([thermo.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/thermo.rs)):

```math
K = \frac{1}{2}\sum_{i=1}^N m_i \|\mathbf{v}_i\|^2, \qquad T = \frac{2K}{d N}, \qquad P = \frac{2K + W}{d V}
```

  Here $W$ is the pair and angular virial, with no contribution from wall stress or external fields. The DOF count is $dN$ and includes center-of-mass motion.

- **Maxwell–Boltzmann Speed Distribution** ([velocity.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/velocity.rs)): For species mass $`m_s`$ ($`T_{\text{eff}} = T / m_s`$):

```math
f_{\text{2D}}(v) = \frac{v}{T_{\text{eff}}} \exp\left(-\frac{v^2}{2 T_{\text{eff}}}\right), \qquad f_{\text{3D}}(v) = \sqrt{\frac{2}{\pi}}\frac{v^2}{T_{\text{eff}}^{3/2}} \exp\left(-\frac{v^2}{2 T_{\text{eff}}}\right)
```

- **Radial Distribution Function $`g(r)`$** ([rdf.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/rdf.rs)): Spatial-grid MIC histogram normalized by exact 2D shell $`2\pi r_{\text{mid}}\Delta r`$ or 3D shell $`\frac{4}{3}\pi(r_{\text{hi}}^3 - r_{\text{lo}}^3)`$ (samples up to `8,000` reference centers when $`N \gt 8,000`$). The histogram divides the directed pair count by the reference-center count, bulk number density and shell measure. Under periodic boundaries, use radii at most half the shortest box length for complete shells. Nonperiodic boxes have no edge correction.
- **Mean Squared Displacement & Diffusion** ([msd.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/msd.rs)): Keyed by persistent `orig_id` over unwrapped coordinates:

```math
\mathrm{MSD}(t) = \frac{1}{N}\sum_{i=1}^N \|\mathbf{x}_i^{\text{unwrapped}}(t) - \mathbf{x}_i^{\text{unwrapped}}(t_0)\|^2, \qquad D_{\rm ratio}(t) = \frac{\mathrm{MSD}(t)}{2 d (t - t_0)}
```

- **Orientational Order Parameters** ([order.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/order.rs)): Automatic first-shell cutoff $`r_c = 1.30 \cdot \mathrm{median}(d_{\min})`$:

```math
\psi_m(i) = \left|\frac{1}{N_b(i)}\sum_{j \in \mathcal{N}(i)} e^{i m \theta_{ij}}\right| \;(m \in \{4,6\}), \qquad q_l(i) = \sqrt{\frac{4\pi}{2l+1}\sum_{m=-l}^{l}\left|\frac{1}{N_b(i)}\sum_{j \in \mathcal{N}(i)} Y_{lm}(\hat{\mathbf{r}}_{ij})\right|^2} \;(l \in \{4,6\})
```

- **Correlated samples and drift**. Adjacent samples are repeatedly averaged in pairs. The estimated SEM is the largest among eligible blocking levels, with the independent-sample SEM as a floor. Statistical inefficiency is $`(\mathrm{SEM}/\mathrm{SEM}_{\rm naive})^2`$. The code flags a least-squares drift over three times the heuristic slope error $`\mathrm{SEM}\sqrt{12}/\Delta t_{\rm span}`$. The first 20% of finite samples are discarded by default. [Statistics implementation](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/stats.rs)
- **Heat capacity from fluctuations**. The first estimator follows from differentiating the canonical mean energy with respect to temperature. The second uses the microcanonical Lebowitz–Percus–Verlet kinetic fluctuation relation. Interpret them under the stated ensemble assumptions. Export flags include Berendsen coupling, annealing, minimization, and zero-friction Langevin.

```math
\frac{C_V}{N k_B}\Big|_{NVT} = \frac{\langle \delta E^2 \rangle}{N k_B^2 T^2}, \qquad \frac{C_V}{N k_B}\Big|_{NVE} = \frac{d/2}{1 - \dfrac{2\langle \delta K^2 \rangle}{d N k_B^2 T^2}}
```

- **Diffusion from the MSD slope**: $`D`$` is fitted on the long-time linear part (`$`\mathrm{MSD} = 2dDt`$`, skipping the ballistic start), with `$`R^2`$` and the anomalous exponent `$`\alpha`$` of `$`\mathrm{MSD} \propto t^\alpha`$ (≈ 2 ballistic, 1 diffusive, < 1 caged).
- **Shells, coordination and structure factor**: the first peak and first minimum of $`g(r)`$, the coordination number $`n_c = 4\pi\rho\int_0^{r_{\min}} g(r) r^2\,dr`$ (2D: $`2\pi\rho\int g\,r\,dr`$), and $`S(q)`$ by a Lorch-windowed transform of $`g(r)`$ with its main peak $`q^*`$.

```math
S_{\text{3D}}(q) = 1 + 4\pi\rho\int_0^{R} r^2\,[g(r)-1]\,\frac{\sin qr}{qr}\,w(r)\,dr, \qquad S_{\text{2D}}(q) = 1 + 2\pi\rho\int_0^{R} r\,[g(r)-1]\,J_0(qr)\,w(r)\,dr
```

- **Density profiles**: slab number densities per species along $`x`$, $`y`$ or $`z`$, and a segregation index (0 for a perfect mix, 1 for complete separation) from how far each slab's composition strays from the global one. Global $`\psi_6`$ / $`q_6`$ is also plotted over time, which tracks changes in orientational order during annealing. The JSON fields `density_profile` and `order_history` summarize these measurements. Add `--include-curves` to export the sampled values under `curves`.
- **Universal DBSCAN Clustering** ([clustering.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/clustering.rs)): MIC spatial-grid DBSCAN supporting `species_filter: None` (all species) or specific species, returning cluster IDs ordered descending by size (`0` = largest cluster, `-1` = noise) and cluster size histograms.

---

## Build from Source

### Prerequisites
- **Rust Toolchain**: **Rust 1.95+** (required by `eframe`/`egui 0.38` & `egui_plot 0.39`; built locally with `rustc 1.100.1`), including `rustfmt` and `clippy`.
- **GPU**: Vulkan, DirectX 12, or Metal compatible GPU for `hive-gpu` and the GUI (`hive-core` and `hive-analytics` also run headless on CPU without a GPU).
- **Linux Desktop Dependencies (Ubuntu/Debian)**:
  ```bash
  sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    pkg-config libfontconfig1-dev libwayland-dev libxkbcommon-dev libxkbcommon-x11-0 \
    libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev
  ```

### Compile & Test

```bash
git clone https://github.com/FelixJiashengFu/particle-rust.git
cd particle-rust

# Build optimized release binary
cargo build --locked --release -p hive-app

# Run the full workspace test suite (hive-gpu integration tests need a GPU adapter;
# Mesa's lavapipe works: `sudo apt-get install mesa-vulkan-drivers`)
cargo test --locked --workspace

# GPU-free checks CI runs on Linux, Windows, and macOS: WGSL validation + all hive-gpu CPU unit tests
cargo test -p hive-gpu --test wgsl_validation
cargo test -p hive-gpu --lib

# GPU integration test suite (run in CI on Ubuntu 24.04 with Mesa lavapipe)
cargo test -p hive-gpu --test gpu_parity_and_render --test glass_compositor --test prefix_sum
```

---

## CLI & GUI Usage Guide

### 1. Interactive Scientific Studio GUI

```bash
# Default launch (opens 01_morse_liquids)
./target/release/particle-hive-rs

# Launch directly with a preset or custom YAML
./target/release/particle-hive-rs gui --preset 21_graphene
./target/release/particle-hive-rs path/to/config.yml

# Choose the language for this session. English is the default.
./target/release/particle-hive-rs gui --preset 21_graphene --lang zh
./target/release/particle-hive-rs gui --preset 21_graphene --lang en
./target/release/particle-hive-rs gui --preset 21_graphene --lang uk
./target/release/particle-hive-rs gui --preset 21_graphene --lang fr
./target/release/particle-hive-rs gui --preset 21_graphene --lang de

# Automated headless-style window screenshot & clean exit
./target/release/particle-hive-rs gui --preset 21_graphene --exit-after-frames 20 --screenshot studio.png

# Ignore (and keep) the interface preferences saved by earlier sessions
./target/release/particle-hive-rs gui --fresh

# Start on a theme and a panel arrangement (`particle-hive-rs themes` lists the 30 themes)
./target/release/particle-hive-rs gui --theme rice_paper --layout bottom-drawer
```

**Keyboard Shortcuts & Viewport Controls** (`F1` shows them in the studio):
- `Space` play / pause · `.` step one pass · `R` reset · `Esc` clear the selection or close an overlay.
- `1`–`8` switch tool (`1` Orbit, `2` Inspect, `3` Attract, `4` Repel, `5` Vortex, `6` Heat, `7` Freeze, `8` Spawn), or click it on the glass tool rail.
- `Ctrl/⌘ K` command palette — fuzzy search over presets, tools, colour modes and actions, in the active interface language.
- `F` fit the camera into the space the panels leave free · `A` auto-rotate (turntable) · `G` follow the selected particle · `[` / `]` hide or show the workbench / inspector · `T` light or dark panels.
- `Ctrl/⌘ O` open YAML · `Ctrl/⌘ S` save YAML · `Ctrl/⌘ Shift S` save a screenshot of the whole studio, glass included.
- **Trackpad:** two-finger slide pans, pinch zooms and twist rotates in the screen plane on supported devices. Select Orbit and click-drag to orbit a 3D model.
- **Mouse:** middle-drag or Shift+left-drag pans. Alt/Option+left-drag up or down zooms. Shift+Alt/Option+left-drag sideways rotates in the screen plane. The wheel zooms, or adjusts the radius of an active brush. Right-drag pans, or orbits with a 3D brush.
- **YAML editor:** Clear empties the draft for pasting. Revert restores the active configuration. Apply a valid draft to reload the simulation.
- **Panels** dock to any edge or float: drag the grip on their top edge (double-click it to float or re-dock, right-click for a menu), drag the divider between two panels on one edge, resize from the edge facing the scene, flick one toward an edge to put it away and pull its peek tab to bring it back. The ▦ button holds ready-made arrangements and the tool rail's side. Layout, theme, colours and glass settings are remembered between sessions (`--fresh` ignores them).
- **Themes**: the ◐ button opens *Appearance* — 30 themes on swatch cards, filtered by group, eight accents, light/dark panels, texture and glow strength, a custom three-stop backdrop with any of 13 patterns, and the glass settings.
- **Recording**: the ● button in the dock writes a PNG frame sequence of the scene to a folder you pick; turn it into a video with `ffmpeg -framerate 30 -i frame_%05d.png -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -pix_fmt yuv420p out.mp4`.
- **Drag & Drop**: drop any `.yml` / `.yaml` file onto the window to hot-load it.
- **Language**. The top bar cycles through English, 中文, Українська, Français and Deutsch. Relaunching restores English while keeping your theme and layout.

### 2. Headless CLI Subcommands

```bash
# List all presets in this build
particle-hive-rs presets

# Validate YAML files (including 0ffz/particle-hive scenes, UTF-8 BOM & multilingual comments)
particle-hive-rs validate presets/*.yml custom.yml

# Run headless simulation and export Extended XYZ (OVITO), thermo CSV, summary JSON, and PNG
particle-hive-rs run presets/18_oled_host_guest.yml \
  --steps 1500 --backend gpu --seed 42 \
  --out-xyz oled.xyz --xyz-every 100 \
  --out-csv thermo.csv --out-json summary.json \
  --render-png oled.png --width 1440 --height 900

# Render a high-res PNG with custom coloring mode & colormap
particle-hive-rs render --preset 07_ionic_nacl_crystal \
  --steps 1500 --bonds --color-mode type --colormap inferno \
  --width 1440 --height 900 --out nacl.png

# Same, on the studio's gradient backdrop, or on any theme's backdrop
particle-hive-rs render --preset 07_ionic_nacl_crystal --steps 1500 --backdrop gradient --out nacl_glow.png
particle-hive-rs render --preset 07_ionic_nacl_crystal --steps 1500 --theme starry_sky --out nacl_stars.png

# List the 30 themes
particle-hive-rs themes

# Run GPU vs CPU benchmarks
particle-hive-rs bench --counts 1000,10000,50000,100000 --steps 300 --backend gpu
particle-hive-rs bench --counts 1000,10000 --steps 100 --backend cpu
```

---

## 27 Built-in Presets

| ID | Dim | Default $`N`$ | Physics & Highlights |
| --- | :---: | ---: | --- |
| `01_morse_liquids` | 2D | 2,048 | Ligand–monomer Morse liquid mixing with `!param` sliders & dynamic bonds |
| `05_tersoff_covalent` | 2D | 800 | Bond-order simplified Tersoff covalent network with live $`\beta, n, A, B`$ sliders |
| `06_stillinger_weber_3d` | 3D | 512 | True 3-body angular Stillinger–Weber 3D tetrahedral network assembly |
| `07_ionic_nacl_crystal` | 3D | 512 | Charged Na⁺/Cl⁻ screened Yukawa + WCA ionic crystal self-assembly |
| `08_gravity_sedimentation` | 2D | 1,500 | Heavy & light Morse species stratifying under gravity inside soft walls (`BAOAB`) |
| `09_catalytic_reaction` | 2D | 900 | Proximity catalytic reaction `A + C → B + C` alongside `B → A` regeneration |
| `10_benchmark_100k` | 2D | 100,000 | 100,000-particle argon Morse liquid benchmark for GPU spatial-hash throughput |
| [11_ionic_film](presets/11_ionic_film.yml) | 2D | 288 | An ionic film forms chains and square domains during cooling. |
| [12_silicon_cycle](presets/12_silicon_cycle.yml) | 3D | 512 | Heat and quench a Stillinger–Weber network to compare local tetrahedral order. |
| [13_colloid_demixing](presets/13_colloid_demixing.yml) | 2D | 512 | Track demixing and local sixfold order in a two-species colloid. |
| [14_argon_film](presets/14_argon_film.yml) | 2D | 1,024 | Compare near-neighbor counts as an argon-like film cools and reheats. |
| [15_electrolyte_dilute](presets/15_electrolyte_dilute.yml) | 3D | 512 | Measure anion and solvent neighbors around cations at the lower salt fraction. |
| [16_electrolyte_concentrated](presets/16_electrolyte_concentrated.yml) | 3D | 512 | Repeat the electrolyte experiment at higher salt fraction in the same box and thermal bath. |
| [17_dynamic_ion_traps](presets/17_dynamic_ion_traps.yml) | 2D | 96 | Vary binding strength and compare tracer contacts with mobile sites and finite-lag displacement. |
| [18_oled_host_guest](presets/18_oled_host_guest.yml) | 3D | 216 | Tune host–guest affinity and inspect the neighbors of the 16 guest beads. |
| [19_oled_bilayer_interface](presets/19_oled_bilayer_interface.yml) | 3D | 240 | Prepare an interface between 120 HTL and 120 ETL beads using opposite forces along y. |
| [20_oled_emitter_aggregation](presets/20_oled_emitter_aggregation.yml) | 2D | 256 | Vary emitter–emitter attraction at a fixed 25% emitter number fraction. |
| [21_graphene](presets/21_graphene.yml) | 2D | 392 | Vary the angular penalty in a three-coordinated honeycomb sheet. |
| [22_mos2](presets/22_mos2.yml) | 3D | 300 | Rotate the S–Mo–S slab to see the two sulfur planes around Mo. |
| [23_cspbbr3](presets/23_cspbbr3.yml) | 3D | 320 | Adjust the Cs–Br stiffness in a cubic framework of PbBr₆ octahedra. |
| [24_cantor_alloy](presets/24_cantor_alloy.yml) | 3D | 500 | Compare Cr–Ni distances in a seeded, equiatomic FCC mixture. |
| [25_cof_pores](presets/25_cof_pores.yml) | 2D | 256 | Vary guest affinity for the linkers in a flexible square net. |
| [26_kagome](presets/26_kagome.yml) | 2D | 300 | Track fluctuations in the edges of corner-sharing triangles. |
| [27_hbn_sheet](presets/27_hbn_sheet.yml) | 2D | 336 | Tune B–N stiffness in a two-species honeycomb. |
| [28_diamond](presets/28_diamond.yml) | 3D | 512 | Measure tetrahedral carbon angles and track departures from fourfold coordination. |
| [29_fluorite](presets/29_fluorite.yml) | 3D | 324 | Compare the eight Ca–F and four F–Ca neighbors. |
| [30_nial_b2](presets/30_nial_b2.yml) | 3D | 432 | Compare the reciprocal section of Ni with the equal-weight projection of both sublattices. |

---

## YAML Configuration Guide (`!param`, Annealing, Reactions & Bonds)

`particle-hive-rs` natively supports the following `0ffz/particle-hive` YAML conventions (both `interactions -> force -> pair` and `interactions -> pair -> force` layouts, `coulomb` aliases, and hex colors) alongside extended multi-stage annealing, pair reactions, and bond rules:

```yaml
name: "Custom Reactive Crystal"
simulation:
  count: 512
  minGridSize: 10.0
  dT: 0.0025
  conversionRate: 50
  maxVelocity: 10.0
  maxForce: 5000.0
  targetVelocity: !param;min=0.5;max=14.0 4.2   # Generates a live UI slider
  targetVelocityStrength: 3.0
  threeDimensions: false
  boundary: periodic         # periodic | softWall | reflect
  integrator: velocityVerlet # velocityVerlet | langevin | minimize
  thermostat: berendsen      # none | berendsen | langevin | noseHoover
  size: { width: 80, height: 80, depth: 80 }

particles:
  A: { color: "ff4444", radius: 1.3, distribution: 1, mass: 1.0, charge: 1.0 }
  B:
    color: "4499ff"
    radius: 1.3
    distribution: 1
    convertTo: { type: A, chance: 0.01 }

interactions:
  morse:
    A-B: { De: !param;min=1.0;max=30.0 10.0, a: 8.0, re: 2.65 }
  gravity:
    global: { fx: 0.0, fy: -0.05, fz: 0.0 }

annealing:
  - name: "Cool to Ordered Phase"
    duration_steps: 650
    start_target_v2: 8.0
    end_target_v2: 2.6
    strength: 3.5

reactions:
  - reactants: ["A", "A"]
    products: ["A", "B"]
    cutoff: 3.2
    probability: 0.5
    energy_barrier: 0.0

bond_rules:
  - pair: "A-B"
    cutoff: 3.05
    style: solid             # solid | dashed | glow
    color: "#94a3b8"
    radius: 0.22
```

---

## What changed in v0.3.0

**Liquid glass interface.** `hive-gpu` gains a `GlassCompositor` (`glass.rs`, `shaders/glass.wgsl`, `shaders/glass_downsample.wgsl`): the scene is copied into an 8-level mip chain, and every glass surface of a frame — up to 32 rounded rectangles — is drawn as one instanced quad inside the `egui_wgpu` paint callback, under every egui layer. Shading follows Liquid Glass UI's `engine.ts`: rounded-box SDF, bevel height field and normal, rim bend with RGB split, centre magnify, 32-tap golden-angle frost, top reflection, three inner shading bands, studio rim light and fresnel, warm caustic, rim line, rim mirror of the surroundings, two-layer drop shadow, and the white light of a press. egui keeps drawing all text and controls on top, crisp. The springs are the kit's (`slide` ω 14 ζ 0.75, `hoverX` ω 17 ζ 0.42).

**New features.** Command palette (`Ctrl/⌘ K`) · keyboard shortcut sheet (`F1`) · glass toasts replace the status pill · lens tabs and a glass tool rail with a brush popover · particle inspector card with *Follow* · camera turntable (`A`), follow-the-particle (`G`) and gliding camera presets framed into the free space · live colour legend (species list for *Type*, real data range otherwise) and a *Lock the color range* option · gradient scene backdrop with editable colours (also `render --backdrop gradient`) · PNG frame-sequence recording · NVE energy-drift readout in the status bar · resizable side cards · interface preferences saved between sessions (`--fresh` to ignore) · glass settings: frost, tint, refraction, rim mirror, frost taps, *Reduce transparency*, *Reduce motion* · `Ctrl/⌘ O`, `Ctrl/⌘ S`, `Ctrl/⌘ Shift S`, `F`, `[`, `]` shortcuts.

**Themes, docking and statistics.** `hive-gpu`'s backdrop pass draws `SceneBackground::Styled`: a three-stop gradient, a glow and one of 13 procedural patterns (grid, linen, paper grain, marble, wood, terrazzo, charcoal, stars, candlelight, rain, mist, sunset, blank space), dithered. `hive-app` adds 30 themes (`ui/themes.rs`) with light and dark palettes that every widget reads at run time, glass materials tinted to match, the Appearance tab (`ui/appearance_tab.rs`), the docking geometry and its chrome (`ui/panels.rs`: dock to four edges or float, shared edges with a divider, edge resizing, drop previews, flick-to-hide, peek tabs, layout presets) and camera reframing between free regions (`Camera3D::reframe_region`). `hive-analytics` gains `stats.rs`: blocked standard errors, drift tests, heat capacity, MSD fit and exponent, `g(r)` shells and coordination, `S(q)`, density profiles with a segregation index. The Analytics tab gets a statistics card (copyable as a Markdown table), fit lines and shell markers, `S(q)`, density profiles, $`\psi_6`$/$`q_6`$ over time and quick-jump chips. CLI: `gui --theme / --layout`, `render --theme`, `themes`.

**Fixes.**
- *The Linux package needed glibc 2.43* (it was built on the newest runner), so it would not start on Ubuntu 24.04 LTS and most current distributions; it is now built on Ubuntu 24.04 (glibc ≥ 2.39) and the release workflow checks the requirement.
- *`--fresh` was not fresh:* eframe restored egui's own saved memory (scroll offsets, popups) even with `--fresh`, and automated runs overwrote it; fresh and automated sessions now neither load nor save it.
- *Exported scene PNGs and recordings were off-centre:* the camera is framed into the space the panels leave free, which a picture without panels does not have; exports now re-centre the view.
- *Start-up transients still flattened the thermo plot* on short histories (more than 2 % of the samples); the robust axis now ignores the first quarter of the samples when they are far outside the rest.
- *GPU readback failures panicked* (e.g. after a lost device); they are now logged, and growing the particle buffer for a spawn is skipped instead of losing every particle.
- *Initial overlaps:* the initializer rejected overlaps using only the new particle's radius, so a small particle could spawn inside a large one placed before it; it now uses the larger of the two radii (regression test `hive-core/tests/init_overlap.rs`). Same seeds therefore give different starting configurations than v0.2.
- *Per-frame GPU stalls:* selecting a particle made the renderer read the whole particle buffer back every frame to draw the selection ring; the halo is now drawn by the sphere shader on the GPU, trail snapshots are re-read only when the step changes, and the inspector polls at 20 Hz instead of every frame.
- *Thermo plot ruined by the first sample:* overlapping particles in a random starting configuration can produce a large potential-energy spike, flattening every later point; the plot now ignores such start-up spikes (toggleable).
- *Inspector order parameter:* it was looked up by snapshot index in metrics computed on an older snapshot, which is wrong once particles are spawned; it is now looked up by `orig_id`.
- *Colour legend:* it always read `min (0.0) / max (1.0)`; it now shows the live range (or the species for *Type*).
- *Reset:* the velocity histogram and order parameters are refreshed on reset, so a paused reset no longer shows stale distributions.
- *Space key:* no longer toggles twice when a button has keyboard focus.
- CI also runs GPU-free shader validation (naga) and glass/camera unit tests.

---

## License & Acknowledgment

- OpenAI Codex contributed Ukrainian localization, bundled Chinese typography, simulation fixes and the bilingual user guide for v0.4.0. [Contribution in PR #64](https://github.com/FelixJiashengFu/particle-rust/pull/64)
- Licensed under the **MIT License** — see [LICENSE](LICENSE) (Copyright © 2026 FelixJiashengFu).
- The liquid glass shading is ported from [Liquid Glass UI](https://github.com/bilalgursen/liquid-glass) by Bilal Abdullah Gürşen (MIT; [docs](https://liquidglass.onemorethink.dev/docs)) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Inspired by [0ffz/particle-hive](https://github.com/0ffz/particle-hive), whose pioneering YAML-driven force-field sandbox design made this Rust + `wgpu` + `egui` implementation possible with support for both documented YAML interaction layouts.

## Molecular conformers and contact mixing

**Particle HIVE is now Particle/Dance.** The simulator, materials lab, trajectory formats and research tools remain available. Release archives include `particle-dance` alongside `particle-hive-rs` and retain support for `HIVE_BIN` and saved preferences.

Open **Presets → ZAO Workbench · Molecules** to rotate the offline aspirin example. Start [ZAO Workbench](https://github.com/FelixJiashengFu/zao-workbench) locally to generate RDKit conformers from SMILES, compare relative energies and export XYZ and SDF. Optional 2048-dimensional ZAO embeddings need separate model access and weights. Molecular coordinates use angstroms. The simulator keeps its reduced units.

![Aspirin conformers in the Particle/Dance molecular workbench](docs/assets/zao-en.webp)

Compare contact enrichment and same-species domains in **Analytics → Material morphology**. Try an interactive offline report from the bundled trajectory. [User guide](docs/USER-GUIDE.en.md) · [Release notes](docs/release-notes/v0.12.1.md)

```sh
./particle-dance gui --zao
./particle-dance trajectory mixing docs/phase-gallery/frames/colloid-demixing.xyz.gz \
  --cutoff 3.6 --format html --out mixing.html
```

## Materials lab

Open **Materials lab** in Presets, or press **⌘ L / Ctrl L**. Build a supercell, remove sites, measure distances and angles, and compare real and reciprocal space. The catalog has **27 presets**, including **10 advanced materials** numbered **21–30**.

![Structure probe for a boron nitride monolayer](docs/lab/en-27-lab-rice_paper.webp)

Remove ten S sites from a doubled MoS₂ sheet and find the 27 off-target Mo centers in the supplied example. [Reproduce the experiment](docs/MATERIALS-LAB.md) · [Materials gallery](docs/advanced-materials/README.md) · [Release notes](docs/release-notes/v0.12.1.md)

```sh
./particle-hive-rs gui --lab --preset 21
./particle-hive-rs lab --preset 21 --values 4,28,65 --seeds 17,42,73 --out graphene-lab
```

Open `graphene-lab/index.html` for an offline comparison. Each study also includes editable YAML, frame and site CSVs, reciprocal modes and a complete JSON record. These reduced-unit models use illustrative parameters. The native lab runs without Python.
