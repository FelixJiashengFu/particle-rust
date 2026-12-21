# Screening hydrogen adsorption sites for HER

Which adsorption sites have a hydrogen binding free energy close to zero? Which of those choices survive uncertainty in the supplied energies? This screen uses **one additional adsorbed H atom** and a computational hydrogen electrode at **0 V vs RHE**. It takes energies from external calculations. No density functional theory (DFT) calculation is launched.

## Run the synthetic example

```sh
python tools/energy.py her tools/examples/energy/her.csv --out results/her
```

The [example table](../tools/examples/energy/her.csv) uses **synthetic numbers** for two hypothetical surfaces. On surface A, the top site has ΔG = −0.03 ± 0.05 eV, while the bridge site has +0.06 ± 0.04 eV. The top site is nominally closer to zero, yet either site could be closer under the proposed bounds. On surface B the bridge site remains closest throughout its stated range. This tests the screening logic without identifying a real catalyst.

## Prepare one comparison

Use a single consistent method, temperature and gas reference per file. Record the functional, pseudopotentials, spin state, convergence checks, supercell, coverage, pressure, solvent model, temperature and correction sources alongside the calculations. Include all ten columns in the CSV. All energies use **eV**, with corrections for the reaction as written below.

| Field | Required value |
| --- | --- |
| `condition` | One surface and fixed clean slab reference. Assign different conditions to different slabs. |
| `site_id` | Unique site within the condition, checked after relaxation. |
| `reference_id` | Shared identifier linking every row to the same calculation protocol. |
| `slab_ev` | Total electronic energy of the reference slab, constant per condition. |
| `slab_h_ev` | Total electronic energy of the corresponding slab with one additional H. |
| `h2_ev` | Total electronic energy of **one whole isolated H₂ molecule**, constant throughout the file. |
| `delta_zpe_ev` | Reaction zero-point energy change, including the half-molecule reference. |
| `t_delta_s_ev` | Signed TΔS for adsorption. A negative entropy change raises the adsorption free energy. |
| `other_ev` | Explicit additive free-energy correction, e.g. a consistent solvation difference. Enter 0 if omitted by design. |
| `uncertainty_ev` | Nonnegative absolute sensitivity bound on the **final** ΔG per site. Choose it from convergence or model comparisons and document its origin. |

The analyzer checks reference labels and energies. It cannot verify physical consistency from a CSV alone. Avoid mixing energies from unrelated methods, inputting totals already corrected for the same thermal terms, or treating reduced-unit molecular dynamics outputs as eV. No correction is supplied automatically.

## Model and sign convention

For the ideal computational hydrogen electrode at 0 V vs RHE, a proton and electron have a combined chemical potential equal to half that of molecular hydrogen at the chosen reference. See the [computational hydrogen electrode convention](https://www.rsc.org/suppdata/d2/cy/d2cy00389a/d2cy00389a1.pdf#page=5) and [adsorption energy expression](https://www.nature.com/articles/s41524-024-01244-3).

```text
* + ½ H₂(g) → H*
ΔE = E(slab + H) − E(slab) − ½ E(H₂)
ΔG = ΔE + ΔZPE − TΔS + other
```

For bound `u`, the interval is `[ΔG − u, ΔG + u]`. A fully negative interval gives favorable adsorption relative to the reference. A fully positive interval gives unfavorable adsorption. `spans_zero` includes intervals that touch zero. A zero bound fixes the input value for this sensitivity check and triggers a warning.

## Read the site comparison

The screen compares distances from thermoneutrality **within each condition**. Exact decimal inputs are used to resolve ties before export. The closest nominal site is reported as `closest_site_id` when unique and left empty in an exact tie. `nominal_ties` counts sites at the minimum nominal distance.

Each possible distance lies in `[max(0, |ΔG| − u), |ΔG| + u]`. A site marked `plausible_closest` can tie or beat every rival when its lower distance bound is at most the smallest upper distance bound in that condition. This treats the bounds as independently variable. Shared systematic errors may make some combinations inaccessible. These intervals are sensitivity scenarios with no probability or confidence level attached.

Hydrogen binding is a [thermodynamic descriptor with known kinetic and interfacial limitations](https://pubs.rsc.org/en/content/articlehtml/2019/sc/c9sc03831k). Proximity to zero alone cannot determine the hydrogen evolution reaction rate, exchange current, overpotential, stability or device performance. Use [charge and measured gas data](energy-hydrogen.md) to analyze hydrogen recovery and energy use.
