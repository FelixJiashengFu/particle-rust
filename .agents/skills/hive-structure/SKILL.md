---
name: hive-structure
description: Analyze Particle/Dance trajectories for scattering, local and global bond order, and phase evidence. Use for 周期轨迹、结构因子、相变、晶化、GSD and comparisons across length scales.
---

From the project root, inspect the frame headers, stable IDs, dimensions, species, time spacing and thermal schedule before comparing HIVE XYZ or XYZ.gz files. Select a fixed-condition step window. For example, to reproduce the supplied colloid gallery across its three stages for descriptive comparison, run

```sh
"$HIVE_BIN" trajectory structure-factor docs/phase-gallery/frames/colloid-demixing.xyz.gz --k-max 2 --per-mode
python tools/local_order.py docs/phase-gallery/frames/colloid-demixing.xyz.gz --cutoff 3.6
```

- Use docs/SCATTERING.md to choose the radial range from 2π divided by the target scale. Inspect per-mode anisotropy, mode counts, box-length sensitivity and the k≠0 convention. Use aligned windows for order and scattering. Compare single-species and total spectra only with their different denominators stated. A number-density S(k) needs further modeling to compare with experimental intensity.
- In docs/LOCAL-ORDER.md check whether neighbors are restricted to a species. Report the fraction meeting the minimum neighbor count. In 2D compare mean absolute ψ₆ to the magnitude of its complex mean. In 3D compare mean q₄/q₆ with global Q₄/Q₆. High local order with small global order can occur in differently oriented domains. Missing values remain missing. Use a new `--gsd` file to inspect per-particle fields by hive_id.
- If using MCP, inspect `order_summary` for post-equilibration bond-order means, SEM, R̂ and `qualified_fraction` ranges, check `sk_start_step` / `sk_window_mode` in `list_studies` or `sampling_diagnostics`, and request every page of `order_curve` and `structure_factor`. Pair each profile with its actual seed, cutoff and window. New bundles compute `S(k)` from `sk_start_step` (automatically excluding burn-in, or honoring `--start-step`); for legacy bundles without `sk_start_step` or for an alternative late window, recalculate `S(k)` from the trajectory with `--start-step`.
- Before inferring phase behavior compare independent seeds, several box sizes, cooling and reheating histories, and another observable. Report the observed range when no boundary is resolved. Keep raw input and command lines.
