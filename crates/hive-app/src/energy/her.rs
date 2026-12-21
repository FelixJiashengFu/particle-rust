//! Single-H adsorption at 0 V vs RHE. See docs/energy-her.md.

use std::collections::{HashMap, HashSet};

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::{Row, Settings};

const ENERGIES: [&str; 7] = [
    "slab_ev",
    "slab_h_ev",
    "h2_ev",
    "delta_zpe_ev",
    "t_delta_s_ev",
    "other_ev",
    "uncertainty_ev",
];

const RANGE_ERROR: &str =
    "HER energies exceed the native decimal range. Use a consistent precision or the Python CLI.";

// The same decimal grid is used throughout a comparison. This preserves exact
// cancellation after subtracting large slab energies, including for tied ranks.
#[derive(Default, Clone, Copy)]
struct Decimal {
    significand: i128,
    exponent: i32,
}

impl Decimal {
    fn read(text: &str) -> Result<Self> {
        let approx = text.parse::<f64>().context("expected a number")?;
        ensure!(approx.is_finite(), "expected a finite representable number");
        let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
        let (mantissa, exp) = unsigned.split_once(['e', 'E']).unwrap_or((unsigned, "0"));
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits = format!("{whole}{fraction}");
        let nonzero = digits.trim_start_matches('0');
        if nonzero.is_empty() {
            return Ok(Self::default());
        }
        ensure!(approx != 0., "energy underflow. Check eV units.");
        let trimmed = nonzero.trim_end_matches('0');
        let significand = trimmed.parse::<i128>().context(RANGE_ERROR)?;
        let zeros = i32::try_from(nonzero.len() - trimmed.len())?;
        let exponent = exp
            .parse::<i32>()?
            .checked_sub(i32::try_from(fraction.len())?)
            .and_then(|e| e.checked_add(zeros))
            .context(RANGE_ERROR)?;
        Ok(Self {
            significand: if approx.is_sign_negative() {
                -significand
            } else {
                significand
            },
            exponent,
        })
    }

    fn scaled(self, exponent: i32) -> Result<i128> {
        if self.significand == 0 {
            return Ok(0);
        }
        let places = u32::try_from(self.exponent - exponent)?;
        let value = 10_i128
            .checked_pow(places)
            .and_then(|factor| self.significand.checked_mul(factor))
            .context(RANGE_ERROR)?;
        // Every descriptor is a signed sum of at most seven input energies.
        ensure!(value.unsigned_abs() <= i128::MAX as u128 / 8, RANGE_ERROR);
        Ok(value)
    }
}

fn parse(rows: &[Row]) -> Result<(Vec<[Decimal; 7]>, i32)> {
    let mut scale = None;
    let mut inputs = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let mut energies = [Decimal::default(); 7];
        for (idx, key) in ENERGIES.iter().enumerate() {
            let text = row.get(*key).map_or("", String::as_str);
            let decimal =
                Decimal::read(text).map_err(|e| anyhow::anyhow!("row {}: {key}: {e}", i + 2))?;
            if decimal.significand != 0 {
                scale = Some(scale.map_or(decimal.exponent, |x: i32| x.min(decimal.exponent)));
            }
            energies[idx] = decimal;
        }
        inputs.push(energies);
    }
    // A spare digit lets us halve even an odd H2 coefficient exactly.
    Ok((inputs, scale.unwrap_or(0) - 1))
}

fn ev(coefficient: i128, exponent: i32) -> Result<f64> {
    if coefficient == 0 {
        return Ok(0.);
    }
    let number = format!("{coefficient}e{exponent}").parse::<f64>()?;
    ensure!(
        number.is_finite() && number != 0.,
        "HER result out of range. Check eV units."
    );
    Ok(number)
}

struct Site {
    distance: i128,
    minimum: i128,
    maximum: i128,
    result: Value,
}

fn site(row: &Row, energies: [i128; 7], scale: i32) -> Result<Site> {
    let [slab, adsorbed, hydrogen, zpe, ts, other, uncertainty] = energies;
    let delta_e = adsorbed - slab - hydrogen / 2;
    let delta_g = delta_e + zpe - ts + other;
    let lower = delta_g - uncertainty;
    let upper = delta_g + uncertainty;
    let distance = delta_g.abs();
    let minimum = (distance - uncertainty).max(0);
    let maximum = distance + uncertainty;
    let binding = if upper < 0 {
        "favorable"
    } else if lower > 0 {
        "unfavorable"
    } else {
        "spans_zero"
    };
    let mut result = json!({
        "condition": row["condition"],
        "site_id": row["site_id"],
        "reference_id": row["reference_id"],
        "binding": binding,
    });
    let descriptors = [
        ("delta_e_ev", delta_e),
        ("delta_g_ev", delta_g),
        ("abs_delta_g_ev", distance),
        ("min_abs_delta_g_ev", minimum),
        ("max_abs_delta_g_ev", maximum),
        ("lower_ev", lower),
        ("upper_ev", upper),
    ];
    for (key, value) in ENERGIES.into_iter().zip(energies).chain(descriptors) {
        result[key] = json!(ev(value, scale)?);
    }
    Ok(Site {
        distance,
        minimum,
        maximum,
        result,
    })
}

fn summarize(name: &str, indices: &[usize], sites: &mut [Site], scale: i32) -> Result<Value> {
    let mut best = i128::MAX;
    let mut ceiling = i128::MAX;
    for &i in indices {
        best = best.min(sites[i].distance);
        ceiling = ceiling.min(sites[i].maximum);
    }
    let mut nominal_ties = 0;
    let mut closest = None;
    let mut plausible_sites = 0;
    let mut spans_zero_sites = 0;
    for &i in indices {
        let site = &mut sites[i];
        if site.distance == best {
            nominal_ties += 1;
            closest = Some(i);
        }
        // Within independent bounds, a site may beat or tie every rival.
        let possible = site.minimum <= ceiling;
        site.result["plausible_closest"] = json!(possible);
        plausible_sites += usize::from(possible);
        spans_zero_sites += usize::from(site.minimum == 0);
    }
    let id = closest
        .filter(|_| nominal_ties == 1)
        .map(|i| &sites[i].result["site_id"]);
    Ok(json!({
        "condition": name,
        "sites": indices.len(),
        "closest_site_id": id,
        "closest_abs_delta_g_ev": ev(best,scale)?,
        "nominal_ties": nominal_ties,
        "plausible_sites": plausible_sites,
        "spans_zero_sites": spans_zero_sites,
    }))
}

pub(super) fn analyze(rows: &[Row], _settings: &Settings) -> Result<Value> {
    ensure!(!rows.is_empty(), "expected at least one HER site");
    let (inputs, scale) = parse(rows)?;
    let mut seen = HashSet::new();
    let mut first = None;
    let mut slabs = HashMap::new();
    let mut groups = HashMap::new();
    let mut order = Vec::new();
    let mut sites = Vec::with_capacity(rows.len());
    let mut zero_bound = false;
    for (i, (row, decimals)) in rows.iter().zip(inputs).enumerate() {
        let [name, id, reference] =
            ["condition", "site_id", "reference_id"].map(|k| row.get(k).map_or("", String::as_str));
        ensure!(
            !name.is_empty() && !id.is_empty() && !reference.is_empty(),
            "row {}: condition, site_id and reference_id must be nonempty",
            i + 2
        );
        ensure!(seen.insert((name, id)), "{name}/{id}: duplicate site_id");
        let mut energies = [0; 7];
        for (v, d) in energies.iter_mut().zip(decimals) {
            *v = d.scaled(scale)?;
        }
        let [slab, _, gas, _, _, _, bound] = energies;
        ensure!(
            bound >= 0,
            "row {}: uncertainty_ev must be nonnegative",
            i + 2
        );
        zero_bound |= bound == 0;
        let standard = (reference, gas);
        ensure!(
            *first.get_or_insert(standard) == standard,
            "{name}/{id}: all sites must share reference_id and h2_ev"
        );
        ensure!(
            *slabs.entry(name).or_insert(slab) == slab,
            "{name}: all sites on one surface must share slab_ev"
        );
        groups
            .entry(name)
            .or_insert_with(|| {
                order.push(name);
                Vec::new()
            })
            .push(i);
        sites.push(site(row, energies, scale)?);
    }
    let mut conditions = Vec::new();
    let mut warnings = Vec::new();
    if zero_bound {
        warnings.push(
            "A zero sensitivity bound holds the site's descriptor fixed. Accuracy is unknown."
                .to_owned(),
        );
    }
    for name in order {
        let group = summarize(name, &groups[name], &mut sites, scale)?;
        if group["plausible_sites"].as_u64().is_some_and(|n| n > 1) {
            warnings.push(format!(
                "{name}: multiple sites can be closest to zero within the bounds."
            ));
        }
        conditions.push(group);
    }
    let mut result = json!({"conditions":conditions,"warnings":warnings});
    result["sites"] = Value::Array(sites.into_iter().map(|s| s.result).collect());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: &str, energy: &str) -> Row {
        [
            ("condition", "A"),
            ("site_id", id),
            ("reference_id", "DFT"),
            ("slab_ev", "-100.00"),
            ("slab_h_ev", energy),
            ("h2_ev", "-6.0"),
            ("delta_zpe_ev", "0.04"),
            ("t_delta_s_ev", "-0.2"),
            ("other_ev", "0.01"),
            ("uncertainty_ev", "0.02"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect()
    }

    #[test]
    fn exact_subtraction_and_signed_entropy() {
        let mut row = sample("top", "-12345682.15");
        row.insert("slab_ev".into(), "-1.23456789E+7".into());
        let data = analyze(&[row], &Settings::default()).unwrap();
        let site = &data["sites"][0];
        assert_eq!(site["delta_e_ev"], -0.25);
        assert_eq!(site["delta_g_ev"], 0.);
        assert_eq!(site["max_abs_delta_g_ev"], 0.02);
        assert_eq!(site["binding"], "spans_zero");
    }

    #[test]
    fn exact_ties_and_touching_bounds() {
        let data = analyze(
            &[
                sample("a", "-103.30"),
                sample("b", "-103.20"),
                sample("c", "-103.16"),
                sample("d", "-103.15999"),
            ],
            &Settings::default(),
        )
        .unwrap();
        let group = &data["conditions"][0];
        assert!(group["closest_site_id"].is_null());
        assert_eq!(group["nominal_ties"], 2);
        assert_eq!(group["plausible_sites"], 3);
        assert_eq!(data["sites"][2]["plausible_closest"], true);
        assert_eq!(data["sites"][3]["plausible_closest"], false);
        assert_eq!(data["sites"][0]["binding"], "favorable");
        assert_eq!(data["sites"][1]["binding"], "unfavorable");
    }

    #[test]
    fn reject_duplicates_inconsistent_references_and_invalid_energies() {
        for (field, bad) in [
            ("site_id", "a"),
            ("reference_id", "other"),
            ("slab_ev", "-101"),
            ("h2_ev", "-6.01"),
            ("other_ev", "NaN"),
            ("delta_zpe_ev", "1e-500"),
            ("uncertainty_ev", "-0.01"),
            ("t_delta_s_ev", ""),
            ("other_ev", "1e80"),
        ] {
            let mut row = sample("b", "-103.2");
            row.insert(field.into(), bad.into());
            assert!(
                analyze(&[sample("a", "-103.3"), row], &Settings::default()).is_err(),
                "{field}"
            );
        }
    }
}
