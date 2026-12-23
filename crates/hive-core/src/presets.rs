use crate::SimulationConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabMetricDefault {
    Coordination,
    Distance,
    DistanceSd,
    AngleRms,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabProbeDefaults {
    pub center: &'static str,
    pub neighbor: &'static str,
    pub cutoff: f32,
    pub target: Option<u32>,
    pub angle_deg: Option<f64>,
    pub three_dimensions: Option<bool>,
    pub metric: LabMetricDefault,
}

/// Ideal tetrahedral angle `acos(-1/3)` in degrees.
const TETRAHEDRAL_ANGLE_DEG: f64 = 109.471_220_634_490_69;

pub struct PresetInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub summary: &'static str,
    pub yaml: &'static str,
    pub lab_defaults: Option<LabProbeDefaults>,
}

static PRESETS: &[PresetInfo] = &[
    PresetInfo {
        id: "01_morse_liquids",
        name: "01 · Morse Liquids (2D)",
        summary: "Ligand-monomer 2D Morse liquid mixing with live parameter sliders",
        yaml: include_str!("../../../presets/01_morse_liquids.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "05_tersoff_covalent",
        name: "05 · Tersoff Covalent Network (2D)",
        summary: "Bond-order simplified Tersoff network with tunable coordination parameters",
        yaml: include_str!("../../../presets/05_tersoff_covalent.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "06_stillinger_weber_3d",
        name: "06 · Stillinger-Weber Tetrahedral (3D)",
        summary: "True 3-body angular Stillinger-Weber 3D tetrahedral network",
        yaml: include_str!("../../../presets/06_stillinger_weber_3d.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "07_ionic_nacl_crystal",
        name: "07 · Ionic NaCl Crystal (3D)",
        summary: "Charged Na+/Cl- screened Yukawa + WCA cubic ionic crystal self-assembly",
        yaml: include_str!("../../../presets/07_ionic_nacl_crystal.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "08_gravity_sedimentation",
        name: "08 · Gravity Sedimentation (2D)",
        summary: "Heavy and light Morse species separating under downward gravity",
        yaml: include_str!("../../../presets/08_gravity_sedimentation.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "09_catalytic_reaction",
        name: "09 · Catalytic Reaction (2D)",
        summary: "Proximity pair reaction A + C -> B + C alongside spontaneous decay",
        yaml: include_str!("../../../presets/09_catalytic_reaction.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "10_benchmark_100k",
        name: "10 · 100K GPU Benchmark (2D)",
        summary: "100,000-particle argon Morse benchmark for GPU spatial-hash throughput",
        yaml: include_str!("../../../presets/10_benchmark_100k.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "11_ionic_film",
        name: "11 · Ionic Film: Local Square Order (2D)",
        summary: "Cool a screened Yukawa/WCA ionic film and inspect aggregation and local square coordination",
        yaml: include_str!("../../../presets/11_ionic_film.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "12_silicon_cycle",
        name: "12 · Silicon: Thermal Cycle (3D)",
        summary: "Heat and quench a Stillinger-Weber silicon-like network to compare tetrahedral order",
        yaml: include_str!("../../../presets/12_silicon_cycle.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "13_colloid_demixing",
        name: "13 · Binary Colloid Demixing (2D)",
        summary: "Like-species Morse attraction and unlike WCA repulsion grow locally hexagonal domains",
        yaml: include_str!("../../../presets/13_colloid_demixing.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "14_argon_film",
        name: "14 · Argon Film: Cool and Reheat (2D)",
        summary: "Cool and reheat a reduced-unit Lennard-Jones film to compare aggregation and redispersion",
        yaml: include_str!("../../../presets/14_argon_film.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "15_electrolyte_dilute",
        name: "15 · Model Electrolyte: Dilute Salt (3D)",
        summary: "Dilute Li-like salt with explicit neutral solvent beads, screened ions and ion-solvent attraction",
        yaml: include_str!("../../../presets/15_electrolyte_dilute.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Cation",
            neighbor: "Anion",
            cutoff: 1.65,
            target: None,
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::Coordination,
        }),
    },
    PresetInfo {
        id: "16_electrolyte_concentrated",
        name: "16 · Model Electrolyte: Concentrated Salt (3D)",
        summary: "Concentrated Li-like salt at matched temperature and density for association and solvation comparisons",
        yaml: include_str!("../../../presets/16_electrolyte_concentrated.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Cation",
            neighbor: "Anion",
            cutoff: 1.65,
            target: None,
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::Coordination,
        }),
    },
    PresetInfo {
        id: "17_dynamic_ion_traps",
        name: "17 · Ion Trapping at Mobile Binding Sites (2D)",
        summary: "Vary mobile-site affinity and compare Li-like tracer contacts and finite-lag displacement",
        yaml: include_str!("../../../presets/17_dynamic_ion_traps.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Li",
            neighbor: "Site",
            cutoff: 2.6,
            target: None,
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::Coordination,
        }),
    },
    PresetInfo {
        id: "18_oled_host_guest",
        name: "18 · OLED Host–Guest Dispersion (3D)",
        summary: "Compare guest dispersion and host–guest coordination as the host–guest attraction changes",
        yaml: include_str!("../../../presets/18_oled_host_guest.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "19_oled_bilayer_interface",
        name: "19 · OLED Transport-Layer Interface (3D)",
        summary: "Track formation of a transport-layer interface under opposing preparation forces along y",
        yaml: include_str!("../../../presets/19_oled_bilayer_interface.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "20_oled_emitter_aggregation",
        name: "20 · OLED Emitter Aggregation (2D)",
        summary: "Vary emitter–emitter attraction in a host film and compare emitter contacts and clusters",
        yaml: include_str!("../../../presets/20_oled_emitter_aggregation.yml"),
        lab_defaults: None,
    },
    PresetInfo {
        id: "21_graphene",
        name: "21 · Graphene honeycomb (2D)",
        summary: "Tune the 120° angular term and compare distortions of the hexagonal rings",
        yaml: include_str!("../../../presets/21_graphene.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "C",
            neighbor: "C",
            cutoff: 1.85,
            target: Some(3),
            angle_deg: Some(120.0),
            three_dimensions: Some(false),
            metric: LabMetricDefault::AngleRms,
        }),
    },
    PresetInfo {
        id: "22_mos2",
        name: "22 · MoS₂ monolayer (3D)",
        summary: "Rotate the S–Mo–S sheet and vary Mo–S stiffness to explore the coordination shell",
        yaml: include_str!("../../../presets/22_mos2.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Mo",
            neighbor: "S",
            cutoff: 2.22,
            target: Some(6),
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::DistanceSd,
        }),
    },
    PresetInfo {
        id: "23_cspbbr3",
        name: "23 · CsPbBr₃ perovskite (3D)",
        summary: "Inspect the PbBr₆ octahedra and vary the stiffness of the cage around Cs",
        yaml: include_str!("../../../presets/23_cspbbr3.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Pb",
            neighbor: "Br",
            cutoff: 2.08,
            target: Some(6),
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::DistanceSd,
        }),
    },
    PresetInfo {
        id: "24_cantor_alloy",
        name: "24 · Cantor alloy (3D)",
        summary: "Compare Cr–Ni neighbors in a five-component FCC high-entropy alloy with seeded site occupancy",
        yaml: include_str!("../../../presets/24_cantor_alloy.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Cr",
            neighbor: "Ni",
            cutoff: 2.04,
            target: None,
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::Distance,
        }),
    },
    PresetInfo {
        id: "25_cof_pores",
        name: "25 · Porous COF (2D)",
        summary: "Track guests inside a square covalent organic framework as linker affinity changes",
        yaml: include_str!("../../../presets/25_cof_pores.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Guest",
            neighbor: "Link",
            cutoff: 1.55,
            target: None,
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::Coordination,
        }),
    },
    PresetInfo {
        id: "26_kagome",
        name: "26 · Kagome metamaterial (2D)",
        summary: "Vary spring stiffness and compare edge fluctuations in a lattice of corner-sharing triangles",
        yaml: include_str!("../../../presets/26_kagome.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Joint",
            neighbor: "Joint",
            cutoff: 2.42,
            target: Some(4),
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::DistanceSd,
        }),
    },
    PresetInfo {
        id: "27_hbn_sheet",
        name: "27 · Hexagonal boron nitride (2D)",
        summary: "Inspect alternating B and N sites in a honeycomb sheet and tune the B–N stiffness",
        yaml: include_str!("../../../presets/27_hbn_sheet.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "B",
            neighbor: "N",
            cutoff: 1.85,
            target: Some(3),
            angle_deg: Some(120.0),
            three_dimensions: None,
            metric: LabMetricDefault::AngleRms,
        }),
    },
    PresetInfo {
        id: "28_diamond",
        name: "28 · Diamond carbon (3D)",
        summary: "Compare fourfold carbon coordination and tetrahedral angles with the planar honeycomb",
        yaml: include_str!("../../../presets/28_diamond.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "C",
            neighbor: "C",
            cutoff: 1.85,
            target: Some(4),
            angle_deg: Some(TETRAHEDRAL_ANGLE_DEG),
            three_dimensions: Some(true),
            metric: LabMetricDefault::AngleRms,
        }),
    },
    PresetInfo {
        id: "29_fluorite",
        name: "29 · Fluorite CaF₂ (3D)",
        summary: "Select Ca or F as the center and compare the eight- and four-neighbor environments",
        yaml: include_str!("../../../presets/29_fluorite.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Ca",
            neighbor: "F",
            cutoff: 1.85,
            target: Some(8),
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::DistanceSd,
        }),
    },
    PresetInfo {
        id: "30_nial_b2",
        name: "30 · Ordered NiAl B2 (3D)",
        summary: "Compare unit-weight reciprocal peaks for both sublattices together and Ni alone",
        yaml: include_str!("../../../presets/30_nial_b2.yml"),
        lab_defaults: Some(LabProbeDefaults {
            center: "Ni",
            neighbor: "Al",
            cutoff: 1.87,
            target: Some(8),
            angle_deg: None,
            three_dimensions: None,
            metric: LabMetricDefault::DistanceSd,
        }),
    },
    PresetInfo {
        id: "31_constant_pressure_fluid",
        name: "31 · Constant-Pressure Fluid (3D)",
        summary: "Drag the pressure or temperature and watch a Lennard-Jones fluid find its new density",
        yaml: include_str!("../../../presets/31_constant_pressure_fluid.yml"),
        lab_defaults: None,
    },
];

pub fn builtin_presets() -> &'static [PresetInfo] {
    PRESETS
}

/// Resolves declarative laboratory probe defaults from built-in preset metadata matching `cfg`.
pub fn find_preset_lab_defaults(cfg: &SimulationConfig) -> Option<LabProbeDefaults> {
    PRESETS.iter().find_map(|preset| {
        let defaults = preset.lab_defaults?;
        let dim_matches = defaults
            .three_dimensions
            .is_none_or(|is_3d| is_3d == cfg.simulation.three_dimensions);
        let species_match = cfg.species_index(defaults.center).is_some()
            && cfg.species_index(defaults.neighbor).is_some();
        (dim_matches && species_match).then_some(defaults)
    })
}

pub fn find_preset(query: &str) -> Option<&'static PresetInfo> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return None;
    }
    if q.bytes().all(|b| b.is_ascii_digit()) {
        let number = q.parse::<u32>().ok()?;
        return PRESETS.iter().find(|p| {
            p.id.split_once('_')
                .and_then(|(prefix, _)| prefix.parse::<u32>().ok())
                == Some(number)
        });
    }
    PRESETS
        .iter()
        .find(|p| {
            let id = p.id.to_lowercase();
            let (_, short) = id.split_once('_').unwrap_or(("", &id));
            id == q || short == q
        })
        .or_else(|| PRESETS.iter().find(|p| p.id.to_lowercase().contains(&q)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn registry_matches_every_canonical_yaml_and_preserves_lookup_forms() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let files: BTreeSet<_> = std::fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|p| p.extension().is_some_and(|s| s == "yml" || s == "yaml"))
            .map(|p| p.file_stem().unwrap().to_str().unwrap().to_owned())
            .collect();
        let ids: BTreeSet<_> = PRESETS.iter().map(|p| p.id.to_owned()).collect();
        assert_eq!(
            files, ids,
            "every canonical YAML must have exactly one registry entry"
        );
        assert_eq!(ids.len(), PRESETS.len(), "preset IDs must be unique");
        for preset in PRESETS {
            assert!(!preset.name.trim().is_empty() && !preset.summary.trim().is_empty());
            assert_eq!(
                std::fs::read_to_string(root.join(format!("{}.yml", preset.id))).unwrap(),
                preset.yaml
            );
            let (number, short) = preset.id.split_once('_').unwrap();
            for query in [
                preset.id.to_owned(),
                short.to_owned(),
                number.to_owned(),
                preset.id.to_uppercase(),
            ] {
                assert!(
                    std::ptr::eq(find_preset(&query).unwrap(), preset),
                    "{query}"
                );
            }
        }
        for id in [
            "11_ionic_film",
            "12_silicon_cycle",
            "13_colloid_demixing",
            "14_argon_film",
            "15_electrolyte_dilute",
            "16_electrolyte_concentrated",
            "17_dynamic_ion_traps",
            "18_oled_host_guest",
            "19_oled_bilayer_interface",
            "20_oled_emitter_aggregation",
            "21_graphene",
            "22_mos2",
            "23_cspbbr3",
            "24_cantor_alloy",
            "25_cof_pores",
            "26_kagome",
            "27_hbn_sheet",
            "28_diamond",
            "29_fluorite",
            "30_nial_b2",
            "31_constant_pressure_fluid",
        ] {
            assert!(ids.contains(id), "new model {id} is missing");
        }
        for retired in [
            "02",
            "2",
            "03",
            "3",
            "04",
            "4",
            "02_ab_dimers",
            "03_water_hexagonal_ice",
            "04_rocksalt_striped",
        ] {
            assert!(find_preset(retired).is_none(), "{retired}");
        }
        assert_eq!(find_preset("5").unwrap().id, "05_tersoff_covalent");
        assert!(find_preset("  ").is_none());
    }

    #[test]
    fn preset_lab_defaults_match_parsed_yaml_metadata() {
        assert!((TETRAHEDRAL_ANGLE_DEG - (-1.0_f64 / 3.0).acos().to_degrees()).abs() < 1e-12);
        for preset in PRESETS {
            let cfg = crate::parse_yaml_config(preset.yaml).unwrap();
            if let Some(expected) = preset.lab_defaults {
                assert!(
                    cfg.species_index(expected.center).is_some(),
                    "{}: missing center species {}",
                    preset.id,
                    expected.center
                );
                assert!(
                    cfg.species_index(expected.neighbor).is_some(),
                    "{}: missing neighbor species {}",
                    preset.id,
                    expected.neighbor
                );
                assert!(
                    expected
                        .three_dimensions
                        .is_none_or(|is_3d| is_3d == cfg.simulation.three_dimensions),
                    "{}: dimensionality mismatch",
                    preset.id
                );
                assert_eq!(
                    find_preset_lab_defaults(&cfg),
                    Some(expected),
                    "{}: lookup should resolve preset lab_defaults",
                    preset.id
                );
            }
        }
    }
}
