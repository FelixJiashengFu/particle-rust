//! Plain-text atom and measurement readouts shared by the HUD and screen readers.
use crate::zao::analysis::{bond_angle_deg, bond_distance, dihedral_angle_deg};
use crate::zao::molecule::Molecule;

pub(super) fn format_atom_readout(mol: &Molecule, i: usize) -> String {
    let xyz = mol.positions[i];
    format!(
        "{}{}    ({:.4}, {:.4}, {:.4}) Å",
        mol.elements[i],
        i + 1,
        xyz.x,
        xyz.y,
        xyz.z
    )
}

pub(in crate::zao) fn format_measurement(mol: &Molecule, selected: &[usize]) -> Option<String> {
    let tag = |i: usize| format!("{}{}", mol.elements[i], i + 1);
    match selected {
        [a] => {
            let p = mol.positions[*a];
            Some(format!(
                "{} · ({:.3}, {:.3}, {:.3}) Å",
                tag(*a),
                p.x,
                p.y,
                p.z
            ))
        }
        [a, b] => {
            let d = bond_distance(mol.positions[*a], mol.positions[*b]);
            Some(format!("{}–{}: {d:.3} Å", tag(*a), tag(*b)))
        }
        [a, b, c] => {
            let deg = bond_angle_deg(mol.positions[*a], mol.positions[*b], mol.positions[*c]);
            let val = deg.map_or_else(|| "—".into(), |v| format!("{v:.1}°"));
            Some(format!("∠ {}–{}–{}: {val}", tag(*a), tag(*b), tag(*c)))
        }
        [a, b, c, d] => {
            let deg = dihedral_angle_deg(
                mol.positions[*a],
                mol.positions[*b],
                mol.positions[*c],
                mol.positions[*d],
            );
            let val = deg.map_or_else(|| "—".into(), |v| format!("{v:+.1}°"));
            Some(format!(
                "τ {}–{}–{}–{}: {val}",
                tag(*a),
                tag(*b),
                tag(*c),
                tag(*d)
            ))
        }
        _ => None,
    }
}
