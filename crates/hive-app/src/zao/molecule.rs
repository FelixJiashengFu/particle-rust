use anyhow::{ensure, Context, Result};
use glam::Vec3;

#[derive(Clone)]
pub(super) struct Molecule {
    pub elements: Vec<String>,
    pub positions: Vec<Vec3>,
    pub bonds: Vec<(usize, usize, u8)>,
}

impl Molecule {
    /// ZAO Studio produces RDKit 3D V2000 with explicit hydrogens.
    pub fn parse(block: &str) -> Result<Self> {
        ensure!(
            block.len() <= 100_000
                && block.is_ascii()
                && !block.contains("$$$$")
                && !block.contains('\0'),
            "Invalid mol block"
        );
        let mut lines = block.lines();
        let counts = lines.nth(3).context("Missing mol counts")?;
        ensure!(
            counts.ends_with("V2000") && counts.len() >= 6,
            "Expected V2000"
        );
        let n: usize = counts[..3].trim().parse()?;
        let m: usize = counts[3..6].trim().parse()?;
        ensure!((1..=120).contains(&n) && m <= 480, "Invalid molecule size");
        let mut mol = Self {
            elements: Vec::new(),
            positions: Vec::new(),
            bonds: Vec::new(),
        };
        for _ in 0..n {
            let row = lines.next().context("Short atom table")?;
            ensure!(row.len() >= 34, "Short atom row");
            let pos = Vec3::new(
                row[..10].trim().parse()?,
                row[10..20].trim().parse()?,
                row[20..30].trim().parse()?,
            );
            let symbol = row[31..34].trim();
            ensure!(
                pos.is_finite()
                    && pos.abs().max_element() < 10_000.
                    && (1..=2).contains(&symbol.len())
                    && symbol.as_bytes()[0].is_ascii_uppercase()
                    && symbol.bytes().skip(1).all(|c| c.is_ascii_lowercase()),
                "Invalid 3D atom"
            );
            mol.positions.push(pos);
            mol.elements.push(symbol.to_owned());
        }
        for _ in 0..m {
            let row = lines.next().context("Short bond table")?;
            ensure!(row.len() >= 9, "Short bond row");
            let a: usize = row[..3].trim().parse()?;
            let b: usize = row[3..6].trim().parse()?;
            let order: u8 = row[6..9].trim().parse()?;
            ensure!(
                a != b && (1..=n).contains(&a) && (1..=n).contains(&b) && (1..=4).contains(&order),
                "Invalid bond indices or order"
            );
            mol.bonds.push((a - 1, b - 1, order));
        }
        loop {
            let line = lines.next().context("Missing mol terminator")?;
            ensure!(line.starts_with("M  "), "Invalid V2000 property");
            if line.trim_end() == "M  END" {
                break;
            }
        }
        ensure!(lines.all(|s| s.trim().is_empty()), "Extra mol records");
        Ok(mol)
    }
}
