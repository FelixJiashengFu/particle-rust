//! In-session Study Shelf: every generated or loaded study keeps its own conformer metrics
//! and 2048-D embedding, so a new request never overwrites an earlier one.
use super::{Panel, HISTOGRAM_BINS};
use crate::zao::analysis::{boltzmann_weights_pct, kabsch_rmsd, EmbeddingStats};
use crate::zao::Study;
use std::sync::Arc;

pub(in crate::zao) struct ShelfEntry {
    pub id: u64,
    pub study: Arc<Study>,
    pub is_example: bool,
    pub boltzmann_pct: Vec<f64>,
    pub rmsds_angstrom: Vec<f64>,
    pub embedding_stats: Option<EmbeddingStats>,
}

impl ShelfEntry {
    pub(in crate::zao) fn new(id: u64, study: Study, is_example: bool) -> Self {
        let boltzmann_pct = if study.has_energies {
            let rel_energies: Vec<f64> = study
                .ensemble
                .conformers
                .iter()
                .map(|c| c.relative_energy)
                .collect();
            boltzmann_weights_pct(&rel_energies)
        } else {
            Vec::new()
        };
        let rmsds_angstrom = if let Some(ref_mol) = study.molecules.first() {
            study
                .molecules
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    if i == 0 {
                        0.0
                    } else {
                        kabsch_rmsd(&m.positions, &ref_mol.positions)
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let embedding_stats = study
            .embedding
            .as_deref()
            .map(|v| EmbeddingStats::compute(v, HISTOGRAM_BINS));
        Self {
            id,
            study: Arc::new(study),
            is_example,
            boltzmann_pct,
            rmsds_angstrom,
            embedding_stats,
        }
    }

    pub(in crate::zao) fn set_embedding(&mut self, values: Vec<f32>) {
        self.embedding_stats = Some(EmbeddingStats::compute(&values, HISTOGRAM_BINS));
        Arc::make_mut(&mut self.study).embedding = Some(values);
    }
}

impl Panel {
    pub(in crate::zao) fn active_entry(&self) -> &ShelfEntry {
        &self.studies[self.active_study]
    }

    pub(in crate::zao) fn push_study(&mut self, study: Study) {
        let id = self.next_id;
        self.next_id += 1;
        self.input = study.query.clone();
        self.studies.push(ShelfEntry::new(id, study, false));
        self.active_study = self.studies.len() - 1;
        self.active = 0;
        self.scene.reset();
        self.scene.clear_selection();
    }

    pub(in crate::zao) fn select_study(&mut self, index: usize) {
        if index < self.studies.len() && index != self.active_study {
            self.active_study = index;
            self.active = 0;
            self.input = self.studies[index].study.query.clone();
            self.scene.clear_selection();
        }
    }

    pub(in crate::zao) fn remove_study(&mut self, index: usize) {
        if self.studies.len() <= 1 || index >= self.studies.len() {
            return;
        }
        let removed_id = self.studies[index].id;
        self.studies.remove(index);
        if self.compare_study_id == Some(removed_id) {
            self.compare_study_id = None;
        }
        if self.active_study >= self.studies.len() {
            self.active_study = self.studies.len() - 1;
            self.active = 0;
            self.scene.clear_selection();
        } else if index < self.active_study {
            self.active_study -= 1;
        } else if index == self.active_study {
            self.active = 0;
            self.scene.clear_selection();
        }
        self.input = self.studies[self.active_study].study.query.clone();
    }
}
