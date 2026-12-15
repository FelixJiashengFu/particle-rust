//! Shared non-blocking native file/folder dialog runner for Studio, ZAO, and Lab.

use std::collections::HashSet;
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::mpsc;

/// Declarative specification for a native file or folder dialog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileDialogSpec {
    PickFile {
        filters: Vec<(String, Vec<String>)>,
    },
    SaveFile {
        file_name: String,
        filters: Vec<(String, Vec<String>)>,
    },
    PickFolder,
}

impl FileDialogSpec {
    pub fn pick_file() -> Self {
        Self::PickFile {
            filters: Vec::new(),
        }
    }

    pub fn save_file(file_name: impl Into<String>) -> Self {
        Self::SaveFile {
            file_name: file_name.into(),
            filters: Vec::new(),
        }
    }

    pub fn pick_folder() -> Self {
        Self::PickFolder
    }

    pub fn with_filter(mut self, label: impl Into<String>, extensions: &[&str]) -> Self {
        let entry = (
            label.into(),
            extensions.iter().map(|ext| (*ext).to_owned()).collect(),
        );
        match &mut self {
            Self::PickFile { filters } | Self::SaveFile { filters, .. } => filters.push(entry),
            Self::PickFolder => {}
        }
        self
    }

    async fn run(self) -> Option<PathBuf> {
        match self {
            Self::PickFile { filters } => apply_filters(rfd::AsyncFileDialog::new(), &filters)
                .pick_file()
                .await
                .map(|h| h.path().to_path_buf()),
            Self::SaveFile { file_name, filters } => {
                apply_filters(rfd::AsyncFileDialog::new(), &filters)
                    .set_file_name(&file_name)
                    .save_file()
                    .await
                    .map(|h| h.path().to_path_buf())
            }
            Self::PickFolder => rfd::AsyncFileDialog::new()
                .pick_folder()
                .await
                .map(|h| h.path().to_path_buf()),
        }
    }
}

fn apply_filters(
    mut dialog: rfd::AsyncFileDialog,
    filters: &[(String, Vec<String>)],
) -> rfd::AsyncFileDialog {
    for (label, extensions) in filters {
        let refs: Vec<&str> = extensions.iter().map(String::as_str).collect();
        dialog = dialog.add_filter(label, &refs);
    }
    dialog
}

/// Completed result from a background `rfd::AsyncFileDialog` task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DialogResult<K> {
    Selected { key: K, path: PathBuf },
    Cancelled(K),
}

impl<K: Copy> DialogResult<K> {
    pub fn key(&self) -> K {
        match self {
            Self::Selected { key, .. } => *key,
            Self::Cancelled(key) => *key,
        }
    }
}

/// Runs native `rfd::AsyncFileDialog` prompts on background threads with per-key
/// duplicate-dialog suppression and automatic `ctx.request_repaint()` wakeup.
pub struct AsyncDialogRunner<K> {
    tx: mpsc::Sender<DialogResult<K>>,
    rx: mpsc::Receiver<DialogResult<K>>,
    active: HashSet<K>,
}

impl<K: Copy + Eq + Hash + Send + 'static> Default for AsyncDialogRunner<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Copy + Eq + Hash + Send + 'static> AsyncDialogRunner<K> {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            tx,
            rx,
            active: HashSet::new(),
        }
    }

    #[cfg(test)]
    pub fn is_active(&self, key: K) -> bool {
        self.active.contains(&key)
    }

    pub fn has_active(&self) -> bool {
        !self.active.is_empty()
    }

    /// Spawns a non-blocking native dialog on a background thread.
    /// Returns `false` if a dialog with the same `key` is already active or thread spawn fails.
    pub fn open(&mut self, key: K, spec: FileDialogSpec, ctx: &egui::Context) -> bool {
        if !self.active.insert(key) {
            return false;
        }
        let tx = self.tx.clone();
        let wake = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("hive-file-dialog".into())
            .spawn(move || {
                let outcome = match pollster::block_on(spec.run()) {
                    Some(path) => DialogResult::Selected { key, path },
                    None => DialogResult::Cancelled(key),
                };
                let _ = tx.send(outcome);
                wake.request_repaint();
            });
        if spawned.is_err() {
            self.active.remove(&key);
            return false;
        }
        true
    }

    /// Drains completed dialog results and clears their active keys.
    pub fn poll(&mut self) -> Vec<DialogResult<K>> {
        let mut results = Vec::new();
        while let Ok(result) = self.rx.try_recv() {
            self.active.remove(&result.key());
            results.push(result);
        }
        results
    }

    #[cfg(test)]
    pub fn mark_active(&mut self, key: K) {
        self.active.insert(key);
    }

    #[cfg(test)]
    pub fn inject_result(&self, result: DialogResult<K>) {
        let _ = self.tx.send(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum Key {
        A,
        B,
    }

    #[test]
    fn deduplicates_active_keys_and_clears_on_poll() {
        let mut runner = AsyncDialogRunner::<Key>::new();
        let ctx = egui::Context::default();

        runner.mark_active(Key::A);
        assert!(runner.is_active(Key::A));
        assert!(runner.has_active());
        assert!(!runner.open(Key::A, FileDialogSpec::pick_folder(), &ctx));

        runner.inject_result(DialogResult::Selected {
            key: Key::A,
            path: PathBuf::from("/tmp/out"),
        });
        let results = runner.poll();
        assert_eq!(
            results,
            vec![DialogResult::Selected {
                key: Key::A,
                path: PathBuf::from("/tmp/out"),
            }]
        );
        assert!(!runner.is_active(Key::A));
        assert!(!runner.has_active());

        runner.mark_active(Key::B);
        runner.inject_result(DialogResult::Cancelled(Key::B));
        assert_eq!(runner.poll(), vec![DialogResult::Cancelled(Key::B)]);
        assert!(!runner.is_active(Key::B));
    }

    #[test]
    fn spec_builders_preserve_filters_and_file_names() {
        let save = FileDialogSpec::save_file("crystal.yml").with_filter("YAML", &["yml", "yaml"]);
        assert_eq!(
            save,
            FileDialogSpec::SaveFile {
                file_name: "crystal.yml".into(),
                filters: vec![("YAML".into(), vec!["yml".into(), "yaml".into()])],
            }
        );

        let open = FileDialogSpec::pick_file().with_filter("XYZ", &["xyz"]);
        assert_eq!(
            open,
            FileDialogSpec::PickFile {
                filters: vec![("XYZ".into(), vec!["xyz".into()])],
            }
        );

        assert_eq!(
            FileDialogSpec::pick_folder().with_filter("Ignored", &["txt"]),
            FileDialogSpec::PickFolder
        );
    }
}
