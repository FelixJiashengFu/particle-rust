mod a11y;
mod cache_and_render;
mod dialogs;
mod session;
mod trajectory;
mod trajectory_series;
mod workflow;

impl super::Laboratory {
    pub(crate) fn test_has_pending_studio_sync(&self) -> bool {
        self.pending_studio_sync.is_some()
    }
    pub(crate) fn test_seed(&self) -> u64 {
        self.seed
    }

    pub(crate) fn test_preset_id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    pub(crate) fn test_spawn_cancellable_job(
        &mut self,
        ctx: &egui::Context,
        cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        let job = super::Job::spawn(ctx, move |progress| {
            while progress(0, 1) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            cancelled.store(true, std::sync::atomic::Ordering::Release);
            anyhow::bail!("Cancelled")
        })
        .expect("spawn cancellable lab job");
        self.job = Some((super::Work::Study, job));
    }
}
