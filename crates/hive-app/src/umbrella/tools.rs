//! Optional local Python integrations. The native analysis path never starts an interpreter.
mod form;
mod landscape;
mod results;
mod runner;

use super::tr;
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::UiLang,
    theme::{accent_dim, card_frame},
};
use egui::{Button, RichText, Ui};
use std::{
    path::{Path, PathBuf},
    sync::mpsc::TryRecvError,
    time::Duration,
};

pub(super) enum Event {
    Landscape(PathBuf),
    SurfaceCheck(PathBuf),
    Csv(PathBuf),
    Thinned(PathBuf),
    Mbar(PathBuf),
    Benchmark(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Check,
    External,
    Rotors,
    SurfaceCheck,
    Frames,
    Coverage,
    Well,
    Pair,
    Plumed,
    Distance,
    Mbar,
    Thin,
    Benchmark,
    Study,
}

impl Task {
    const ALL: [Self; 13] = [
        Self::Well,
        Self::Pair,
        Self::Plumed,
        Self::Distance,
        Self::Mbar,
        Self::Thin,
        Self::Benchmark,
        Self::Study,
        Self::External,
        Self::Rotors,
        Self::SurfaceCheck,
        Self::Frames,
        Self::Coverage,
    ];
    fn title(self, l: UiLang) -> &'static str {
        match self {
            Self::External | Self::Rotors | Self::SurfaceCheck | Self::Frames | Self::Coverage => {
                self.surface_title(l)
            }
            Self::Check => tr(
                l,
                "Environment",
                "运行环境",
                "Environnement",
                "Umgebung",
                "Середовище",
            ),
            Self::Well => tr(
                l,
                "OpenMM · Double well",
                "OpenMM · 双势阱",
                "OpenMM · Double puits",
                "OpenMM · Doppelmulde",
                "OpenMM · Подвійна яма",
            ),
            Self::Pair => tr(
                l,
                "OpenMM · Confined LJ pair",
                "OpenMM · 受限 LJ 二聚体",
                "OpenMM · Paire LJ confinée",
                "OpenMM · LJ-Paar mit Wand",
                "OpenMM · Обмежена пара LJ",
            ),
            Self::Plumed => tr(
                l,
                "PLUMED · Import COLVAR",
                "PLUMED · 导入 COLVAR",
                "PLUMED · Importer COLVAR",
                "PLUMED · COLVAR importieren",
                "PLUMED · Імпорт COLVAR",
            ),
            Self::Distance => tr(
                l,
                "MDAnalysis · Pair distance",
                "MDAnalysis · 粒子间距离",
                "MDAnalysis · Distance de paire",
                "MDAnalysis · Paarabstand",
                "MDAnalysis · Відстань пари",
            ),
            Self::Mbar => tr(
                l,
                "PyMBAR · Reweight",
                "PyMBAR · 重加权",
                "PyMBAR · Repondérer",
                "PyMBAR · Neu gewichten",
                "PyMBAR · Перезважити",
            ),
            Self::Thin => tr(
                l,
                "PyMBAR · Thin windows",
                "PyMBAR · 窗口抽稀",
                "PyMBAR · Sous-échantillonner",
                "PyMBAR · Ausdünnen",
                "PyMBAR · Прорідити",
            ),
            Self::Benchmark => tr(
                l,
                "Analytic comparison",
                "解析基准比较",
                "Comparaison analytique",
                "Analytischer Vergleich",
                "Аналітичне порівняння",
            ),
            Self::Study => tr(
                l,
                "Validation study · Four runs",
                "验证研究 · 四组实验",
                "Validation · Quatre calculs",
                "Validierung · Vier Läufe",
                "Перевірка · Чотири запуски",
            ),
        }
    }
}

const CASES: [&str; 4] = ["well", "well-replica", "pair", "pair-half"];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Picker {
    Python,
    Folder,
    Manifest,
    Trajectory,
    Saved,
    Pdb,
    External,
}

#[derive(Clone)]
struct Simulation {
    seed: u32,
    samples: u32,
    equil: u32,
    stride: u32,
    half: bool,
}

#[derive(Clone)]
struct Settings {
    surface: landscape::Surface,
    task: Task,
    python: String,
    folder: String,
    simulation: [Simulation; 2],
    manifest: String,
    trajectory: String,
    ids: [u64; 2],
    nm: String,
    ps: String,
    start: u64,
    stop: Option<u64>,
    iid: bool,
    rmse: Option<f64>,
    tv: Option<f64>,
    analytic_rmse: f64,
    barrier: f64,
    case: Option<&'static str>,
    reuse: bool,
    saved: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            surface: landscape::Surface::default(),
            task: Task::Well,
            python: std::env::var("HIVE_GUI_PYTHON").unwrap_or_default(),
            folder: String::new(),
            simulation: [
                Simulation {
                    seed: 1729,
                    samples: 2000,
                    equil: 2500,
                    stride: 100,
                    half: false,
                },
                Simulation {
                    seed: 4739,
                    samples: 1200,
                    equil: 5000,
                    stride: 250,
                    half: false,
                },
            ],
            manifest: String::new(),
            trajectory: String::new(),
            ids: [1, 2],
            nm: String::new(),
            ps: String::new(),
            start: 0,
            stop: None,
            iid: false,
            rmse: None,
            tv: None,
            analytic_rmse: 0.25,
            barrier: 0.4,
            case: None,
            reuse: false,
            saved: String::new(),
        }
    }
}

impl Settings {
    fn field(&mut self, key: Picker) -> &mut String {
        match key {
            Picker::Python => &mut self.python,
            Picker::Folder => &mut self.folder,
            Picker::Manifest => &mut self.manifest,
            Picker::Trajectory => &mut self.trajectory,
            Picker::Saved => &mut self.saved,
            Picker::Pdb => &mut self.surface.pdb,
            Picker::External => &mut self.surface.trajectory,
        }
    }
}

pub(super) struct Tools {
    options: Settings,
    dialogs: AsyncDialogRunner<Picker>,
    job: Option<runner::Job>,
    last: Option<runner::Outcome>,
    error: Option<String>,
    pending: Option<Event>,
}

impl Tools {
    pub(super) fn is_landscape(&self) -> bool {
        matches!(
            self.options.task,
            Task::External | Task::Rotors | Task::SurfaceCheck | Task::Frames | Task::Coverage
        )
    }

    pub(super) fn set_landscape(&mut self, profile: Option<&Path>) {
        self.options.surface.profile = profile.map(Path::to_path_buf);
    }

    pub(super) fn choose_trajectory(&mut self) {
        self.options.task = Task::External;
        self.error = None;
    }

    pub(super) fn choose_check(&mut self) {
        self.options.task = Task::SurfaceCheck;
        self.error = None;
    }

    pub(super) fn choose_frames(&mut self) {
        self.options.task = Task::Frames;
        self.error = None;
    }

    pub(super) fn new() -> Self {
        Self {
            options: Settings::default(),
            dialogs: AsyncDialogRunner::new(),
            job: None,
            last: None,
            error: None,
            pending: None,
        }
    }

    pub(super) fn busy(&self) -> bool {
        self.job.is_some() || self.dialogs.has_active()
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context) -> Option<Event> {
        for dialog in self.dialogs.poll() {
            if let DialogResult::Selected { key, path } = dialog {
                if let Some(text) = path.to_str() {
                    *self.options.field(key) = text.to_owned();
                    self.error = None;
                } else {
                    self.error = Some("Select a UTF-8 path".into());
                }
            }
        }
        if let Some(job) = &self.job {
            match job.rx.try_recv() {
                Ok(Ok(mut outcome)) => {
                    if outcome.ok && outcome.task == Task::Rotors {
                        if let Some(path) = &outcome.path {
                            self.options.surface.use_generated(path);
                        }
                    }
                    self.pending = outcome.event.take();
                    self.last = Some(outcome);
                }
                Ok(Err(error)) => self.error = Some(format!("{error:#}")),
                Err(TryRecvError::Disconnected) => self.error = Some("Worker interrupted".into()),
                Err(TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(250));
                    return None;
                }
            }
            self.job = None;
        }
        self.pending.take()
    }

    fn browse(&mut self, ui: &mut Ui, l: UiLang, key: Picker, title: &str) {
        let label = ui.strong(title).id;
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 118.0).max(88.);
            ui.add(egui::TextEdit::singleline(self.options.field(key)).desired_width(width))
                .labelled_by(label);
            if ui
                .button(tr(
                    l,
                    "Browse…",
                    "浏览…",
                    "Parcourir…",
                    "Auswählen…",
                    "Огляд…",
                ))
                .clicked()
            {
                let spec = match key {
                    Picker::Saved | Picker::Folder => FileDialogSpec::pick_folder(),
                    Picker::Python => FileDialogSpec::pick_file(),
                    Picker::Pdb => FileDialogSpec::pick_file().with_filter("PDB", &["pdb"]),
                    Picker::External => FileDialogSpec::pick_file()
                        .with_filter("XTC / TRR / DCD", &["xtc", "trr", "dcd"]),
                    Picker::Manifest => FileDialogSpec::pick_file().with_filter("JSON", &["json"]),
                    Picker::Trajectory => {
                        FileDialogSpec::pick_file().with_filter("XYZ", &["xyz", "gz"])
                    }
                };
                if !self.dialogs.open(key, spec, ui.ctx()) {
                    self.error = Some("Could not open file picker".into());
                }
            }
        });
    }

    fn environment(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        let mut check = false;
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.browse(ui, l, Picker::Python, tr(l, "Trusted Python 3.12+ executable", "可信的 Python 3.12+ 解释器", "Exécutable Python 3.12+ de confiance", "Vertrauenswürdiges Python 3.12+", "Довірений Python 3.12+"));
            ui.horizontal_wrapped(|ui| {
                check = ui.add_enabled(!self.options.python.is_empty(),Button::new(tr(l,"Check environment","检查环境","Vérifier l’environnement","Umgebung prüfen","Перевірити середовище"))).clicked();
                ui.weak(tr(l, "Installed modules only", "仅运行已安装模块", "Modules installés uniquement", "Nur installierte Module", "Лише встановлені модулі"));
            });
            ui.collapsing(tr(l,"Set up the optional tools","安装可选工具","Installer les outils facultatifs","Optionale Werkzeuge installieren","Встановлення додаткових засобів"),|ui|{
                ui.label(tr(l,"From the matching source folder, run this in a trusted virtual environment. Select its Python executable here.","在对应版本的源码目录中，用可信的虚拟环境运行以下命令，再选择该环境的 Python。","Dans le dossier source de la même version, utilisez un environnement virtuel de confiance puis sélectionnez son Python.","Im Quellordner dieser Version in einer vertrauenswürdigen virtuellen Umgebung ausführen und deren Python auswählen.","У теці вихідного коду цієї версії виконайте команду в довіреному віртуальному середовищі та виберіть його Python."));
                let command = "python -m pip install \".[umbrella]\"";
                ui.monospace(command);
                if ui.small_button(tr(l, "Copy command", "复制命令", "Copier la commande", "Befehl kopieren", "Копіювати команду")).clicked() {
                    ui.ctx().copy_text(command.into());
                }
                ui.monospace(if cfg!(windows) {".venv\\Scripts\\python.exe"} else {".venv/bin/python"});
            });
            ui.add_space(6.);
            self.browse(ui, l, Picker::Folder, tr(l,"Output folder · new subfolder per run","输出目录 · 每次新建子目录","Sortie · un dossier par calcul","Ausgabe · ein Ordner je Lauf","Вивід · окрема тека для кожного запуску"));
        });
        check
    }

    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        lang: UiLang,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) {
        let mut launch = None;
        ui.add_enabled_ui(!self.busy(), |ui| {
            let task = self.options.task;
            let wide = ui.available_width() >= 810.;
            if wide {
                ui.columns(2, |panes| {
                    if self.environment(&mut panes[0], lang) {
                        launch = Some(Task::Check);
                    }
                    if self.form(&mut panes[1], lang, input, profile, grid) {
                        launch = Some(self.options.task);
                    }
                });
            } else {
                if self.environment(ui, lang) {
                    launch = Some(Task::Check);
                }
                ui.add_space(8.);
                if self.form(ui, lang, input, profile, grid) {
                    launch = Some(self.options.task);
                }
            }
            if task != self.options.task {
                self.error = None;
            }
        });
        if let Some(task) = launch {
            let mut settings = self.options.clone();
            settings.task = task;
            self.last = None;
            self.error = None;
            match runner::Job::start(ui.ctx(), settings, input, profile, grid) {
                Ok(job) => self.job = Some(job),
                Err(error) => self.error = Some(error.to_string()),
            }
        }
        ui.add_space(8.);
        self.status(ui, lang);
    }
}

#[test]
fn all_tool_forms_render_without_starting_python() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut tools = Tools::new();
    tools.options.folder = "output".into();
    tools.options.python = "selected-interpreter".into();
    tools.options.reuse = true;
    for lang in UiLang::ALL {
        for task in Task::ALL {
            tools.options.task = task;
            for width in [400., 1060.] {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 900.),
                    )),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    tools.show(
                        ui,
                        lang,
                        Some(Path::new("active.csv")),
                        Some(Path::new("profile.json")),
                        (-2., 2., 80),
                    );
                });
                output.textures_delta.clear();
                assert!(!tools.busy());
                assert!(tools.error.is_none());
                assert!(!output.shapes.is_empty());
                assert!(output.platform_output.accesskit_update.is_some());
            }
        }
    }
}
