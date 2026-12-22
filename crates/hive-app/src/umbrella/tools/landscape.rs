//! Form and command construction for two-dimensional free-energy workflows.
use super::{runner::source, tr, Path, PathBuf, Picker, Task, Tools, Ui, UiLang};
use anyhow::{ensure, Context, Result};
use egui::DragValue;
use std::{fs::File, io::Write, process::Command};

const BUNDLED_PDB: &[u8] = include_bytes!("../../../../../tools/examples/landscape/rotors.pdb");
const BUNDLED_XTC: &[u8] = include_bytes!("../../../../../tools/examples/landscape/rotors.xtc");

#[derive(Clone)]
pub(super) struct Surface {
    pub pdb: String,
    pub trajectory: String,
    pub profile: Option<PathBuf>,
    bundled: bool,
    axes: [String; 2],
    interval: String,
    pbc: bool,
    start: u32,
    stop: Option<u32>,
    stride: u32,
    seed: u32,
    count: u32,
    threshold: f64,
    seeds: u32,
    bootstrap: u32,
    study_frames: u32,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            pdb: String::new(),
            trajectory: String::new(),
            profile: None,
            bundled: false,
            axes: ["1,2,3,4".into(), "2,3,4,5".into()],
            interval: String::new(),
            pbc: false,
            start: 0,
            stop: None,
            stride: 1,
            seed: 1729,
            count: 36000,
            threshold: 0.10,
            seeds: 20,
            bootstrap: 200,
            study_frames: 36000,
        }
    }
}

impl Task {
    pub(super) fn surface_title(self, l: UiLang) -> &'static str {
        match self {
            Self::Coverage => tr(
                l,
                "2D · Interval coverage",
                "二维 · 置信区间覆盖率",
                "2D · Couverture des intervalles",
                "2D · Intervallabdeckung",
                "2D · Покриття інтервалів",
            ),
            Self::External => tr(
                l,
                "2D · Import trajectory",
                "二维 · 导入外部轨迹",
                "2D · Importer une trajectoire",
                "2D · Trajektorie importieren",
                "2D · Імпорт траєкторії",
            ),
            Self::Rotors => tr(
                l,
                "2D · Coupled rotors",
                "二维 · 耦合转子",
                "2D · Rotors couplés",
                "2D · Gekoppelte Rotoren",
                "2D · Зв’язані ротори",
            ),
            Self::SurfaceCheck => tr(
                l,
                "2D · Rotor benchmark",
                "二维 · 转子基准核验",
                "2D · Validation des rotors",
                "2D · Rotoren validieren",
                "2D · Перевірка роторів",
            ),
            Self::Frames => tr(
                l,
                "2D · Export PDB pair",
                "二维 · 导出代表构型 PDB",
                "2D · Exporter les PDB",
                "2D · PDB-Paar exportieren",
                "2D · Експорт пари PDB",
            ),
            _ => unreachable!(),
        }
    }
}

impl Surface {
    pub(super) fn use_generated(&mut self, csv: &Path) {
        self.bundled = false;
        self.pdb = csv.with_file_name("rotors.pdb").display().to_string();
        self.trajectory = csv.with_file_name("rotors.xtc").display().to_string();
    }

    fn inputs(&self, cmd: &mut Command, dir: &Path) -> Result<()> {
        let (pdb, trajectory) = if self.bundled {
            let pdb = dir.join("rotors.pdb");
            let xtc = dir.join("rotors.xtc");
            File::create_new(&pdb)?.write_all(BUNDLED_PDB)?;
            File::create_new(&xtc)?.write_all(BUNDLED_XTC)?;
            (pdb, xtc)
        } else {
            (
                source(Path::new(&self.pdb))?,
                source(Path::new(&self.trajectory))?,
            )
        };
        cmd.arg("--topology")
            .arg(pdb)
            .arg("--trajectory")
            .arg(trajectory);
        Ok(())
    }

    fn profile(&self) -> Result<PathBuf> {
        source(
            self.profile
                .as_deref()
                .context("Run the 2D analysis first")?,
        )
    }

    pub(super) fn command(&self, task: Task, cmd: &mut Command, dir: &Path) -> Result<PathBuf> {
        match task {
            Task::Coverage => {
                let out = dir.join("coverage");
                cmd.args(["-m", "landscape_coverage", "--binary"])
                    .arg(std::env::current_exe()?)
                    .arg("--out")
                    .arg(&out)
                    .arg("--seeds")
                    .arg(self.seeds.to_string())
                    .arg("--frames")
                    .arg(self.study_frames.to_string())
                    .arg("--bootstrap")
                    .arg(self.bootstrap.to_string());
                Ok(out.join("coverage.json"))
            }
            Task::External => {
                let output = dir.join("coordinates.csv");
                // The bundled example consists of independent draws indexed by integer.
                let step = if self.bundled {
                    1.0
                } else {
                    self.interval
                        .trim()
                        .parse::<f64>()
                        .context("Enter the saved-frame interval in ps")?
                };
                ensure!(
                    step.is_finite() && step > 0.,
                    "Frame interval must be finite and positive"
                );
                cmd.args(["-m", "landscape_cv"]);
                self.inputs(cmd, dir)?;
                cmd.arg("--x")
                    .arg(self.axes[0].trim())
                    .arg("--y")
                    .arg(self.axes[1].trim())
                    .arg("--frame-ps")
                    .arg(step.to_string())
                    .arg("--start")
                    .arg(self.start.to_string())
                    .arg("--stride")
                    .arg(self.stride.to_string())
                    .arg("--output")
                    .arg(&output);
                if let Some(stop) = self.stop {
                    ensure!(stop > self.start, "End frame must follow start frame");
                    cmd.arg("--stop").arg(stop.to_string());
                }
                if self.pbc && !self.bundled {
                    cmd.arg("--pbc");
                }
                Ok(output)
            }
            Task::Rotors => {
                let out = dir.join("rotors");
                cmd.args(["-m", "landscape_demo", "generate", "--out"])
                    .arg(&out)
                    .arg("--seed")
                    .arg(self.seed.to_string())
                    .arg("--frames")
                    .arg(self.count.to_string());
                Ok(out.join("rotors.csv"))
            }
            Task::SurfaceCheck => {
                let output = dir.join("benchmark.json");
                cmd.args(["-m", "landscape_demo", "check", "--profile"])
                    .arg(self.profile()?)
                    .arg("--output")
                    .arg(&output)
                    .arg("--max-tv")
                    .arg(self.threshold.to_string());
                Ok(output)
            }
            Task::Frames => {
                let out = dir.join("representatives");
                cmd.args(["-m", "landscape_frames"]);
                let profile = self.profile()?;
                self.inputs(cmd, dir)?;
                cmd.arg("--profile").arg(profile).arg("--out").arg(&out);
                Ok(out.join("frames.json"))
            }
            _ => unreachable!(),
        }
    }

    fn external(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        ui.weak(tr(l,"Use 1-based PDB atom order. Enter 2, 3 or 4 indices for a distance (nm), angle or signed torsion (°).",
            "按 PDB 中的原子顺序从 1 编号。输入 2、3 或 4 个编号，分别计算距离（nm）、夹角或有符号二面角（°）。",
            "Ordre du PDB, à partir de 1. Saisir 2, 3 ou 4 indices pour une distance (nm), un angle ou une torsion signée (°).",
            "PDB-Reihenfolge ab 1. Zwei, drei oder vier Indizes für Abstand (nm), Winkel oder Torsion (°).",
            "Нумерація за порядком у PDB від 1. Введіть 2, 3 або 4 номери для відстані (нм), кута чи торсії зі знаком (°)."));
        for (label, axis) in ["X", "Y"].into_iter().zip(&mut self.axes) {
            ui.horizontal(|ui| {
                let id = ui.strong(label).id;
                ui.add(egui::TextEdit::singleline(axis).desired_width(205.))
                    .labelled_by(id);
            });
        }
        if self.bundled {
            ui.weak(tr(
                l,
                "Index only · no physical clock or PBC",
                "仅使用样本序号，无物理时间或周期边界",
                "Indices seuls, sans temps physique ni périodicité",
                "Nur Index, ohne physikalische Zeit oder PBC",
                "Лише індекс, без фізичного часу й періодичних меж",
            ));
        } else {
            self.physical_settings(ui, l);
        }
        integer(
            ui,
            tr(
                l,
                "First frame (0-based)",
                "起始帧（从 0 计）",
                "Première image (dès 0)",
                "Erstes Bild (ab 0)",
                "Перший кадр (від 0)",
            ),
            &mut self.start,
            0,
            u32::MAX,
        );
        integer(
            ui,
            tr(l, "Stride", "帧间隔步数", "Pas", "Schrittweite", "Крок"),
            &mut self.stride,
            1,
            u32::MAX,
        );
        self.end_frame(ui, l);
        (self.bundled || !self.interval.is_empty())
            && self.axes.iter().all(|v| !v.trim().is_empty())
    }

    fn physical_settings(&mut self, ui: &mut Ui, l: UiLang) {
        ui.horizontal_wrapped(|ui| {
            let id = ui
                .label(tr(
                    l,
                    "ps per input frame",
                    "原轨迹帧间隔（ps）",
                    "ps par image",
                    "ps je Eingabebild",
                    "пс на вхідний кадр",
                ))
                .id;
            ui.add(egui::TextEdit::singleline(&mut self.interval).desired_width(96.))
                .labelled_by(id);
        });
        ui.checkbox(
            &mut self.pbc,
            tr(
                l,
                "PBC · orthorhombic minimum image",
                "周期边界 · 正交盒最小镜像",
                "Périodicité · image minimale orthorhombique",
                "Periodisch · orthorhombisches Minimalbild",
                "Періодичність · ортогональний мінімальний образ",
            ),
        );
    }

    fn end_frame(&mut self, ui: &mut Ui, l: UiLang) {
        let mut limit = self.stop.is_some();
        ui.horizontal_wrapped(|ui| {
            let check = ui.checkbox(
                &mut limit,
                tr(
                    l,
                    "Stop before frame",
                    "结束帧（不含）",
                    "Arrêt avant l’image",
                    "Stopp vor Bild",
                    "Зупинити перед кадром",
                ),
            );
            if check.changed() {
                self.stop = limit.then_some(self.start.saturating_add(1000));
            }
            if let Some(end) = &mut self.stop {
                ui.add(DragValue::new(end).range(1..=u32::MAX))
                    .labelled_by(check.id);
            }
        });
    }
}

fn integer(ui: &mut Ui, label: &str, value: &mut u32, min: u32, max: u32) {
    ui.horizontal_wrapped(|ui| {
        let id = ui.label(label).id;
        ui.add(DragValue::new(value).range(min..=max))
            .labelled_by(id);
    });
}

impl Tools {
    pub(super) fn surface_form(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        let task = self.options.task;
        if matches!(task, Task::External | Task::Frames) {
            ui.checkbox(
                &mut self.options.surface.bundled,
                tr(
                    l,
                    "Use bundled rotor PDB and XTC",
                    "使用内置转子 PDB 和 XTC",
                    "Utiliser les PDB et XTC intégrés",
                    "Mitgelieferte Rotor-PDB und XTC nutzen",
                    "Використати вбудовані PDB та XTC роторів",
                ),
            );
            if !self.options.surface.bundled {
                self.browse(ui, l, Picker::Pdb, "PDB");
                self.browse(ui, l, Picker::External, "XTC / TRR / DCD");
            }
        }
        let s = &mut self.options.surface;
        let files = s.bundled || (!s.pdb.is_empty() && !s.trajectory.is_empty());
        match task {
            Task::Coverage => {
                coverage(ui, l, s);
                true
            }
            Task::External => s.external(ui, l) && files,
            Task::Rotors => {
                ui.label(tr(l,"Independent draws from a synthetic five-site model. Frame numbers have no physical time scale.",
                    "五位点模型的独立抽样。帧序号不代表物理时间。",
                    "Tirages indépendants d’un modèle à cinq sites. Sans échelle de temps physique.",
                    "Unabhängige Stichproben aus einem Modell mit fünf Zentren. Keine physikalische Zeitskala.",
                    "Незалежні вибірки з п’ятицентрової моделі без фізичної шкали часу."));
                integer(
                    ui,
                    tr(l, "Seed", "种子", "Graine", "Startwert", "Зерно"),
                    &mut s.seed,
                    0,
                    u32::MAX,
                );
                integer(
                    ui,
                    tr(l, "Frames", "构型数", "Images", "Bilder", "Кадри"),
                    &mut s.count,
                    1000,
                    200000,
                );
                ui.weak("PDB  +  XTC  +  CSV  +  JSON");
                true
            }
            Task::SurfaceCheck => {
                ui.label(tr(
                    l,
                    "Compare the current rotor grid to the discrete Boltzmann distribution.",
                    "将当前转子网格与离散玻尔兹曼分布比较。",
                    "Comparer la grille à la distribution de Boltzmann discrète.",
                    "Rotorgitter mit der diskreten Boltzmann-Verteilung vergleichen.",
                    "Порівняти ґратку з дискретним розподілом Больцмана.",
                ));
                ui.horizontal(|ui| {
                    let id = ui.label("TV ≤").id;
                    ui.add(
                        DragValue::new(&mut s.threshold)
                            .speed(0.001)
                            .range(0.0..=1.),
                    )
                    .labelled_by(id);
                });
                current(ui, l, s)
            }
            Task::Frames => {
                ui.label(tr(l,"Use the original files for the current 2D profile. Select populated regions A and B first.","使用当前二维结果对应的原始文件。请先选中有样本的 A、B 区域。","Utilisez les fichiers d’origine et deux régions A et B peuplées.","Originaldateien und zwei belegte Bereiche A und B verwenden.","Використайте вихідні файли та дві заповнені області A і B."));
                ui.weak("A.pdb  +  B.pdb  +  frames.json");
                current(ui, l, s) && files
            }
            _ => unreachable!(),
        }
    }
}

fn coverage(ui: &mut Ui, l: UiLang, s: &mut Surface) {
    ui.label(tr(l,"Run independent rotor ensembles. Count how often the 95% bootstrap interval contains the known ΔF.",
        "独立抽取多组转子构型，统计 95% 自助法置信区间覆盖理论 ΔF 的次数。",
        "Simuler des ensembles de rotors indépendants. Compter les intervalles bootstrap à 95 % contenant le ΔF théorique.",
        "Unabhängige Rotorstichproben erzeugen. Wie oft liegt das bekannte ΔF im 95-%-Bootstrap-Intervall?",
        "Згенерувати незалежні ансамблі роторів і підрахувати 95% бутстреп-інтервали, що містять теоретичну ΔF."));
    integer(
        ui,
        tr(
            l,
            "Independent seeds",
            "独立种子数",
            "Graines indépendantes",
            "Unabhängige Startwerte",
            "Незалежні зерна",
        ),
        &mut s.seeds,
        1,
        100,
    );
    integer(
        ui,
        tr(
            l,
            "Frames per seed",
            "每个种子的构型数",
            "Images par graine",
            "Bilder je Lauf",
            "Кадрів на запуск",
        ),
        &mut s.study_frames,
        1000,
        200000,
    );
    integer(
        ui,
        tr(
            l,
            "Bootstrap replicates",
            "自助重采样次数",
            "Réplications bootstrap",
            "Bootstrap-Wiederholungen",
            "Бутстреп-повтори",
        ),
        &mut s.bootstrap,
        50,
        1000,
    );
    ui.weak("coverage.json  +  seeds.csv  +  protocol.json");
}

fn current(ui: &mut Ui, l: UiLang, s: &Surface) -> bool {
    if s.profile.is_none() {
        ui.weak(tr(
            l,
            "Run the 2D analysis with current settings first.",
            "请先按当前设置执行二维分析。",
            "Exécutez d’abord l’analyse 2D avec les réglages actuels.",
            "Zuerst die aktuelle 2D-Analyse ausführen.",
            "Спершу виконайте 2D-аналіз із поточними параметрами.",
        ));
        return false;
    }
    true
}

#[cfg(test)]
mod tests;
