use super::{display, num, rows, theme, tr, Bin, Ui, UiLang, Value};

pub(super) fn bootstrap(ui: &mut Ui, l: UiLang, profile: &Value, bins: &[Bin]) {
    let bs = &profile["bootstrap"];
    let Some(i) = bs["reference_bin"].as_u64() else {
        return;
    };
    let fixed = tr(
        l,
        "Fixed reference",
        "固定基准",
        "Référence fixe",
        "Feste Referenz",
        "Стала опора",
    );
    let blocks = tr(
        l,
        "Block size",
        "块长",
        "Taille de bloc",
        "Blockgröße",
        "Розмір блока",
    );
    let used = tr(
        l,
        "Usable draws",
        "有效副本",
        "Tirages valides",
        "Gültige Ziehungen",
        "Дійсні вибірки",
    );
    let x = display(bins.get(i as usize).map(|b| b.center));
    ui.weak(format!(
        "95% bootstrap   ·   {blocks} {}   ·   {used} {} / {}   ·   {fixed} CV {x}",
        bs["block_size"], bs["solved_with_reference"], bs["requested"]
    ));
}

fn warning(l: UiLang, id: &str) -> &'static str {
    match id {
        "weak_peak_support" => tr(
            l,
            "A minimum relies on <20 samples or one window. Check tail weights.",
            "最低点样本不足 20 个或只来自一个窗口。请检查尾部权重。",
            "Minimum avec moins de 20 points ou une seule fenêtre. Vérifier les poids extrêmes.",
            "Minimum mit unter 20 Werten oder nur einem Fenster. Randgewichte prüfen.",
            "Мінімум має менше 20 відліків або одне вікно. Перевірте ваги на краях.",
        ),
        "low_adjacent_overlap" => tr(
            l,
            "Adjacent overlap below 0.10.",
            "相邻窗口重叠度低于 0.10。",
            "Recouvrement inférieur à 0,10.",
            "Überlappung unter 0,10.",
            "Перекриття нижче 0,10.",
        ),
        "internal_sampling_gap" => tr(
            l,
            "Unsampled bins inside the profile.",
            "曲线内部有未采样的分箱。",
            "Classes vides dans le profil.",
            "Lücken im Profil.",
            "Прогалини у профілі.",
        ),
        "incomplete_bootstrap" => tr(
            l,
            "Some replicates failed or missed the fixed reference.",
            "部分重采样未求解或未覆盖固定基准。",
            "Certains tirages ont échoué ou manquent la référence.",
            "Einige Stichproben fehlen oder enthalten die Referenz nicht.",
            "Деякі вибірки не дали результату або не містять опори.",
        ),
        "missing_intervals" => tr(
            l,
            "Intervals omitted where fewer than 90% of draws were usable.",
            "有效副本低于 90% 的分箱不显示区间。",
            "Intervalle omis sous 90 % de tirages valides.",
            "Kein Intervall bei weniger als 90 % gültigen Ziehungen.",
            "Інтервали приховано за частки дійсних вибірок нижче 90 %.",
        ),
        "probability_underflow" => tr(
            l,
            "Some probabilities rounded to zero.",
            "部分概率下溢为零。",
            "Probabilités arrondies à zéro.",
            "Einige Wahrscheinlichkeiten auf null gerundet.",
            "Частину ймовірностей округлено до нуля.",
        ),
        _ => tr(
            l,
            "Review profile.json",
            "请检查 profile.json",
            "Vérifier profile.json",
            "profile.json prüfen",
            "Перевірте profile.json",
        ),
    }
}

pub(super) fn warnings(ui: &mut Ui, l: UiLang, profile: &Value) {
    for id in rows(&profile["warnings"]).iter().filter_map(Value::as_str) {
        ui.colored_label(theme::amber(), warning(l, id));
    }
}

fn status(ui: &mut Ui, l: UiLang, pass: &Value) {
    let (name, fg, bg) = match pass.as_bool() {
        Some(true) => (
            tr(l, "Passed", "通过", "Réussi", "Bestanden", "Пройдено"),
            theme::emerald(),
            theme::emerald_dim(),
        ),
        Some(false) => (
            tr(
                l,
                "Failed",
                "未通过",
                "Échec",
                "Fehlgeschlagen",
                "Не пройдено",
            ),
            theme::rose(),
            theme::rose_dim(),
        ),
        None => (
            tr(
                l,
                "No limits",
                "未设阈值",
                "Sans seuil",
                "Ohne Grenzwert",
                "Без порогів",
            ),
            theme::text_primary(),
            theme::wash(16),
        ),
    };
    theme::pill_badge(ui, name, fg, bg);
}

fn measured(ui: &mut Ui, name: &str, value: &Value, limit: &Value) {
    let unit = if name == "TV" { "" } else { " kBT" };
    let threshold = if limit.is_number() {
        format!(" / {}", display(num(limit)))
    } else {
        String::new()
    };
    ui.monospace(format!("{name}  {}{threshold}{unit}", display(num(value))));
}

pub(super) fn mbar(ui: &mut Ui, l: UiLang, mb: &Value) {
    let check = &mb["comparison"];
    ui.add_space(6.);
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(theme::plot_series(1), "PyMBAR");
        if check.is_object() {
            status(ui, l, &check["passed"]);
            measured(ui, "RMSE", &check["rmse_kbt"], &check["max_rmse_kbt"]);
            measured(ui, "TV", &check["total_variation"], &check["max_tv"]);
        }
        let gap = tr(
            l,
            "Overlap gap",
            "重叠矩阵谱隙",
            "Écart spectral",
            "Spektrallücke",
            "Спектральна щілина",
        );
        ui.label(format!(
            "{gap}   {}",
            display(num(&mb["overlap"]["spectral_gap"]))
        ));
    });
    let support = &check["supported"];
    if support.is_object() {
        let shifted = tr(
            l,
            "Aligned RMSE",
            "对齐后 RMSE",
            "RMSE ajustée",
            "Justierter RMSE",
            "Зіставлена RMSE",
        );
        ui.weak(format!(
            "Kish ESS ≥ {}    ·    {} / {}    ·    {shifted}  {} kBT",
            support["min_kish_ess"],
            support["bins"],
            check["occupied_bins"],
            display(num(&support["shifted_rmse_kbt"]))
        ));
    }
    if rows(&mb["bins"]).iter().any(|b| {
        num(&b["free_energy_kbt"]) == Some(0.) && num(&b["kish_ess"]).is_some_and(|e| e < 20.)
    }) {
        ui.colored_label(
            theme::amber(),
            tr(
                l,
                "PyMBAR minimum has Kish ESS below 20.",
                "PyMBAR 最低点的 Kish ESS 低于 20。",
                "Kish ESS sous 20 au minimum PyMBAR.",
                "Kish ESS am PyMBAR-Minimum unter 20.",
                "Kish ESS у мінімумі PyMBAR нижче 20.",
            ),
        );
    }
}

pub(super) fn analytic(ui: &mut Ui, l: UiLang, reference: &Value) {
    ui.add_space(6.);
    let title = tr(
        l,
        "Analytic · core bins",
        "解析参考 · 核心区间",
        "Analytique · zone centrale",
        "Analytisch · Kernbereich",
        "Аналітично · центр",
    );
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(theme::plot_series(2), title);
        status(ui, l, &reference["passed"]);
        let region = &reference["region_nm"];
        ui.label(format!(
            "{} … {} nm   ·   {} / {}",
            display(num(&region[0])),
            display(num(&region[1])),
            reference["supported_bins"],
            reference["core_bins"]
        ));
        measured(
            ui,
            "RMSE",
            &reference["rmse_kbt"],
            &reference["max_rmse_kbt"],
        );
    });
    let barrier = &reference["barrier"];
    if barrier.is_object() {
        let name = tr(
            l,
            "Barrier · measured / analytic",
            "势垒 · 实测 / 解析",
            "Barrière · mesurée / analytique",
            "Barriere · Messung / analytisch",
            "Бар’єр · вимір / теорія",
        );
        ui.label(format!(
            "{name}    {} / {} kBT",
            display(num(&barrier["observed_kbt"])),
            display(num(&barrier["reference_kbt"]))
        ));
    }
}
