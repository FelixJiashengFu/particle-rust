//! Display translations mirror the offline report. Exported data stays language-neutral.
use crate::ui::i18n::UiLang;

pub(super) fn status(lang: UiLang, text: &str) -> String {
    if lang != UiLang::Zh {
        return text.into();
    }
    match text {
        "estimated" => "已估计",
        "single_cell" => "单电芯",
        "unaligned_cycles" => "周期未对齐",
        "collective" => "集体项",
        "self" => "自项",
        "disabled" => "未启用",
        "non_declining" => "未衰减",
        "poor_fit_or_backtest" => "拟合或回测不佳",
        "outside_horizon" => "超出范围",
        "already_observed" => "已有观测",
        "too_few_samples" => "样本不足",
        "projected" => "已外推",
        _ => text,
    }
    .into()
}

const WARNINGS: &[(&str, &str)] = &[
    ("CE above 100%. Check charge/discharge pairing and integration.", "库仑效率超过 100%。请检查充放电配对及积分。"),
    ("capacity rose above threshold after first detection. Inspect the raw trace.", "首次越线后容量曾回升至阈值以上，请检查原始曲线。"),
    ("different observation schedules. Kaplan–Meier curve omitted.", "检查周期未对齐，跳过 Kaplan–Meier 曲线。"),
    ("replicate counts vary by cycle. Compare matching cells and visits.", "各周期样本量不同，请按相同电芯和周期对比。"),
    ("Linear projections assume unchanged fade. A later knee can invalidate them.", "线性外推假设衰减速率保持不变，后期若出现拐点则可能失效。"),
    ("No gas readings. Only ideal hydrogen and ideal specific energy are available.", "缺少气量读数，仅可计算理论产量和理论单位电耗。"),
    ("No net H2 collected. Measured specific energy is undefined.", "未收集到净增氢气，实测单位电耗无定义。"),
    ("Apparent Faradaic efficiency exceeds 100%. Check gas calibration, timing and cell count.", "表观法拉第效率超过 100%，请核对气量标定、采样时间和串联电解槽数。"),
    ("multiple sites can be closest to zero within the bounds.", "在给定误差范围内，有多个位点的吸附自由能可能最接近零。"),
    ("A zero sensitivity bound holds the site's descriptor fixed. Accuracy is unknown.", "敏感性范围为零仅表示该项固定，精度未知。"),
    ("Overlapping time origins and lag values are correlated. Compare independent seeds and box sizes.", "重叠的时间原点和时延数据存在相关性。请比较不同独立种子和盒子尺寸。"),
    ("Reduced-unit fits require a diffusive regime. They do not predict battery cycle life.", "约化单位拟合要求体系进入扩散区间，无法直接预测电池循环寿命。"),
    ("Fewer than ten time origins at the last selected lag.", "最后一个选定时延的时间原点不足十个。"),
    ("Requested stop exceeds the last available lag. Fit uses sampled lags only.", "窗口上限超出数据范围，仅拟合已有时延。"),
    ("a nonpositive slope prevents a stable positive transport estimate.", "斜率非正，无法获得稳定的正输运估计。"),
    ("weak or undefined linear fit. Inspect the selected lag range.", "线性拟合较弱或无定义，请检查时延范围。"),
    ("changing the window shifts the slope by more than 20%.", "改变拟合窗口导致斜率变动超过 20%。"),
];

fn ce_counts(text: &str) -> Option<(usize, usize)> {
    let (available, total) = text
        .strip_prefix("CE is available for ")?
        .strip_suffix(" observations.")?
        .split_once(" of ")?;
    Some((available.parse().ok()?, total.parse().ok()?))
}

pub(super) fn warning(lang: UiLang, text: &str) -> String {
    if lang != UiLang::Zh {
        return text.into();
    }
    // Split at the last separator so user labels containing colons stay intact.
    let (prefix, message) = text.rsplit_once(": ").unwrap_or(("", text));
    let translated = if let Some((available, total)) = ce_counts(message) {
        format!("共 {total} 条记录，其中 {available} 条可计算库仑效率。")
    } else if let Some((_, zh)) = WARNINGS.iter().find(|(en, _)| *en == message) {
        (*zh).to_owned()
    } else {
        return text.into();
    };
    if prefix.is_empty() {
        translated
    } else {
        format!("{prefix}: {translated}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warning_labels_and_counts_survive_translation() {
        let text = "group: A1: CE is available for 2 of 12 observations.";
        assert_eq!(
            warning(UiLang::Zh, text),
            "group: A1: 共 12 条记录，其中 2 条可计算库仑效率。"
        );
        assert_eq!(warning(UiLang::En, text), text);
        let other = "A1: CE is available for ? of 12 observations.";
        assert_eq!(warning(UiLang::Zh, other), other);
        assert_eq!(
            warning(
                UiLang::Zh,
                "B: No net H2 collected. Measured specific energy is undefined."
            ),
            "B: 未收集到净增氢气，实测单位电耗无定义。"
        );
    }

    #[test]
    fn status_fallback_and_report_vocabulary() {
        assert_eq!(status(UiLang::Zh, "unaligned_cycles"), "周期未对齐");
        assert_eq!(status(UiLang::Zh, "poor_fit_or_backtest"), "拟合或回测不佳");
        assert_eq!(status(UiLang::En, "single_cell"), "single_cell");
        assert_eq!(status(UiLang::Zh, "unknown"), "unknown");
        let report = include_str!("../../../../../tools/energy_lab/report.html");
        for &(en, zh) in WARNINGS {
            assert!(report.contains(en) && report.contains(zh));
            assert_eq!(warning(UiLang::Zh, en), zh);
        }
    }
}
