# HIVE results in MCP · 用 MCP 只读查询科研结果

Ask a local MCP client to compare replica warnings, bond order and S(k). The server only reads existing result bundles. It cannot run simulations, start a shell, modify files or accept a request for an arbitrary path.

本地 MCP 客户端可以跨种子比较采样误差、键取向序与结构因子。插件仅读取已有结果包。没有运行模拟、执行命令、写文件或按任意路径读取内容的工具。

## Connect · 连接方式

Use Python 3.12 on macOS or Linux, or a Linux environment in WSL. A client starts the process over [stdio](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#stdio). There is no HTTP listener. The [official Python SDK](https://pypi.org/project/mcp/1.30.0/) is an optional [MIT-licensed dependency](https://github.com/modelcontextprotocol/python-sdk).

在虚拟环境中安装 SDK。以下测试会用真实客户端启动临时服务，查询测试包后退出，不会注册插件。

```bash
python -m pip install mcp==1.30.0
python -m unittest discover -s tests/python -p 'test_research_mcp.py' -v
```

For [Codex](https://developers.openai.com/codex/mcp/), a trusted project's `.codex/config.toml` can include this example. Replace all three paths with absolute paths. Point `--root` to a **dedicated parent directory** containing one subdirectory per study, such as `/data/hive/lj-a/manifest.json` and `/data/hive/lj-b/manifest.json`. Only connect clients that may receive the study names, selected metadata and numerical results. A client may send tool responses to its model provider.

把三个绝对路径分别替换为虚拟环境的 Python、项目脚本、研究结果的**专用父目录**。例如结果位于 `/data/hive/lj-a/manifest.json`，则根目录填 `/data/hive`。仅向可信客户端开放允许共享的数据。客户端可能把查询结果发送给其模型服务商。

```toml
[mcp_servers.hive_research]
command = "/path/to/venv/bin/python"
args = ["-I", "-B", "/path/to/particle-rust/tools/research_mcp.py", "--root", "/data/hive"]
```

## Ask · 示例

> 列出 HIVE 研究包，在 lj-a 中对比不同种子的有效样本数、误差和副本一致性。保留所有警告。查看第一个种子的局部与全局序、合格位点比例和 S(k) 主峰。检查是否翻完所有结果页，并说明数据是否足以支持相变判断。

| Tool | Result · 结果 |
| --- | --- |
| `list_studies()` | Study kind (`research`, `sweep`, `lab`), seeds, settings, config hash and OpenMM check. `skipped` names the folders that could not be read, each with a reason code · 研究类型、种子、参数、配置哈希与 OpenMM 核对结果；`skipped` 列出无法读取的文件夹及原因代码 |
| `study_conditions(study)` | Paginated condition parameters, three-state `equilibration_status` (`equilibrated`, `inconclusive`, `not_equilibrated`, or `null` on legacy bundles), power diagnostics, and observable summaries across `sweep`, `lab`, and `research` bundles. Optional filters: `param_filters` (exact or `{"min", "max"}`), `equilibration_status` (string or list), `caveat_filter` (`canonical_fluctuations`, `any_drift_significant`), `observables` projection, `sort_by` (parameter, observable mean, or `param:`/`observable:` prefix; `null` placed last), and `sort_order` (`asc`/`desc`, default `asc`); returns `matched_conditions` alongside `total_conditions` · 分页返回多条件参数、三态平衡状态（`equilibrated`/`inconclusive`/`not_equilibrated`，旧包为 `null`）、功效诊断与可观测量统计；支持按参数（精确或 `{"min", "max"}`）、平衡状态、警示标志筛选，按参数或观测量均值排序（缺失值置后）及投影指定观测量，并返回 `matched_conditions` 与 `total_conditions` |
| `paired_comparison(study, baseline, candidate, metric)` | Matched-seed deltas, SEM, exact two-sided sign test, and caveats (`inconclusive_conditions`, `not_equilibrated_conditions`, `flagged_conditions[].equilibration_status` for `lab`) · 同种子配对差值、标准误、精确双侧符号检验及平衡状态警示（区分 `inconclusive` 与 `not_equilibrated`） |
| `sampling_diagnostics(study, column=None)` | [Sampling](SAMPLING.md) windows, g, effective counts, SEM, R̂ and warnings for a chosen observable or across all diagnosed observables, up to 50 conditions per page with `total_conditions` · 单观测量或全部观测量的采样窗口、误差与诊断；每页最多 50 个条件，并返回 `total_conditions` |
| `thermo_curve(study, seed)` | Thermodynamic time-series rows (`step`, `time`, energies, `temperature`, `msqv`, `pressure`, `volume` at constant pressure, per-species `*_msqv`). Optional `min_step`, `max_step`, `min_time`, `max_time`, `stride` (default `1`), and `columns` projection; returns `total_rows` and `matched_rows` · 逐行热力学时间序列，恒压时含 `volume`；支持 `min_step`/`max_step`、`min_time`/`max_time` 窗口、步长抽样 `stride`（默认 `1`）与列投影 `columns`，并返回 `total_rows` 与 `matched_rows` |
| `seed_summary(study, seed)` | Allowlisted provenance, native summary stats, `ExportCaveats`, OpenMM error magnitudes (`passed`, `max_abs_force_error`, `max_abs_energy_error`, `signal_frames`, `reason`), and for `lab` studies condition-level `equilibration.status` plus `equilibration.observable_summaries` (`temperature`, `potential_per_site`: `rhat`, `rhat_bulk`, `rhat_folded`, `max_abs_drift_z`, `min_n_eff`, `mean_g`, `any_drift_significant`, `warnings`) alongside per-seed fields · 白名单溯源、统计摘要、原生警示、OpenMM 误差幅度，以及 `lab` 研究包的三态平衡状态与条件级观测量汇总（`rhat`、`max_abs_drift_z`、`min_n_eff`、`mean_g` 等） |
| `order_summary(study)` | Post-`t0` bond-order ensemble mean, SEM, R̂, warnings and `qualified_fraction` range from `diagnostics.json` · 平衡后键序系综均值、SEM、R̂、警告与合格比例范围 |
| `order_curve(study, seed)` | [Bond order](LOCAL-ORDER.md) by step or time, with qualifying fraction. Optional `min_step`, `max_step` (CSV-backed research bundles), `min_time`, `max_time`, `stride` (default `1`), and `columns` projection; returns `total_rows` and `matched_rows` · 逐帧序参量与合格比例；支持 `min_step`/`max_step`（CSV 研究包）、`min_time`/`max_time`、`stride`（默认 `1`）与 `columns`，并返回 `total_rows` 与 `matched_rows` |
| `structure_factor(study, seed)` | [S(k)](SCATTERING.md) shells or lab `modes.csv` over the bundle's post-equilibration window. Optional `min_k`, `max_k` (shell `k_mean`, sweep `q`, or lab mode `\|k\|`), `min_step`, `max_step` (lab `modes.csv`), `stride` (default `1`), and `columns` projection; returns `total_rows` and `matched_rows` · 平衡后窗口的波数分组或 `lab` 的 `modes.csv`；支持 `min_k`/`max_k`、`min_step`/`max_step`（仅 `modes.csv`）、`stride`（默认 `1`）与 `columns`，并返回 `total_rows` 与 `matched_rows` |

Check `openmm_passed` before interpreting a study, and call `seed_summary` for exact force/energy error magnitudes and native caveats. False flags disagreement with the independent force check, and null means unchecked. Compare `config_sha256` to identify matching input files.

List, condition, diagnostics, and curve tools accept `limit` (1–50) and `offset` (0–1,000,000). Continue at `next_offset` until null. `study_conditions` reports `total_conditions` and `matched_conditions`; curve tools report `total_rows` (full series length) and `matched_rows` (post-filter, post-stride length). Use `min_step` with `t0_step` or `common_start_step` from `sampling_diagnostics` to inspect post-equilibration windows directly. Invalid query arguments (non-finite bounds, inverted ranges, `stride <= 0`, or unknown column/observable/sort names) fail closed with a `ValueError`. Null measurements mean unavailable, including multi-observable fields for legacy single-column bundles. Check [sampling](SAMPLING.md) warnings before interpreting curves. For `hive-study/2` bundles without `diagnostics.json`, `sampling_diagnostics` returns `status: "unavailable"` (`reason: "diagnostics_not_run"`). Run `python tools/research.py diagnose <dir>` to attach per-condition diagnostics. A peak in a short trajectory alone cannot establish a phase transition.

先核对 `config_sha256` 是否对应同一份输入文件，并查看 `openmm_passed` 与 `seed_summary`。false 表示独立力场核对未通过，null 表示没有核对。列表、条件、采样诊断与曲线每页 1–50 项，偏移范围 0–1,000,000。将返回的 `next_offset` 作为下一次的 `offset`，直到它为 null。`study_conditions` 返回 `total_conditions` 与 `matched_conditions`，曲线工具返回 `total_rows` 与 `matched_rows`；可直接将 `sampling_diagnostics` 的 `t0_step` 或 `common_start_step` 传入 `min_step` 定位平衡后窗口。非法筛选参数（非有限数、反向区间、`stride <= 0` 或未知列名/观测量名）会直接报错拒绝。缺失值不等于零（旧版单列研究包的多观测量字段返回 null）。短轨迹的峰值不能单独证明相变。

### Skipped folders and failed runs · 被跳过的文件夹与失败的运行

| Reason · 原因代码 | Meaning · 含义 |
| --- | --- |
| `no_manifest` | No `manifest.json`: an unfinished study such as `sweep.partial`, or another folder · 没有 `manifest.json`，可能是未完成的研究（如 `sweep.partial`）或其他文件夹 |
| `missing_file`, `invalid_file` | A listed file is absent, empty, a link, or not a regular file · 清单中的文件缺失、为空、是链接或不是普通文件 |
| `file_too_large` | A file exceeds the limits below · 文件超出下述上限 |
| `invalid_bundle`, `unsupported_schema` | The manifest does not follow a supported format · 清单不符合受支持的格式 |
| `symbolic_link`, `invalid_name`, `no_permission` | The folder is a link, has characters outside the allowed ones, or cannot be opened · 文件夹是链接、名称含不允许的字符，或无权打开 |

A sweep leaves out a condition when one of its runs failed, so condition numbers can have gaps. `list_studies` and `study_conditions` list these runs in `failed_runs`, and a tool asked for such a condition answers, for example, "condition 1 was left out because 1 of its runs failed (seed 5)". The recorded error text can contain local paths. It stays in `sweep_summary.json` and is not sent.

参数扫描中只要有一次运行失败，该条件就不计入结果，因此条件编号可能不连续。`list_studies` 与 `study_conditions` 在 `failed_runs` 中列出这些运行；查询此类条件时，工具会说明哪些种子失败。错误原文可能含本机路径，只保留在 `sweep_summary.json` 中，不会发送。

Long lists are cut, and the full length is added as `<name>_total`: 64 seeds, axis values, failed runs, runs per condition or matched pairs, and 128 entries per list of caveats. Statistics always cover every seed. When the runs of a condition are cut, `run_warnings` still counts the warnings of all of them. One `paired_comparison` takes at most 256 candidate conditions, so pass `candidates` for a larger grid. The adjusted p-values of a call cover only the comparisons of that call. To adjust over the whole grid, run `particle-hive-rs paired-sweep <dir> --baseline 0 --all-conditions --metric <path>`.

较长的列表会截断，并以 `<名称>_total` 给出完整长度：种子、扫描轴取值、失败运行、每个条件的运行以及配对各列出 64 项，每个警示列表 128 项。统计量始终使用全部种子。条件的运行列表被截断时，`run_warnings` 仍统计所有运行的警告。单次 `paired_comparison` 最多比较 256 个候选条件，更大的网格请用 `candidates` 分批查询。校正后的 p 值只覆盖当次调用中的比较；如需对整个网格统一校正，请运行 `particle-hive-rs paired-sweep <dir> --baseline 0 --all-conditions --metric <path>`。

## Scope · 读取范围

- The parent is fixed at launch. Use direct, non-hidden child names (1–128 letters, digits, underscore, hyphen, internal spaces or dots). All study and file lookups use [directory descriptors](https://docs.python.org/3/library/os.html#os.supports_dir_fd) and reject symbolic links. Selected files must be single-link regular files.
- A listed study needs either a legacy `hive-research/1` manifest (with diagnostics and the three CSVs per seed) or a unified `hive-study/2` manifest (`sweep`, `lab`, or `research`) with its required local artifacts. A study may have 10,000 seeds, 10,000 values per axis and 100,000 runs, as many as the `sweep` command accepts. Files that cover a whole study (`manifest.json`, `diagnostics.json`, `ro-crate-metadata.json`, `sweep_summary.json`, `sweep_table.csv`, `study.json`, the HTML report) are limited to 512 MiB, the summary of one run to 16 MiB, other JSON files to 1 MiB, and other CSV files to 64 MiB. A longer thermodynamic table of a sweep stops only `thermo_curve` for that run. Trajectories may have any size because the server does not read them. A grid of 10,000 conditions, the most one sweep accepts with up to three species, wrote a `sweep_summary.json` of 488 MB with preset 16, and one query of it took up to 20 s on an Apple M2. The names of skipped folders are sent to the client too, so keep the parent directory dedicated to results. The server reads only allowlisted values from native summaries and optional OpenMM results. Listing checks file layout without verifying scientific correctness or hashes. Verify checksums separately with `python tools/research.py verify <dir>`.
- 只开放启动时指定目录的直接子目录，拒绝隐藏路径、符号链接、存在硬链接的文件及特殊设备。支持 `hive-research/1` 与 `hive-study/2`（`sweep`、`lab`、`research`）研究包。每包最多 10,000 个种子、每轴 10,000 个取值、共 100,000 次运行，与 `sweep` 命令一致。覆盖整个研究的文件（`manifest.json`、`diagnostics.json`、`ro-crate-metadata.json`、`sweep_summary.json`、`sweep_table.csv`、`study.json` 与 HTML 报告）上限 512 MiB，单次运行的汇总 16 MiB，其他 JSON 1 MiB，其他 CSV 64 MiB。扫描中某次运行的热力学表超过上限时，仅该次运行的 `thermo_curve` 不可用；服务器不读取轨迹，因此轨迹大小不限。单次扫描最多 10,000 个条件（不超过三种粒子时），用 16 号预设实测 `sweep_summary.json` 为 488 MB，在 Apple M2 上单次查询最长约 20 秒。被跳过的文件夹名称也会发送给客户端，请让该父目录只存放研究结果。列出结果仅代表文件布局符合要求，请单独核验文件完整性与科学结论。
