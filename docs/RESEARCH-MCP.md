# HIVE results in MCP · 用 MCP 只读查询科研结果

Ask a local MCP client to compare replica warnings, bond order and S(k). The server only reads existing result bundles. It cannot run simulations, start a shell, modify files or accept a request for an arbitrary path.

本地 MCP 客户端可以跨种子比较采样误差、键取向序与结构因子。插件仅读取已有结果包。没有运行模拟、执行命令、写文件或按任意路径读取内容的工具。

## Connect · 连接方式

Use Python 3.12 on macOS or Linux, or a Linux environment in WSL. A client starts the process over [stdio](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#stdio). There is no HTTP listener. The [official Python SDK](https://pypi.org/project/mcp/1.30.0/) is an optional [MIT-licensed dependency](https://github.com/modelcontextprotocol/python-sdk).

在虚拟环境中安装 SDK。以下测试会用真实客户端启动临时服务，查询测试包后退出，不会注册插件。

```bash
python -m pip install mcp==1.30.0
python -m unittest discover -s tools -p 'test_research_mcp.py' -v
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
| `list_studies()` | Seeds, settings, `sk_start_step`, `sk_window_mode`, config hash and OpenMM check · 种子、参数、S(k) 窗口、配置哈希与 OpenMM 核对结果 |
| `sampling_diagnostics(study, column=None)` | [Sampling](SAMPLING.md) windows, g, effective counts, SEM, R̂ and warnings for a chosen observable or across all diagnosed observables · 单观测量或全部观测量的采样窗口、误差与诊断 |
| `thermo_curve(study, seed)` | Thermodynamic time-series rows (`step`, `time`, energies, `temperature`, `msqv`, `pressure`, per-species `*_msqv`) · 逐行热力学时间序列 |
| `seed_summary(study, seed)` | Allowlisted provenance, native summary stats, `ExportCaveats` and OpenMM error magnitudes (`passed`, `max_abs_force_error`, `max_abs_energy_error`, `signal_frames`, `reason`) · 白名单溯源、统计摘要、原生警示与 OpenMM 误差幅度 |
| `order_summary(study)` | Post-`t0` bond-order ensemble mean, SEM, R̂, warnings and `qualified_fraction` range from `diagnostics.json` · 平衡后键序系综均值、SEM、R̂、警告与合格比例范围 |
| `order_curve(study, seed)` | [Bond order](LOCAL-ORDER.md) by step, with qualifying fraction · 逐帧序参量与合格比例 |
| `structure_factor(study, seed)` | [S(k)](SCATTERING.md) shells, mode and frame counts over the bundle's post-equilibration window · 平衡后窗口的波数分组、模式数、帧数与强度 |

Check `openmm_passed` before interpreting a study, and call `seed_summary` for exact force/energy error magnitudes and native caveats. False flags disagreement with the independent force check, and null means unchecked. Compare `config_sha256` to identify matching input files.

List and curve tools accept `limit` (1–50) and `offset` (0–1,000,000). Continue at `next_offset` until null. Null measurements mean unavailable (including multi-observable fields on legacy `hive-research/1` bundles). Check [sampling](SAMPLING.md) warnings before interpreting curves. A peak in a short trajectory alone cannot establish a phase transition.

先核对 `config_sha256` 是否对应同一份输入文件，并查看 `openmm_passed` 与 `seed_summary`。false 表示独立力场核对未通过，null 表示没有核对。列表与曲线每页 1–50 项。将返回的 `next_offset` 作为下一次的 `offset`，直到它为 null。缺失值不等于零（旧版单列研究包的多观测量字段返回 null）。短轨迹的峰值不能单独证明相变。

## Scope · 读取范围

- The parent is fixed at launch. Use direct, non-hidden child names (1–128 letters, digits, underscore, hyphen, internal spaces or dots). All study and file lookups use [directory descriptors](https://docs.python.org/3/library/os.html#os.supports_dir_fd) and reject symbolic links. Selected files must be single-link regular files.
- A listed study needs a `hive-research/1` manifest, diagnostics and the three CSVs for each of 1–64 distinct seeds. JSON is limited to 1 MiB per file, CSV to 64 MiB. The server projects only allowlisted fields from `manifest.json`, `diagnostics.json`, `seed-N.json`, and optional `seed-N-openmm.json` (never exposing raw command paths or unexpected keys), and reads numeric pages from `seed-N.csv`, `seed-N-order.csv`, and `seed-N-sk.csv`. Listing checks file layout, without verifying scientific correctness or hashes.
- 只开放启动时指定目录的直接子目录，拒绝隐藏路径、符号链接、存在硬链接的文件及特殊设备。每包支持 1–64 个种子，单份 JSON 上限 1 MiB，单份 CSV 上限 64 MiB。列出结果仅代表文件布局符合要求。请单独核验文件完整性与科学结论。
