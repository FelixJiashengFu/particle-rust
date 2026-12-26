# Bilingual user guide · 双语使用手册

Edit [the Chinese edition](../../docs/USER-GUIDE.zh-CN.md) and [the English edition](../../docs/USER-GUIDE.en.md) in matching chapter order. Keep historical numerical results attributed to the version that produced them. The headings, cover and running version are generated from the Cargo workspace version. Run examples in a clean directory and supply a screenshot for each language when the interface changes.

在两份 Markdown 中同步编写操作步骤，保持章节层级与顺序一致。新功能请写明入口、适用条件、参数、预期结果和限制。更新界面后补齐对应语言的截图。发布流程负责校验与排版，不会从源码推测操作说明或生成未经验证的科学结论。

## Local checks

Run in the repository root with Python 3.12. The font files are already in the repository. No external font or Typst package download is required after installation.

```sh
python -m pip install -r .github/manual/requirements.txt
python -m unittest discover -s .github/manual -p 'test_*.py' -v
python .github/manual/build.py --out-dir out/guide
python .github/manual/build.py --out-dir out/guide --verify-only
```

Without `--out-dir`, the build updates the three files in `docs/`. The first heading of each Markdown guide must start with `# Particle/Dance vX.Y.Z`. Only this marker changes automatically in the source. Use headings through level four, lists, code blocks, short tables with two to four columns, local screenshots and relative or HTTPS links. Unrecognized elements, missing images and very long example lines fail the build. Check the PDF visually after substantial edits.

## What runs on GitHub

1. Pull requests to main run [guide.yml](../workflows/guide.yml). It checks both guides against native command names, Studio launch flags, optional study task labels, Python entry points and preset IDs. It renders with repository fonts, verifies the bilingual outline, chapter links, version on every page and text coverage, then uploads an artifact. These checks can detect absent entries. Correct procedures still require review.
2. Every main push runs [guide-sync.yml](../workflows/guide-sync.yml). Generation is read-only. A separate write job commits only the PDF and the two versioned sources if needed. It skips an outdated revision and never force-pushes. The repository token must have permission to update main. A manual run on main can retry.
3. [release.yml](../workflows/release.yml) renders once from the requested tag. A mismatched tag or incomplete manual stops the release. All four archive builds and the standalone download consume the same artifact. The publishing job compares every packaged PDF and Markdown file with that artifact before generating SHA256SUMS.txt. Release builds never rely on a later main commit. Previously published tags are left intact.

The [latest standalone PDF](https://github.com/FelixJiashengFu/particle-rust-dance/releases/latest/download/Particle-Dance-User-Guide.pdf) tracks the latest formal release. The [main PDF](../../docs/Particle-Dance-User-Guide.pdf) follows development.
