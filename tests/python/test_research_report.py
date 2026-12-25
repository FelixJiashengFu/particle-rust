"""Check offline report linkage, CSP, 5-locale rendering, warning parity, and missing-data behavior."""

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401
from research_report import SUPPORTED_LOCALES, _links, _observable_rows, warning_text, write_report

REPO_ROOT = Path(__file__).resolve().parents[2]


class ResearchReportTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.directory = Path(td.name)
        self.diagnostics = dict(column="potential_energy", detect=True, runs=[], replicas=None)

    def add_run(self, seed, dim=2, missing=False):
        name = f"seed-{seed}"
        self.diagnostics["runs"].append(
            dict(
                file=name + ".csv",
                t0_step=0,
                n=8,
                retained=8,
                mean=1,
                g=None,
                n_eff=None,
                sem=None,
                warnings=["constant"],
            )
        )
        (self.directory / f"{name}.csv").write_text(
            "step,potential_energy\n" + "".join(f"{i},1\n" for i in range(8)), encoding="utf-8"
        )
        (self.directory / f"{name}-sk.csv").write_text("k_mean,s_k\n0.5,1\n", encoding="utf-8")
        key = "mean_abs_psi6" if dim == 2 else "mean_q6"
        with (self.directory / f"{name}-order.csv").open("w", encoding="utf-8") as f:
            print("step,dimensions,particles,cutoff,min_neighbors,qualified_fraction," + key, file=f)
            for step in (0, 3, 6):
                value = "0," if missing or step == 3 else "0.5,0.9"
                print(f"{step},{dim},12,2,3,{value}", file=f)

    def render(self, lang="en"):
        (self.directory / "diagnostics.json").write_text(json.dumps(self.diagnostics), encoding="utf-8")
        return write_report(self.directory, lang=lang).read_text(encoding="utf-8")

    def test_two_replicas_and_gaps(self):
        self.add_run(17)
        self.add_run(42)
        self.diagnostics["replicas"] = dict(
            rhat=1.61, common_start_step=2, warnings=["check_replica_agreement"]
        )
        page = self.render()
        self.assertIn('<html lang="en">', page)
        self.assertIn(
            "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
            page,
        )
        self.assertNotIn("script-src", page)
        self.assertIn("--hive-bg:", page)
        self.assertEqual(page.count('role="img"'), 4)
        self.assertIn("1.61", page)
        self.assertIn("Check replica agreement", page)
        self.assertIn("Constant series", page)
        self.assertIn("ψ₆", page)
        # A blank middle frame breaks the line into two disjoint points.
        self.assertIn("M90.00,108.00M510.00,108.00", page)
        self.assertIn('href="seed-42.gsd"', page)
        self.assertIn('href="seed-17-sk.csv"', page)
        self.assertIn('href="SHA256SUMS.txt"', page)
        self.assertNotIn("http", page.replace("http-equiv", ""))
        with self.assertRaises(FileExistsError):
            self.render()

    def test_openmm_reports_pass_fail_and_not_run(self):
        for seed in (17, 42, 73):
            self.add_run(seed, dim=3)
            if seed != 73:
                result = dict(
                    max_abs_force_error=0.000427,
                    max_abs_energy_error=0.4 if seed == 42 else 0.00011,
                    passed=seed == 17,
                )
                (self.directory / f"seed-{seed}-openmm.json").write_text(json.dumps(result), encoding="utf-8")
        self.diagnostics["replicas"] = dict(rhat=None, common_start_step=0, warnings=["constant"])
        page = self.render()
        self.assertIn("Seed 17 · PASS", page)
        self.assertIn("Seed 42 · FAIL", page)
        self.assertIn("Seed 73 · Not run", page)
        self.assertIn("0.000427", page)
        self.assertIn("0.00011", page)
        self.assertIn('href="seed-42-openmm.json"', page)
        self.assertNotIn('href="seed-73-openmm.json"', page)

    def test_no_qualified_bulk_sites(self):
        self.add_run(0, dim=3, missing=True)
        self.diagnostics["runs"][0]["warnings"].append("<script>bad()</script>")
        page = self.render()
        self.assertIn("No qualifying sites", page)
        self.assertIn("q₆", page)
        self.assertNotIn("<script>", page)
        self.assertIn("One run", page)

    def test_reject_unsafe_filenames_and_nonfinite_data(self):
        self.add_run(17)
        (run,) = self.diagnostics["runs"]
        run["file"] = "../seed-17.csv"
        with self.assertRaisesRegex(ValueError, "CSV name"):
            self.render()
        run["file"] = "seed-17.csv"
        run["mean"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.render()
        self.assertFalse((self.directory / "index.html").exists())

    def test_multi_observable_and_sk_window_caption(self):
        self.add_run(17, dim=3)
        self.add_run(42, dim=3)
        for seed in (17, 42):
            (self.directory / f"seed-{seed}-sk.csv").write_text(
                "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.1,0.2,0.15,3,6,12,3,1.42\n",
                encoding="utf-8",
            )
        self.diagnostics["column"] = "temperature"
        self.diagnostics["sk_start_step"] = 200
        self.diagnostics["sk_window_mode"] = "manual"
        self.diagnostics["warnings"] = ["short_sk_window"]
        self.diagnostics["replicas"] = dict(rhat=1.005, common_start_step=40, common_n=6, warnings=[])
        self.diagnostics["observables"] = {
            "potential_energy": dict(
                column="potential_energy",
                source="thermo",
                detect=True,
                runs=self.diagnostics["runs"],
                replicas=dict(rhat=1.005, common_start_step=40, common_n=6, warnings=[]),
            ),
            "mean_q6": dict(
                column="mean_q6",
                source="order",
                dimensions=3,
                detect=True,
                runs=[
                    dict(
                        file="seed-17-order.csv",
                        t0_step=0,
                        n=3,
                        retained=3,
                        mean=0.9,
                        g=None,
                        n_eff=None,
                        sem=None,
                        warnings=["short_tail"],
                    ),
                    dict(
                        file="seed-42-order.csv",
                        t0_step=0,
                        n=3,
                        retained=3,
                        mean=0.88,
                        g=None,
                        n_eff=None,
                        sem=None,
                        warnings=["short_tail"],
                    ),
                ],
                replicas=dict(rhat=None, common_start_step=0, common_n=3, warnings=["short_tail"]),
                ensemble_mean=0.89,
                ensemble_sem=0.01,
            ),
        }
        page = self.render()
        self.assertIn("Multi-observable summary", page)
        self.assertIn('<th scope="col" role="columnheader">Between-replica SEM</th>', page)
        self.assertIn('<th scope="col" role="columnheader">Pooled within-chain SEM</th>', page)
        self.assertIn("Between-replica SEM measures spread across replica means", page)
        self.assertIn("Pooled within-chain SEM combines per-seed SEMs", page)
        self.assertIn("mean_q6", page)
        self.assertIn("step ≥ 200", page)
        self.assertIn("6 frames", page)
        self.assertNotIn("Full window, k ≠ 0", page)
        self.assertIn("fell back to latest frame", page)
        self.assertNotIn("http", page.replace("http-equiv", ""))

    def test_observable_rows_trapped_converged_single_and_legacy(self):
        # Trapped replicas: means differ by 2.0, within-chain SEM = 0.01 each.
        trapped_runs = [
            dict(
                file="seed-1.csv",
                t0_step=0,
                n=100,
                retained=100,
                mean=-2.0,
                n_eff=50.0,
                sem=0.01,
                warnings=[],
            ),
            dict(
                file="seed-2.csv",
                t0_step=0,
                n=100,
                retained=100,
                mean=0.0,
                n_eff=50.0,
                sem=0.01,
                warnings=[],
            ),
        ]
        trapped_rep = dict(rhat=2.5, common_start_step=0, common_n=100, warnings=["check_replica_agreement"])
        for obs in (
            # Explicit new schema
            dict(
                runs=trapped_runs,
                replicas=trapped_rep,
                ensemble_mean=-1.0,
                ensemble_sem=1.0,
                within_chain_sem=0.007071067811865475,
            ),
            # Legacy diagnostics.json omitting ensemble fields
            dict(runs=trapped_runs, replicas=trapped_rep),
        ):
            html = _observable_rows({"potential_energy": obs})
            self.assertIn('<td role="cell" data-label="Between-replica SEM">1</td>', html)
            self.assertIn('<td role="cell" data-label="Pooled within-chain SEM">0.007071</td>', html)

        # Converged 4-replica ensemble with one noisy chain (SEMs: 0.05, 0.05, 0.05, 0.20).
        conv_means = (-1.005, -1.005, -0.995, -0.995)
        conv_sems = (0.05, 0.05, 0.05, 0.20)
        conv_runs = [
            dict(
                file=f"seed-{i}.csv",
                t0_step=0,
                n=100,
                retained=100,
                mean=m,
                n_eff=40.0,
                sem=s,
                warnings=[],
            )
            for i, (m, s) in enumerate(zip(conv_means, conv_sems), start=1)
        ]
        conv_rep = dict(rhat=1.002, common_start_step=0, common_n=100, warnings=[])
        for obs in (
            dict(
                runs=conv_runs,
                replicas=conv_rep,
                ensemble_mean=-1.0,
                ensemble_sem=0.002886751345948129,
                within_chain_sem=0.05448623679425842,
            ),
            dict(runs=conv_runs, replicas=conv_rep),
        ):
            html = _observable_rows({"potential_energy": obs})
            self.assertIn('<td role="cell" data-label="Between-replica SEM">0.002887</td>', html)
            self.assertIn('<td role="cell" data-label="Pooled within-chain SEM">0.05449</td>', html)
            self.assertNotIn(">0.2<", html)

        # Single replica: between-replica SEM is "—", pooled within-chain SEM equals runs[0]["sem"].
        single_run = [
            dict(
                file="seed-1.csv",
                t0_step=10,
                n=100,
                retained=90,
                mean=-1.5,
                n_eff=45.0,
                sem=0.02,
                warnings=[],
            )
        ]
        for obs in (
            dict(
                runs=single_run, replicas=None, ensemble_mean=-1.5, ensemble_sem=None, within_chain_sem=0.02
            ),
            dict(runs=single_run, replicas=None),
        ):
            html = _observable_rows({"temperature": obs})
            self.assertIn('<td role="cell" data-label="Between-replica SEM">—</td>', html)
            self.assertIn('<td role="cell" data-label="Pooled within-chain SEM">0.02</td>', html)

    def test_renders_all_five_locales_with_strict_csp(self):
        expected_headings = {
            "en": "Sampling &amp; structure",
            "zh": "采样与结构",
            "uk": "Вибірка та структура",
            "fr": "Échantillonnage et structure",
            "de": "Stichproben &amp; Struktur",
        }
        for lang in SUPPORTED_LOCALES:
            with self.subTest(lang=lang):
                td = TemporaryDirectory()
                self.addCleanup(td.cleanup)
                self.directory = Path(td.name)
                self.diagnostics = dict(column="potential_energy", detect=True, runs=[], replicas=None)
                self.add_run(17)
                self.add_run(42)
                self.diagnostics["replicas"] = dict(
                    rhat=1.25, common_start_step=2, warnings=["check_replica_agreement"]
                )
                page = self.render(lang=lang)
                self.assertIn(f'<html lang="{lang}">', page)
                self.assertIn(expected_headings[lang], page)
                self.assertIn("base-uri 'none'", page)
                self.assertIn("form-action 'none'", page)
                self.assertNotIn("<script", page)
                self.assertNotIn("http", page.replace("http-equiv", ""))

        with self.assertRaisesRegex(ValueError, "unsupported locale"):
            write_report(self.directory, lang="es")

    def test_warning_code_parity_with_sampling_and_research_and_aliases(self):
        catalog_path = REPO_ROOT / "crates" / "hive-app" / "locales" / "reports.json"
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        known_codes = set(catalog["warnings"]) | set(catalog["warning_aliases"])

        sampling_src = (REPO_ROOT / "tools" / "sampling.py").read_text(encoding="utf-8")
        research_src = (REPO_ROOT / "tools" / "research.py").read_text(encoding="utf-8")
        emitted = set(re.findall(r'warnings(?:"\])?\.append\("([a-z0-9_]+)"\)', sampling_src))
        emitted |= set(re.findall(r'warnings\s*=\s*\["([a-z0-9_]+)"\]', sampling_src))
        emitted |= set(re.findall(r'return\s+[^,\n]+,\s*"auto",\s*\["([a-z0-9_]+)"\]', research_src))
        self.assertGreaterEqual(len(emitted), 9)
        for code in sorted(emitted):
            self.assertIn(code, known_codes, f"warning code {code!r} missing from reports.json")
            for lang in SUPPORTED_LOCALES:
                text = warning_text(code, lang)
                self.assertNotEqual(text, code, f"warning {code!r} not localized for {lang}")

        for lang in SUPPORTED_LOCALES:
            self.assertEqual(
                warning_text("low_effective_count", lang),
                warning_text("low_effective_samples", lang),
            )
            self.assertEqual(
                warning_text("high_rhat", lang),
                warning_text("check_replica_agreement", lang),
            )

    def test_links_escape_html_and_quotes(self):
        rendered = _links(['a&b"c<d>.csv'])
        self.assertEqual(
            rendered,
            '<a href="a&amp;b&quot;c&lt;d&gt;.csv">a&amp;b&quot;c&lt;d&gt;.csv</a>',
        )

    def test_v2_diagnostics_conditions_payload(self):
        self.add_run(17, dim=2)
        v2_diag = dict(
            schema="hive-diagnostics/2",
            study_kind="research",
            column="potential_energy",
            detect=True,
            conditions=[
                dict(
                    condition_index=0,
                    params={},
                    runs=[dict(seed=17, **self.diagnostics["runs"][0])],
                    replicas=None,
                )
            ],
        )
        (self.directory / "diagnostics.json").write_text(json.dumps(v2_diag), encoding="utf-8")
        page = write_report(self.directory).read_text(encoding="utf-8")
        self.assertEqual(page.count('role="img"'), 4)
        self.assertIn("Seed 17", page)

    def test_table_aria_roles_captions_scope_and_data_labels(self):
        self.add_run(17, dim=3)
        self.add_run(42, dim=3)
        self.diagnostics["observables"] = {
            "potential_energy": dict(
                column="potential_energy",
                source="thermo",
                detect=True,
                runs=self.diagnostics["runs"],
                replicas=dict(rhat=1.01, common_start_step=0, common_n=8, warnings=["short_tail"]),
            ),
            "mean_q6": dict(
                column="mean_q6",
                source="order",
                dimensions=3,
                detect=True,
                runs=[
                    dict(
                        file="seed-17-order.csv",
                        t0_step=0,
                        n=3,
                        retained=3,
                        mean=0.9,
                        g=None,
                        n_eff=None,
                        sem=None,
                        warnings=[],
                    )
                ],
                replicas=None,
            ),
        }
        page = self.render(lang="en")
        self.assertEqual(page.count('<table role="table">'), 2)
        self.assertIn("<caption>Sampling diagnostics</caption>", page)
        self.assertIn("<caption>Multi-observable summary</caption>", page)
        self.assertEqual(page.count('<thead role="rowgroup">'), 2)
        self.assertEqual(page.count('<tbody role="rowgroup">'), 2)
        self.assertEqual(page.count('<th scope="col" role="columnheader">'), 17)
        self.assertIn('<th scope="row" role="rowheader" data-label="Seed">17</th>', page)
        self.assertIn('<th scope="row" role="rowheader" data-label="Observable">potential_energy</th>', page)
        self.assertIn('<td role="cell" data-label="Notes" class="warn">', page)
        self.assertIn('<td role="cell" data-label="Notes" class="">—</td>', page)
        self.assertIn('tbody th[data-label]::before{content:attr(data-label) "  ";font-weight:600}', page)

    def test_fieldset_grouping_top_level_header_and_focus_styles(self):
        self.add_run(17)
        self.add_run(42)
        page = self.render(lang="en")
        self.assertNotIn('<div class="legend">', page)
        self.assertIn('<fieldset class="legend"><legend>Observables</legend>', page)
        self.assertIn("</fieldset>", page)
        self.assertIn('<body data-theme="light"><header>', page)
        self.assertIn("</header>\n<main>", page)
        self.assertIn("a:focus-visible,.scroll:focus-visible,.legend input:focus-visible{", page)

    def test_lang_en_tags_for_non_english_locales_and_plain_attributes(self):
        self.add_run(17, dim=3)
        self.diagnostics["sk_start_step"] = 100
        self.diagnostics["observables"] = {
            "<script>bad</script>": dict(
                column="<script>bad</script>",
                source="thermo",
                detect=True,
                runs=self.diagnostics["runs"],
                replicas=None,
            )
        }
        (self.directory / "seed-17-openmm.json").write_text(
            json.dumps(dict(max_abs_force_error=0.001, max_abs_energy_error=0.002, passed=True)),
            encoding="utf-8",
        )
        zh_page = self.render(lang="zh")
        self.assertIn('<html lang="zh">', zh_page)
        self.assertIn('<span lang="en">Particle/Dance</span>', zh_page)
        self.assertIn('<span lang="en">rad / model length</span>', zh_page)
        self.assertIn('<span lang="en">step</span> ≥ 100', zh_page)
        self.assertIn('<h2><span lang="en">OpenMM</span> 单点对照</h2>', zh_page)
        self.assertIn('<span lang="en">max</span> |ΔFᵢ|', zh_page)
        self.assertIn(
            '<th scope="row" role="rowheader" data-label="观测量"><span lang="en">&lt;script&gt;bad&lt;/script&gt;</span></th>',
            zh_page,
        )
        self.assertIn('<td role="cell" data-label="提示" class="warn">', zh_page)
        self.assertNotIn("<script>bad</script>", zh_page)
        # Ensure aria-label, data-label, and SVG <title> contain plain text without embedded <span>.
        for attr_val in re.findall(r'(?:aria-label|data-label)="([^"]*)"', zh_page):
            self.assertNotIn("<span", attr_val)
        for svg_title in re.findall(r"<svg[^>]*><title>([^<]*)</title>", zh_page):
            self.assertNotIn("<span", svg_title)

        # English reports should not emit redundant <span lang="en"> wrappers.
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.directory = Path(td.name)
        self.diagnostics = dict(column="potential_energy", detect=True, runs=[], replicas=None)
        self.add_run(17)
        en_page = self.render(lang="en")
        self.assertNotIn('<span lang="en">', en_page)

    def test_non_editable_site_packages_fallback_all_locales(self):
        self.add_run(17)
        (self.directory / "diagnostics.json").write_text(json.dumps(self.diagnostics), encoding="utf-8")
        with TemporaryDirectory() as tmp:
            sp = Path(tmp) / "site-packages"
            sp.mkdir()
            for name in ("research_report.py", "bundle_contract.py", "bundle_runs.py"):
                shutil.copy2(REPO_ROOT / "tools" / name, sp / name)
            shutil.copytree(REPO_ROOT / "crates" / "hive-app" / "locales", sp / "_hive_report_locales")
            script = (
                "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1])\n"
                "import research_report as rr; d = Path(sys.argv[2]); assert not rr._LOCALES_DIR.exists()\n"
                "for lang in rr.SUPPORTED_LOCALES:\n"
                "  assert rr.warning_text('check_replica_agreement', lang) != 'check_replica_agreement'\n"
                "  html = rr.write_report(d, lang=lang, overwrite=True).read_text(encoding='utf-8')\n"
                "  assert f'<html lang=\"{lang}\">' in html and '--hive-bg:' in html\n"
                "try:\n  rr._read_locale_text('missing.json'); raise AssertionError('expected FileNotFoundError')\n"
                "except FileNotFoundError: pass\n"
            )
            cmd = [sys.executable, "-I", "-S", "-c", script, str(sp), str(self.directory)]
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
