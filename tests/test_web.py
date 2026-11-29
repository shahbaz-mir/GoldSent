import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pandas as pd

from goldsent.web.server import list_runs, load_run, make_handler, parse_report

REPORT = """# GoldSent evaluation report

Skipped because their data is missing: price_macro_social.

## Verdict

**No claim survives.**

Nominally significant (raw p < 0.05) but not after correction, so likely chance:

| claim | target | horizon | model | subset | estimate | p_raw | p_holm |
|---|---|---|---|---|---|---|---|
| beats chance (direction) | mcx | 1 | full_tree | festival | 0.651 | 0.004 | 0.315 |

## Run-to-run spread

Everything rerun with 3 different seeds. Headline tables use the first run.

| target | horizon | model | subset | bal_acc_mean | bal_acc_sd | mcc_mean | mcc_sd | mcc_min | mcc_max | brier_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| mcx | 1 | goldsent | all | 0.500 | 0.007 | 0.001 | 0.015 | -0.017 | 0.011 | 0.249 |

## Models

| model | architecture | groups | question |
|---|---|---|---|
| goldsent | goldsent | price_mcx, news | All |

## MCX direction, 1-day horizon

**Subset: all**

| model | n | balanced_accuracy | mcc | f1 | brier | pt_hac_stat | pt_hac_pvalue |
|---|---|---|---|---|---|---|---|
| goldsent | 1879 | 0.492 | -0.017 | 0.598 | 0.250 | -0.721 | 0.765 |
| naive_majority | 1879 | 0.500 | 0.000 | 0.713 | 0.248 | nan | nan |

**Diebold-Mariano vs references**

| model | reference | n | dm_stat | dm_pvalue |
|---|---|---|---|---|
| goldsent | price_only | 1879 | -1.502 | 0.133 |
"""


def _run(tmp_path, name="20261129-173144"):
    d = tmp_path / "runs" / name
    d.mkdir(parents=True)
    (d / "report.md").write_text(REPORT)
    return d


def test_parse_report_reads_tables_and_labels():
    p = parse_report(REPORT)
    assert p["skipped"] == ["price_macro_social"] and p["seeds"] == 3
    assert p["sections"]["Verdict"][0]["label"] == "near"


def test_load_run_falls_back_to_report_md(tmp_path):
    d = load_run(_run(tmp_path))
    assert d["source"]["metrics"] == "report.md"
    assert {r["subset"] for r in d["metrics"]} == {"all"}
    assert d["metrics"][1]["pt_hac_pvalue"] is None          # 'nan' -> null, valid JSON
    assert d["verdict"][0]["holds"] is False
    assert d["dm"][0]["reference"] == "price_only"
    assert d["models"][0]["groups"] == "price_mcx, news"
    json.dumps(d, allow_nan=False)


def test_load_run_prefers_csv(tmp_path):
    run = _run(tmp_path)
    pd.DataFrame([{"target": "mcx", "horizon": 1, "model": "x", "subset": "all", "n": 5,
                   "balanced_accuracy": 0.6}]).to_csv(run / "metrics.csv", index=False)
    pd.DataFrame([{"claim": "c", "target": "mcx", "horizon": 1, "model": "x", "subset": "all",
                   "estimate": 0.6, "p_raw": 0.001, "p_holm": 0.01, "holds": True}]).to_csv(run / "verdict.csv", index=False)
    d = load_run(run)
    assert d["source"]["metrics"] == "metrics.csv" and d["metrics"][0]["model"] == "x"
    assert d["verdict"][0]["holds"] is True


def test_list_runs_newest_first_and_ignores_other_folders(tmp_path):
    _run(tmp_path, "20261101-090000")
    _run(tmp_path, "20261129-173144")
    (tmp_path / "runs" / "empty").mkdir()
    assert [r["name"] for r in list_runs(tmp_path / "runs")] == ["20261129-173144", "20261101-090000"]
    assert list_runs(tmp_path / "missing") == []


def test_http_endpoints(tmp_path):
    _run(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path / "runs"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        assert b"GoldSent" in urllib.request.urlopen(base + "/").read()
        runs = json.load(urllib.request.urlopen(base + "/api/runs"))["runs"]
        assert runs[0]["name"] == "20261129-173144"
        run = json.load(urllib.request.urlopen(base + "/api/runs/20261129-173144"))
        assert run["metrics"]
        assert b"Verdict" in urllib.request.urlopen(base + "/files/20261129-173144/report.md").read()
        for bad in ["/api/runs/..", "/files/20261129-173144/predictions.parquet", "/files/../etc/passwd"]:
            try:
                urllib.request.urlopen(base + bad)
                raise AssertionError(bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404
    finally:
        httpd.shutdown()
