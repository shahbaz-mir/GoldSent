"""A small local web server that shows evaluation runs (``goldsent serve``).

It reads ``runs/<name>/`` directly on every request, so a new ``goldsent evaluate``
shows up on the page without restarting anything. Only the standard library and
pandas are used. The server listens on 127.0.0.1 by default, so it is not reachable
from other machines.

Data comes from the CSV files that ``write_outputs`` saves. Where a CSV is missing
(older runs, or a copied ``report.md`` on its own), the tables are read from
``report.md`` instead.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

log = logging.getLogger(__name__)

# Files a visitor may download from a run folder.
DOWNLOADABLE = {"report.md", "metrics.csv", "dm_tests.csv", "verdict.csv", "attention_by_group.csv",
                "permutation_importance.csv", "repeat_spread.csv", "config.json"}
_RUN_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


# --------------------------------------------------------------------------- report.md parsing

def _cell(v: str):
    v = v.strip()
    if v.lower() in {"nan", "none", ""}:
        return None
    try:
        f = float(v)
        return int(f) if re.fullmatch(r"-?\d+", v) else f
    except ValueError:
        return v


def _parse_table(lines: list[str]) -> list[dict]:
    rows = [[c for c in ln.strip().strip("|").split("|")] for ln in lines]
    if len(rows) < 2:
        return []
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, (_cell(c) for c in r))) for r in rows[2:]]


def parse_report(text: str) -> dict:
    """Split report.md into sections and read every markdown table in it.

    Returns ``{"sections": {heading: [{"label": str|None, "rows": [...]}, ...]},
    "skipped": [...], "seeds": int|None}``.
    """
    sections: dict[str, list[dict]] = {}
    current, label, buf = "_intro", None, []
    skipped: list[str] = []
    seeds = None

    def flush():
        nonlocal buf
        if buf:
            sections.setdefault(current, []).append({"label": label, "rows": _parse_table(buf)})
        buf = []

    for ln in text.splitlines():
        if ln.startswith("|"):
            buf.append(ln)
            continue
        flush()
        if ln.startswith("## "):
            current, label = ln[3:].strip(), None
        elif m := re.match(r"^\*\*Subset: (\w+)\*\*", ln.strip()):
            label = m.group(1)
        elif ln.strip().startswith("**Diebold-Mariano"):
            label = "dm"
        elif ln.strip().startswith("Nominally significant"):
            label = "near"
        elif m := re.match(r"^Skipped because their data is missing: (.*)\.$", ln.strip()):
            skipped = [s.strip() for s in m.group(1).split(",") if s.strip()]
        elif m := re.search(r"rerun with (\d+) different seeds", ln):
            seeds = int(m.group(1))
    flush()
    return {"sections": sections, "skipped": skipped, "seeds": seeds}


def _from_report(parsed: dict) -> dict:
    """Rebuild the CSV-shaped tables from a parsed report.md."""
    s = parsed["sections"]
    out: dict = {}
    verdict = []
    for blk in s.get("Verdict", []):
        holds = blk["label"] != "near"
        for r in blk["rows"]:
            verdict.append({**r, "holds": holds})
    out["verdict"] = verdict
    for key, heading in [("repeats", "Run-to-run spread"),
                         ("importance", "Permutation importance by feature group"),
                         ("models", "Models"),
                         ("attention", "Mean attention weight by feature group (GoldSent models)")]:
        blks = s.get(heading, [])
        out[key] = blks[0]["rows"] if blks else []
    metrics, dm = [], []
    for heading, blks in s.items():
        m = re.match(r"^(\w+) direction, (\d+)-day horizon$", heading)
        if not m:
            continue
        target, h = m.group(1).lower(), int(m.group(2))
        for blk in blks:
            for r in blk["rows"]:
                row = {"target": target, "horizon": h, **r}
                if blk["label"] == "dm":
                    dm.append(row)
                elif blk["label"]:
                    metrics.append({**row, "subset": blk["label"]})
    out["metrics"], out["dm"] = metrics, dm
    return out


# --------------------------------------------------------------------------- run loading

def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):          # numpy scalar
        return _clean(v.item())
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def _read_csv(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        return _records(pd.read_csv(path))
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return []


def _is_run(d: Path) -> bool:
    return d.is_dir() and ((d / "report.md").exists() or (d / "metrics.csv").exists())


def _run_time(d: Path) -> str:
    try:
        return datetime.strptime(d.name, "%Y%m%d-%H%M%S").isoformat()
    except ValueError:
        f = d / "report.md" if (d / "report.md").exists() else d / "metrics.csv"
        return datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")


def list_runs(runs_dir: str | Path) -> list[dict]:
    """Every run folder under ``runs_dir``, newest first."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    runs = []
    for d in root.iterdir():
        if not _is_run(d):
            continue
        runs.append({"name": d.name, "time": _run_time(d), "synthetic": "demo" in d.name.lower()})
    runs.sort(key=lambda r: r["time"], reverse=True)
    return runs


def load_run(run_dir: str | Path) -> dict:
    """All tables of one run as JSON-ready lists of dicts."""
    d = Path(run_dir)
    report = (d / "report.md").read_text() if (d / "report.md").exists() else ""
    parsed = parse_report(report) if report else {"sections": {}, "skipped": [], "seeds": None}
    fallback = _from_report(parsed)
    data: dict = {"name": d.name, "time": _run_time(d), "synthetic": "demo" in d.name.lower(),
                  "report_md": report, "skipped": parsed["skipped"], "source": {}}
    for key, fname in [("metrics", "metrics.csv"), ("dm", "dm_tests.csv"), ("verdict", "verdict.csv"),
                       ("attention", "attention_by_group.csv"), ("importance", "permutation_importance.csv"),
                       ("repeats", "repeat_spread.csv")]:
        rows = _read_csv(d / fname)
        data["source"][key] = fname if rows is not None else ("report.md" if fallback.get(key) else None)
        data[key] = rows if rows is not None else fallback.get(key, [])
    data["models"] = fallback.get("models", [])

    cfg = {}
    if (d / "config.json").exists():
        try:
            cfg = json.loads((d / "config.json").read_text())
        except json.JSONDecodeError:
            cfg = {}
    data["alpha"] = (cfg.get("evaluation") or {}).get("significance", 0.05)
    seeds = parsed["seeds"]
    if seeds is None and data["repeats"] and "runs" in data["repeats"][0]:
        seeds = max(int(r["runs"] or 1) for r in data["repeats"])
    data["seeds"] = seeds or (1 if data["metrics"] else None)
    # verdict.csv stores 'holds' as True/False strings or bools depending on pandas
    for r in data["verdict"]:
        h = r.get("holds")
        r["holds"] = h if isinstance(h, bool) else str(h).lower() == "true"
    data["files"] = sorted(f.name for f in d.iterdir() if f.name in DOWNLOADABLE)
    return data


# --------------------------------------------------------------------------- HTTP

def _page() -> bytes:
    return resources.files("goldsent.web").joinpath("index.html").read_bytes()


def make_handler(runs_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GoldSent"

        def log_message(self, fmt, *args):          # keep the terminal quiet
            log.debug("%s - " + fmt, self.address_string(), *args)

        def _send(self, body: bytes, ctype: str, status=HTTPStatus.OK, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status=HTTPStatus.OK):
            self._send(json.dumps(obj, allow_nan=False).encode(), "application/json", status)

        def _run_dir(self, name: str) -> Path | None:
            if not _RUN_NAME.match(name):
                return None
            d = runs_dir / name
            return d if _is_run(d) else None

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            parts = [p for p in path.split("/") if p]
            try:
                if not parts or parts == ["index.html"]:
                    return self._send(_page(), "text/html; charset=utf-8")
                if parts == ["api", "runs"]:
                    return self._json({"runs_dir": str(runs_dir.resolve()), "runs": list_runs(runs_dir)})
                if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                    d = self._run_dir(parts[2])
                    if d is None:
                        return self._json({"error": "run not found"}, HTTPStatus.NOT_FOUND)
                    return self._json(load_run(d))
                if len(parts) == 3 and parts[0] == "files" and parts[2] in DOWNLOADABLE:
                    d = self._run_dir(parts[1])
                    if d is not None and (d / parts[2]).exists():
                        ctype = "text/plain; charset=utf-8" if parts[2].endswith(".md") else (
                            "application/json" if parts[2].endswith(".json") else "text/csv; charset=utf-8")
                        return self._send((d / parts[2]).read_bytes(), ctype,
                                          extra={"Content-Disposition": f'inline; filename="{parts[2]}"'})
                self._send(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)
            except Exception as e:  # show the problem on the page instead of a dropped connection
                log.exception("Error serving %s", path)
                self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def serve(runs_dir: str | Path = "runs", host: str = "127.0.0.1", port: int = 8000,
          open_browser: bool = True) -> None:
    """Start the website and block until Ctrl+C."""
    runs_dir = Path(runs_dir)
    handler = make_handler(runs_dir)
    httpd = None
    for p in range(port, port + 20):           # step past ports that are already taken
        try:
            httpd = ThreadingHTTPServer((host, p), handler)
            break
        except OSError:
            continue
    if httpd is None:
        raise OSError(f"No free port between {port} and {port + 19}. Try --port 9000.")
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{httpd.server_port}/"
    n = len(list_runs(runs_dir))
    print(f"\nGoldSent results website: {url}")
    print(f"Reading runs from {runs_dir.resolve()} ({n} run{'s' if n != 1 else ''} found)")
    if n == 0:
        print("No runs yet. Run `goldsent evaluate` (or `goldsent demo --quick`) and refresh the page.")
    print("Leave this window open while you use the site. Press Ctrl+C here to stop it.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
