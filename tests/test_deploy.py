"""TC-DP: kiem thu cau hinh trien khai (dung site tinh cho Vercel)."""
import json
import subprocess
import sys

from tests.conftest import ROOT

BUILD = ROOT / "deploy" / "build_site.py"


def _run(tmp_path, *extra):
    out = tmp_path / "site"
    r = subprocess.run([sys.executable, str(BUILD), "--out", str(out), *extra],
                       capture_output=True, text=True, cwd=ROOT)
    return out, r


def test_dp01_site_contains_static_files(tmp_path):
    out, r = _run(tmp_path, "--backend-url", "https://api.example.com")
    assert r.returncode == 0
    for name in ("index.html", "app.js", "styles.css", "vercel.json"):
        assert (out / name).is_file(), name


def test_dp02_rewrites_point_to_backend(tmp_path):
    out, _ = _run(tmp_path, "--backend-url", "https://api.example.com/")
    cfg = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    dest = {r["source"]: r["destination"] for r in cfg["rewrites"]}
    assert dest["/api/:path*"] == "https://api.example.com/api/:path*"
    assert dest["/media/:path*"] == "https://api.example.com/media/:path*"


def test_dp03_no_backend_url_warns_and_has_no_rewrites(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKEND_URL", raising=False)
    out, r = _run(tmp_path)
    cfg = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    assert "rewrites" not in cfg and "CANH BAO" in r.stderr


def test_dp04_microphone_permitted_by_policy(tmp_path):
    out, _ = _run(tmp_path, "--backend-url", "https://api.example.com")
    cfg = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    hdr = {h["key"]: h["value"] for h in cfg["headers"][0]["headers"]}
    assert "microphone=(self)" in hdr["Permissions-Policy"]


def test_dp05_workflows_exist_and_reference_tests():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest" in ci and "not slow" in ci
    assert (ROOT / ".github" / "workflows" / "deploy.yml").is_file()


def test_dp06_proxy_header_uses_routes_with_transform(tmp_path):
    out, r = _run(tmp_path, "--backend-url", "https://api.example.com", "--proxy-header", "X-Pinggy-No-Screen=1")
    assert r.returncode == 0
    cfg = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    assert "rewrites" not in cfg
    api = [x for x in cfg["routes"] if x.get("src") == "/api/(.*)"][0]
    assert api["dest"] == "https://api.example.com/api/$1"
    assert api["transforms"][0]["target"]["key"] == "X-Pinggy-No-Screen"
    assert {"handle": "filesystem"} in cfg["routes"]
