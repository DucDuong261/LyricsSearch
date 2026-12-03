"""Dung thu muc site tinh de deploy len Vercel.

Giao dien (webapp/static) la SPA thuan HTML/CSS/JS nen co the phuc vu nhu tep tinh.
Phan suy luan AI (Whisper, CLAP, FAISS) khong chay duoc tren Vercel serverless,
vi vay /api/* va /media/* duoc rewrite sang backend rieng (bien moi truong BACKEND_URL).

Cach dung:
    BACKEND_URL=https://api.example.com python deploy/build_site.py --out site
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "webapp" / "static"

SECURITY_HEADERS = [
    {"key": "X-Content-Type-Options", "value": "nosniff"},
    {"key": "Referrer-Policy", "value": "strict-origin-when-cross-origin"},
    {"key": "Permissions-Policy", "value": "microphone=(self)"},
]


def build_routes_config(backend_url, header):
    """Dang routes + transforms: them header yeu cau khi proxy (vd. X-Pinggy-No-Screen de bo man hinh canh bao cua tunnel)."""
    key, _, val = header.partition("=")
    base = backend_url.rstrip("/")
    tr = [{"type": "request.headers", "op": "set", "target": {"key": key}, "args": val}]
    return {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": None,
        "routes": [
            {"src": "/(.*)", "headers": {h["key"]: h["value"] for h in SECURITY_HEADERS}, "continue": True},
            {"handle": "filesystem"},
            {"src": "/api/(.*)", "dest": f"{base}/api/$1", "transforms": tr},
            {"src": "/media/(.*)", "dest": f"{base}/media/$1", "transforms": tr},
        ],
    }


def build_config(backend_url):
    cfg = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": None,
        "cleanUrls": True,
        "headers": [{"source": "/(.*)", "headers": SECURITY_HEADERS}],
    }
    if backend_url:
        base = backend_url.rstrip("/")
        cfg["rewrites"] = [
            {"source": "/api/:path*", "destination": f"{base}/api/:path*"},
            {"source": "/media/:path*", "destination": f"{base}/media/:path*"},
        ]
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site")
    ap.add_argument("--backend-url", default=os.getenv("BACKEND_URL", ""))
    ap.add_argument("--proxy-header", default=os.getenv("PROXY_HEADER", ""),
                    help="KEY=VALUE them vao yeu cau toi backend (vd. X-Pinggy-No-Screen=1)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(STATIC, out)
    # index.html tham chieu /static/...: phuc vu ca duong dan do (backend Starlette mount /static)
    shutil.copytree(STATIC, out / "static")
    if args.backend_url and args.proxy_header:
        cfg = build_routes_config(args.backend_url, args.proxy_header)
    else:
        cfg = build_config(args.backend_url)
    (out / "vercel.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if not args.backend_url:
        print("CANH BAO: BACKEND_URL trong - /api/* se khong duoc proxy toi backend.", file=sys.stderr)
    print(f"Da dung {out} ({sum(1 for _ in out.rglob('*') if _.is_file())} tep)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
