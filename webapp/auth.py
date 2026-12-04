"""
webapp/auth.py — Tài khoản, phiên đăng nhập và phân quyền (RBAC)
=================================================================
Mô hình phân quyền theo vai trò (Role-Based Access Control):

    Vai trò  →  tập quyền (permission)  →  endpoint kiểm tra quyền, KHÔNG kiểm tra vai trò

  - "guest" (chưa đăng nhập) và "user" (tài khoản thường): nhận diện bài hát + phân tích tín hiệu
    (UC01–UC05 trong sơ đồ use case).
  - "admin" (quản trị viên): thêm thu thập nhạc (UC10–UC12), thống kê WER/CER (UC06),
    trạng thái hệ thống (UC13) và quản lý tài khoản (cấp / thu hồi quyền quản trị).

Mọi tài khoản mới đăng ký đều là "user". Chỉ admin mới nâng một tài khoản lên "admin".
Admin đầu tiên được tạo từ biến môi trường ADMIN_USERNAME / ADMIN_PASSWORD khi server khởi động,
hoặc bằng lệnh:  python -m webapp.auth create-admin <tên đăng nhập>

Chỉ dùng thư viện chuẩn: SQLite (lưu tài khoản), hashlib.scrypt (băm mật khẩu),
HMAC-SHA256 (ký cookie phiên). Không cần MongoDB nên chạy được cả trên CI.
"""

import base64
import functools
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from pathlib import Path

from starlette.responses import JSONResponse

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("AUTH_DATA_DIR", str(ROOT / "data")))

# ==========================================
# 1. VAI TRÒ & QUYỀN
# ==========================================
ROLES = ("user", "admin")

P_SEARCH = "search"            # UC01–UC04: tìm bài bằng lời gõ / micro / tệp, nghe thử
P_ANALYZE = "analyze"          # UC05: phân tích tín hiệu
P_AGENT = "agent.run"          # UC10–UC12: chạy AI Data Agent, tải nhạc, dựng chỉ mục
P_STATS = "stats.view"         # UC06: thống kê WER/CER
P_SYSTEM = "system.view"       # UC13: theo dõi trạng thái hệ thống
P_USERS = "users.manage"       # cấp / thu hồi quyền quản trị, xóa tài khoản

_PUBLIC = frozenset({P_SEARCH, P_ANALYZE})
ROLE_PERMISSIONS = {
    "guest": _PUBLIC,
    "user": _PUBLIC,
    "admin": _PUBLIC | {P_AGENT, P_STATS, P_SYSTEM, P_USERS},
}


def permissions_for(user):
    return ROLE_PERMISSIONS["guest" if user is None else user["role"]]


# ==========================================
# 2. MẬT KHẨU (scrypt, salt ngẫu nhiên)
# ==========================================
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8


def hash_password(password):
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, dklen=32, **_SCRYPT)
    return "scrypt${n}${r}${p}${salt}${dk}".format(
        **_SCRYPT, salt=salt.hex(), dk=dk.hex())


def verify_password(password, stored):
    try:
        algo, n, r, p, salt, dk = stored.split("$")
        if algo != "scrypt":
            return False
        test = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt),
                              n=int(n), r=int(r), p=int(p), dklen=len(dk) // 2)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(test.hex(), dk)


# Băm giả để thời gian phản hồi như nhau dù tên đăng nhập có tồn tại hay không
_DUMMY_HASH = hash_password(secrets.token_hex(8))


def validate_credentials(username, password):
    if not USERNAME_RE.match(username or ""):
        return "Tên đăng nhập gồm 3–32 ký tự: chữ không dấu, số, dấu . _ -"
    if len(password or "") < MIN_PASSWORD:
        return f"Mật khẩu cần ít nhất {MIN_PASSWORD} ký tự."
    if len(password) > 128:
        return "Mật khẩu quá dài (tối đa 128 ký tự)."
    return None


# ==========================================
# 3. KHO TÀI KHOẢN (SQLite)
# ==========================================
class AuthError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class UserStore:
    """Bảng users: id, username (không phân biệt hoa thường), password_hash, role,
    token_version (tăng khi đổi vai trò/mật khẩu → mọi phiên cũ bị vô hiệu), created_at."""

    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
                    token_version INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL
                )""")

    @staticmethod
    def public(row):
        if row is None:
            return None
        return {"id": row["id"], "username": row["username"], "role": row["role"],
                "created_at": row["created_at"]}

    def get(self, user_id):
        with self._lock:
            return self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

    def find(self, username):
        with self._lock:
            return self._conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    def list(self):
        with self._lock:
            rows = self._conn.execute("SELECT * FROM users ORDER BY role = 'admin' DESC, username").fetchall()
        return [self.public(r) for r in rows]

    def count_admins(self):
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]

    def create(self, username, password, role="user"):
        err = validate_credentials(username, password)
        if err:
            raise AuthError(err)
        if role not in ROLES:
            raise AuthError("Vai trò không hợp lệ")
        try:
            with self._lock, self._conn:
                cur = self._conn.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                    (username, hash_password(password), role, int(time.time())))
        except sqlite3.IntegrityError:
            raise AuthError("Tên đăng nhập đã tồn tại", 409)
        return self.get(cur.lastrowid)

    def authenticate(self, username, password):
        row = self.find(username or "")
        if row is None:
            verify_password(password or "", _DUMMY_HASH)
            return None
        return row if verify_password(password or "", row["password_hash"]) else None

    def set_password(self, user_id, password):
        err = validate_credentials("placeholder", password)
        if err:
            raise AuthError(err)
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET password_hash = ?, token_version = token_version + 1 WHERE id = ?",
                (hash_password(password), user_id))

    def set_role(self, actor, user_id, role):
        """Quy tắc: không tự đổi vai trò của chính mình, không hạ cấp admin cuối cùng."""
        if role not in ROLES:
            raise AuthError("Vai trò không hợp lệ")
        target = self.get(user_id)
        if target is None:
            raise AuthError("Không tìm thấy tài khoản", 404)
        if target["id"] == actor["id"]:
            raise AuthError("Không thể tự thay đổi vai trò của chính mình", 403)
        if target["role"] == role:
            return target
        if target["role"] == "admin" and self.count_admins() <= 1:
            raise AuthError("Phải còn ít nhất một quản trị viên", 409)
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET role = ?, token_version = token_version + 1 WHERE id = ?",
                (role, user_id))
        return self.get(user_id)

    def delete(self, actor, user_id):
        target = self.get(user_id)
        if target is None:
            raise AuthError("Không tìm thấy tài khoản", 404)
        if target["id"] == actor["id"]:
            raise AuthError("Không thể tự xóa tài khoản của chính mình", 403)
        if target["role"] == "admin" and self.count_admins() <= 1:
            raise AuthError("Phải còn ít nhất một quản trị viên", 409)
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


# ==========================================
# 4. PHIÊN ĐĂNG NHẬP (cookie ký HMAC)
# ==========================================
COOKIE_NAME = "mm_session"
SESSION_TTL = int(os.getenv("AUTH_SESSION_TTL", str(7 * 24 * 3600)))


def _load_secret():
    """AUTH_SECRET từ môi trường; nếu không có, sinh một lần và lưu vào data/.auth_secret
    để khởi động lại server không làm mất phiên đăng nhập."""
    env = os.getenv("AUTH_SECRET")
    if env:
        return env.encode("utf-8")
    path = DATA_DIR / ".auth_secret"
    try:
        return path.read_bytes().strip()
    except FileNotFoundError:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        secret = secrets.token_hex(32).encode("ascii")
        path.write_bytes(secret)
        return secret


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class Sessions:
    def __init__(self, secret, ttl=SESSION_TTL):
        self.secret = secret
        self.ttl = ttl

    def _sign(self, body):
        return _b64(hmac.new(self.secret, body.encode("ascii"), hashlib.sha256).digest())

    def issue(self, user):
        payload = {"uid": user["id"], "ver": user["token_version"], "exp": int(time.time()) + self.ttl}
        body = _b64(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        return f"{body}.{self._sign(body)}"

    def read(self, token):
        """Trả về payload nếu chữ ký đúng và chưa hết hạn, ngược lại None."""
        try:
            body, sig = token.split(".")
            if not hmac.compare_digest(sig, self._sign(body)):
                return None
            payload = json.loads(_unb64(body))
        except (ValueError, AttributeError):
            return None
        return payload if payload.get("exp", 0) > time.time() else None


# ==========================================
# 5. CHỐNG DÒ MẬT KHẨU (giới hạn số lần sai)
# ==========================================
class LoginThrottle:
    """Sai quá MAX lần trong WINDOW giây (theo IP + tên đăng nhập) → khóa tạm thời."""
    MAX, WINDOW = 5, 300

    def __init__(self):
        self._fails = {}
        self._lock = threading.Lock()

    def _key(self, ip, username):
        return f"{ip}|{(username or '').lower()}"

    def retry_after(self, ip, username):
        now = time.time()
        with self._lock:
            hits = [t for t in self._fails.get(self._key(ip, username), []) if now - t < self.WINDOW]
            self._fails[self._key(ip, username)] = hits
            return int(self.WINDOW - (now - hits[0])) + 1 if len(hits) >= self.MAX else 0

    def fail(self, ip, username):
        with self._lock:
            self._fails.setdefault(self._key(ip, username), []).append(time.time())

    def reset(self, ip, username):
        with self._lock:
            self._fails.pop(self._key(ip, username), None)


# ==========================================
# 6. KHỞI TẠO & TIỆN ÍCH CHO ENDPOINT
# ==========================================
_ctx = {}


def configure(store=None, secret=None):
    """Gọi lại trong test để dùng kho tạm (UserStore(':memory:'))."""
    _ctx["store"] = store or UserStore(os.getenv("AUTH_DB_PATH", str(DATA_DIR / "users.db")))
    _ctx["sessions"] = Sessions(secret or _load_secret())
    _ctx["throttle"] = LoginThrottle()
    return _ctx["store"]


def store():
    if "store" not in _ctx:
        configure()
    return _ctx["store"]


def sessions():
    store()
    return _ctx["sessions"]


def throttle():
    store()
    return _ctx["throttle"]


def bootstrap_admin():
    """Tạo admin đầu tiên từ ADMIN_USERNAME / ADMIN_PASSWORD nếu tài khoản đó chưa có."""
    username = os.getenv("ADMIN_USERNAME", "").strip()
    password = os.getenv("ADMIN_PASSWORD", "")
    if not username or not password:
        if store().count_admins() == 0:
            print("[auth] Chưa có quản trị viên. Đặt ADMIN_USERNAME/ADMIN_PASSWORD hoặc chạy "
                  "`python -m webapp.auth create-admin <tên>`.", flush=True)
        return None
    if store().find(username) is not None:
        return None
    user = store().create(username, password, role="admin")
    print(f"[auth] Đã tạo quản trị viên '{username}' từ biến môi trường.", flush=True)
    return user


def current_user(request):
    """Đọc cookie phiên → tài khoản (row) hoặc None. Vai trò luôn lấy từ DB, không tin cookie."""
    if "auth_user" in request.scope:
        return request.scope["auth_user"]
    user = None
    payload = sessions().read(request.cookies.get(COOKIE_NAME, ""))
    if payload:
        row = store().get(payload.get("uid"))
        if row is not None and row["token_version"] == payload.get("ver"):
            user = row
    request.scope["auth_user"] = user
    return user


def is_https(request):
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return proto.split(",")[0].strip() == "https"


def set_session_cookie(response, request, user):
    response.set_cookie(COOKIE_NAME, sessions().issue(user), max_age=sessions().ttl,
                        httponly=True, samesite="lax", secure=is_https(request), path="/")


def clear_session_cookie(response):
    response.delete_cookie(COOKIE_NAME, path="/")


def require(permission):
    """Decorator cho endpoint: 401 khi chưa đăng nhập, 403 khi thiếu quyền."""
    def deco(endpoint):
        @functools.wraps(endpoint)
        async def wrapper(request):
            user = current_user(request)
            if permission not in permissions_for(user):
                if user is None:
                    return JSONResponse({"error": "Vui lòng đăng nhập bằng tài khoản quản trị."}, status_code=401)
                return JSONResponse({"error": "Tài khoản của bạn không có quyền thực hiện thao tác này."},
                                    status_code=403)
            return await endpoint(request)
        wrapper.required_permission = permission
        return wrapper
    return deco


# ==========================================
# 7. CLI: tạo admin / đặt lại mật khẩu
# ==========================================
def _cli(argv):
    import argparse
    import getpass
    ap = argparse.ArgumentParser(prog="python -m webapp.auth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("create-admin", "promote", "reset-password"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list")
    args = ap.parse_args(argv)
    s = store()
    try:
        if args.cmd == "list":
            for u in s.list():
                print(f"{u['id']:>4}  {u['role']:<6}  {u['username']}")
        elif args.cmd == "create-admin":
            pw = getpass.getpass("Mật khẩu: ")
            if pw != getpass.getpass("Nhập lại: "):
                raise AuthError("Mật khẩu nhập lại không khớp")
            s.create(args.username, pw, role="admin")
            print(f"Đã tạo quản trị viên '{args.username}'.")
        elif args.cmd == "promote":
            row = s.find(args.username)
            if row is None:
                raise AuthError("Không tìm thấy tài khoản")
            with s._lock, s._conn:
                s._conn.execute("UPDATE users SET role='admin', token_version=token_version+1 WHERE id=?",
                                (row["id"],))
            print(f"'{args.username}' giờ là quản trị viên.")
        elif args.cmd == "reset-password":
            row = s.find(args.username)
            if row is None:
                raise AuthError("Không tìm thấy tài khoản")
            s.set_password(row["id"], getpass.getpass("Mật khẩu mới: "))
            print("Đã đặt lại mật khẩu; mọi phiên đăng nhập cũ đã bị hủy.")
    except AuthError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
