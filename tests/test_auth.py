"""TC-AUTH: tài khoản, phiên đăng nhập và phân quyền RBAC (kho SQLite trong bộ nhớ)."""
import pytest
from starlette.testclient import TestClient

pytestmark = pytest.mark.api


@pytest.fixture
def env(monkeypatch):
    import webapp.server as srv
    from webapp import auth
    store = auth.configure(store=auth.UserStore(":memory:"), secret=b"test-secret")
    store.create("boss", "boss-password", role="admin")
    monkeypatch.setitem(srv._state, "ready", True)
    yield srv, store
    auth._ctx.clear()


def client_as(srv, username=None, password=None):
    c = TestClient(srv.app)
    if username:
        r = c.post("/api/auth/login", json={"username": username, "password": password})
        assert r.status_code == 200, r.text
    return c


def test_auth01_password_hash_roundtrip():
    from webapp.auth import hash_password, verify_password
    h = hash_password("mat-khau-1")
    assert h.startswith("scrypt$") and "mat-khau-1" not in h
    assert verify_password("mat-khau-1", h)
    assert not verify_password("mat-khau-2", h)


def test_auth02_guest_permissions(env):
    srv, _ = env
    body = TestClient(srv.app).get("/api/auth/me").json()
    assert body["user"] is None
    assert set(body["permissions"]) == {"search", "analyze"}


def test_auth03_register_is_always_plain_user(env):
    srv, _ = env
    c = TestClient(srv.app)
    r = c.post("/api/auth/register", json={"username": "anh", "password": "12345678", "role": "admin"})
    assert r.status_code == 201
    assert r.json()["user"]["role"] == "user"
    assert c.get("/api/auth/me").json()["user"]["username"] == "anh"


def test_auth04_register_validation_and_duplicate(env):
    srv, _ = env
    c = TestClient(srv.app)
    assert c.post("/api/auth/register", json={"username": "x", "password": "12345678"}).status_code == 400
    assert c.post("/api/auth/register", json={"username": "binh", "password": "123"}).status_code == 400
    assert c.post("/api/auth/register", json={"username": "BOSS", "password": "12345678"}).status_code == 409


@pytest.mark.parametrize("method,url", [
    ("post", "/api/agent"), ("get", "/api/wer"), ("get", "/api/admin/users"), ("get", "/api/admin/system"),
])
def test_auth05_admin_endpoints_need_login_and_role(env, method, url):
    srv, store = env
    store.create("binh", "binh-password")
    assert getattr(TestClient(srv.app), method)(url).status_code == 401
    assert getattr(client_as(srv, "binh", "binh-password"), method)(url).status_code == 403


def test_auth06_admin_can_list_users(env):
    srv, store = env
    store.create("binh", "binh-password")
    users = client_as(srv, "boss", "boss-password").get("/api/admin/users").json()["users"]
    assert {u["username"] for u in users} == {"boss", "binh"}
    assert all("password_hash" not in u for u in users)


def test_auth07_grant_admin_takes_effect_and_revokes_old_session(env):
    srv, store = env
    uid = store.create("binh", "binh-password")["id"]
    binh = client_as(srv, "binh", "binh-password")
    admin = client_as(srv, "boss", "boss-password")
    assert admin.patch(f"/api/admin/users/{uid}", json={"role": "admin"}).json()["user"]["role"] == "admin"
    # Đổi vai trò → phiên cũ hết hiệu lực, phải đăng nhập lại để nhận quyền mới
    assert binh.get("/api/auth/me").json()["user"] is None
    binh = client_as(srv, "binh", "binh-password")
    assert binh.get("/api/admin/users").status_code == 200


def test_auth08_cannot_change_own_role_or_remove_last_admin(env):
    srv, store = env
    admin = client_as(srv, "boss", "boss-password")
    me = admin.get("/api/auth/me").json()["user"]["id"]
    assert admin.patch(f"/api/admin/users/{me}", json={"role": "user"}).status_code == 403
    assert admin.delete(f"/api/admin/users/{me}").status_code == 403
    assert store.count_admins() == 1


def test_auth09_invalid_role_and_missing_user(env):
    srv, store = env
    uid = store.create("binh", "binh-password")["id"]
    admin = client_as(srv, "boss", "boss-password")
    assert admin.patch(f"/api/admin/users/{uid}", json={"role": "root"}).status_code == 400
    assert admin.patch("/api/admin/users/999", json={"role": "admin"}).status_code == 404


def test_auth10_delete_user(env):
    srv, store = env
    uid = store.create("binh", "binh-password")["id"]
    admin = client_as(srv, "boss", "boss-password")
    assert admin.delete(f"/api/admin/users/{uid}").status_code == 200
    assert store.get(uid) is None


def test_auth11_wrong_password_then_throttled(env):
    srv, _ = env
    c = TestClient(srv.app)
    for _ in range(5):
        assert c.post("/api/auth/login", json={"username": "boss", "password": "sai"}).status_code == 401
    r = c.post("/api/auth/login", json={"username": "boss", "password": "boss-password"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_auth12_tampered_cookie_is_rejected(env):
    srv, _ = env
    c = client_as(srv, "boss", "boss-password")
    token = c.cookies.get("mm_session")
    body, sig = token.split(".")
    bad = body + "." + sig[:-2] + ("AA" if sig[-2:] != "AA" else "BB")
    c.cookies.clear()  # httpx >= 0.28 giu ca cookie cu (domain testserver.local); chi gui cookie bi sua
    c.cookies.set("mm_session", bad)
    assert c.get("/api/auth/me").json()["user"] is None


def test_auth13_logout_clears_session(env):
    srv, _ = env
    c = client_as(srv, "boss", "boss-password")
    c.post("/api/auth/logout")
    assert c.get("/api/auth/me").json()["user"] is None


def test_auth14_public_status_hides_internals(env):
    srv, _ = env
    body = TestClient(srv.app).get("/api/status").json()
    assert set(body) == {"ready", "stage", "error", "min_duration"}


def test_auth15_bootstrap_admin_from_env(env, monkeypatch):
    srv, store = env
    from webapp import auth
    monkeypatch.setenv("ADMIN_USERNAME", "owner")
    monkeypatch.setenv("ADMIN_PASSWORD", "owner-password")
    auth.bootstrap_admin()
    auth.bootstrap_admin()  # gọi lại không tạo trùng
    assert store.find("owner")["role"] == "admin"
