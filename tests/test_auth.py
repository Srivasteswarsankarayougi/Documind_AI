"""Authentication and JWT security tests."""

from datetime import timedelta

from fastapi.testclient import TestClient

from backend.core.security import create_access_token


def test_register_login_and_me(client: TestClient) -> None:
    reg = client.post(
        "/api/auth/register",
        json={
            "username": "alice",
            "email": "alice@example.com",
            "password": "SecurePassword123!",
        },
    )
    assert reg.status_code == 201
    data = reg.json()
    assert "access_token" in data
    assert data["user"]["username"] == "alice"
    assert "password_hash" not in data["user"]

    # Login with username
    login_u = client.post(
        "/api/auth/login",
        json={"username_or_email": "alice", "password": "SecurePassword123!"},
    )
    assert login_u.status_code == 200
    token = login_u.json()["access_token"]

    # Login with email
    login_e = client.post(
        "/api/auth/login",
        json={"username_or_email": "alice@example.com", "password": "SecurePassword123!"},
    )
    assert login_e.status_code == 200

    # /me endpoint
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"


def test_duplicate_registration_rejected(client: TestClient) -> None:
    payload = {
        "username": "bob",
        "email": "bob@example.com",
        "password": "SecurePassword123!",
    }
    assert client.post("/api/auth/register", json=payload).status_code == 201
    dup = client.post("/api/auth/register", json=payload)
    assert dup.status_code == 409


def test_invalid_login_and_expired_token(client: TestClient) -> None:
    client.post(
        "/api/auth/register",
        json={
            "username": "charlie",
            "email": "charlie@example.com",
            "password": "SecurePassword123!",
        },
    )
    bad = client.post(
        "/api/auth/login",
        json={"username_or_email": "charlie", "password": "WrongPassword"},
    )
    assert bad.status_code == 401

    # Missing auth
    assert client.get("/api/auth/me").status_code == 401

    # Expired token
    expired_token = create_access_token(
        subject="1", expires_delta=timedelta(minutes=-5)
    )
    expired_resp = client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {expired_token}"}
    )
    assert expired_resp.status_code == 401
