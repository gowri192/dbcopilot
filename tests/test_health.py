from fastapi.testclient import TestClient

from app.main import create_app


def test_health_ok_and_no_secrets(settings):
    r = TestClient(create_app(settings)).get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["max_rows"] == 200
    text = r.text
    assert "SECRET" not in text and "sk-" not in text and "mssql" not in text