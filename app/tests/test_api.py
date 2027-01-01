"""Kiểm thử đơn vị cho các endpoint cơ bản của FastAPI Backend (/health, /chat, /upload)."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    """Endpoint GET /health phải trả về HTTP 200 và status='ok'."""
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_upload_rejects_unsupported_file():
    """Endpoint POST /upload phải từ chối file không phải .pdf hoặc .docx."""
    res = client.post(
        "/upload",
        files={"file": ("malware.exe", b"dummy", "application/octet-stream")},
    )
    assert res.status_code == 400
