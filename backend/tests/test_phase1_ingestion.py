import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test.db"
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    upload_dir.mkdir()
    processed_dir.mkdir()

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processed_dir", processed_dir)

    engine = create_engine(f"sqlite:///{test_db}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["ollama_model"] == settings.ollama_model


def test_upload_preview_and_target_flow(client: TestClient):
    csv_bytes = (
        b"id,age,salary,department,hired_date,active,target\n"
        b"1,28,50000,Engineering,2022-01-15,true,1\n"
        b"2,35,72000,Sales,2020-05-20,false,0\n"
        b"3,,61000,Engineering,2021-08-01,true,1\n"
    )
    upload_resp = client.post(
        "/api/datasets/upload",
        files={"file": ("employees.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"description": "Employee sample dataset"},
    )
    assert upload_resp.status_code == 201
    dataset = upload_resp.json()
    assert dataset["row_count"] == 3
    assert dataset["column_count"] == 7
    assert dataset["memory_usage_bytes"] > 0

    types = {col["name"]: col["inferred_type"] for col in dataset["schema_info"]}
    assert types["age"] == "numerical"
    assert types["department"] == "categorical"
    assert types["hired_date"] == "datetime"
    assert types["active"] == "boolean"

    dataset_id = dataset["id"]

    # Preview with pagination
    prev_resp = client.get(f"/api/datasets/{dataset_id}/preview?offset=0&limit=2")
    assert prev_resp.status_code == 200
    preview = prev_resp.json()
    assert preview["total_rows"] == 3
    assert len(preview["rows"]) == 2

    # Set target column
    target_resp = client.patch(
        f"/api/datasets/{dataset_id}/target",
        json={"target_column": "target"},
    )
    assert target_resp.status_code == 200
    assert target_resp.json()["target_column"] == "target"

    # List datasets
    list_resp = client.get("/api/datasets")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1


def test_reject_invalid_and_empty_csv(client: TestClient):
    bad_ext = client.post(
        "/api/datasets/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert bad_ext.status_code == 400

    empty_csv = client.post(
        "/api/datasets/upload",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert empty_csv.status_code == 400

    header_only = client.post(
        "/api/datasets/upload",
        files={"file": ("headers.csv", io.BytesIO(b"a,b,c\n"), "text/csv")},
    )
    assert header_only.status_code == 400
