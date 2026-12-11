import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_wine
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.ingestion.header_inference import infer_headers_for_dataframe
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_final.db"
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    staging_dir = tmp_path / "staging"
    upload_dir.mkdir()
    processed_dir.mkdir()
    staging_dir.mkdir()

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processed_dir", processed_dir)
    import app.ingestion.universal as uni_mod
    monkeypatch.setattr(uni_mod, "STAGING_DIR", staging_dir)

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


def test_header_inference_deterministic_and_neutral_fallback():
    df = pd.DataFrame(
        {
            0: [25, 31, 28, 35, 42, 19, 50, 61, 23, 39],
            1: ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
            2: ["Pune", "Mumbai", "Delhi", "Bangalore", "Chennai", "Pune", "Delhi", "Mumbai", "Pune", "Delhi"],
            3: [45000, 62000, 51000, 74000, 88000, 32000, 95000, 110000, 41000, 67000],
        }
    )
    suggestions = infer_headers_for_dataframe(df, use_llm=False)
    assert len(suggestions) == 4
    assert suggestions[1].suggested_name == "gender"
    assert suggestions[1].confidence == "high"
    assert suggestions[0].suggested_name == "age_or_count"
    assert suggestions[2].suggested_name == "column_3"  # neutral fallback when uncertain


def test_wine_quality_and_canonical_md_pdf_json_reports(client: TestClient):
    wine = load_wine(as_frame=True)
    df = wine.frame
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("wine_quality.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"target_column": "target"},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    assert client.post(f"/api/datasets/{ds_id}/analyze/statistical").status_code == 200
    recs = client.post(f"/api/datasets/{ds_id}/recommendations/generate").json()
    assert len(recs) == len(df.columns)

    # Approve first TRANSFORM if present, else check validation & reports directly
    md_resp = client.get(f"/api/datasets/{ds_id}/report")
    pdf_resp = client.get(f"/api/datasets/{ds_id}/report/pdf")
    json_resp = client.get(f"/api/datasets/{ds_id}/report/json")

    assert md_resp.status_code == 200
    assert "## 1. Executive Summary" in md_resp.text
    assert "## 12. Limitations & Unresolved Issues" in md_resp.text

    assert pdf_resp.status_code == 200
    assert pdf_resp.content[:5] == b"%PDF-"
    assert len(pdf_resp.content) > 3000

    assert json_resp.status_code == 200
    parsed = json.loads(json_resp.text)
    assert parsed["executive_summary"]["dataset_name"] == "wine_quality.csv"
    assert len(parsed["column_profiling"]) == len(df.columns)
    assert parsed["reproducibility_metadata"]["source_file_sha256"] is not None
    assert parsed["ml_validation"]["available"] is True
    assert parsed["ml_validation"]["task_type"] == "classification"


def test_bank_marketing_mixed_dataset(client: TestClient):
    rng = np.random.default_rng(2026)
    n = 60
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, size=n),
            "job": rng.choice(["admin.", "technician", "services", "management"], size=n),
            "marital": rng.choice(["married", "single", "divorced"], size=n),
            "balance": rng.normal(1500, 800, size=n),
            "housing": rng.choice(["yes", "no"], size=n),
            "duration": rng.integers(30, 600, size=n),
            "subscribed": rng.choice(["no", "yes"], size=n, p=[0.8, 0.2]),
        }
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("bank_marketing.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
        data={"target_column": "subscribed"},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]
    assert client.post(f"/api/datasets/{ds_id}/analyze/statistical").status_code == 200
    val = client.post(f"/api/datasets/{ds_id}/validate").json()
    assert val["downstream_evaluation"]["available"] is True
    assert val["downstream_evaluation"]["class_distribution"] is not None


def test_high_dimensional_500_col_benchmark(client: TestClient):
    rng = np.random.default_rng(77)
    n_rows, n_cols = 80, 500
    data = {f"f_{i}": rng.normal(0, 1, size=n_rows) for i in range(n_cols)}
    df = pd.DataFrame(data)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    t0 = time.perf_counter()
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("wide_500.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]
    t_ingest = time.perf_counter() - t0

    t1 = time.perf_counter()
    stat = client.post(f"/api/datasets/{ds_id}/analyze/statistical")
    assert stat.status_code == 200
    t_stat = time.perf_counter() - t1

    t2 = time.perf_counter()
    pdf = client.get(f"/api/datasets/{ds_id}/report/pdf")
    assert pdf.status_code == 200
    assert pdf.content[:5] == b"%PDF-"
    t_pdf = time.perf_counter() - t2

    print(f"500-col benchmark: ingest={t_ingest:.2f}s, stat={t_stat:.2f}s, pdf={t_pdf:.2f}s")
    assert t_ingest < 15.0
    assert t_stat < 45.0
    assert t_pdf < 15.0
