import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_p56.db"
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


def test_optimisation_export_validation_and_report(client: TestClient):
    rng = np.random.default_rng(99)
    n = 40
    x1 = rng.normal(100, 20, size=n)
    x2 = rng.uniform(0, 1, size=n)
    x1_missing = x1.copy()
    x1_missing[0] = np.nan
    x1_missing[1] = np.nan
    df = pd.DataFrame(
        {
            "x1": x1_missing,
            "x2": x2,
            "const_col": ["FIXED"] * n,
            "target": (x1 > 100).astype(int),
        }
    )
    # Add duplicate row
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("opt_test.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
        data={"target_column": "target"},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # Generate recommendations
    recs = client.post(f"/api/datasets/{ds_id}/recommendations/generate").json()
    for rec in recs:
        if rec["feature_name"] in ("const_col", "x1", "__dataset__") and rec["decision_category"] in ("REMOVE", "TRANSFORM"):
            resp = client.patch(f"/api/datasets/{ds_id}/recommendations/{rec['id']}", json={"status": "approved"})
            assert resp.status_code == 200

    # Apply approved transformations
    opt_resp = client.post(f"/api/datasets/{ds_id}/optimise")
    assert opt_resp.status_code == 200
    opt_data = opt_resp.json()
    assert opt_data["rows_before"] == 41
    assert opt_data["rows_after"] == 40
    assert opt_data["columns_before"] == 4
    assert opt_data["columns_after"] == 3
    assert len(opt_data["applied_transformations"]) >= 2

    # Export CSV
    exp = client.get(f"/api/datasets/{ds_id}/export")
    assert exp.status_code == 200
    exported_df = pd.read_csv(io.StringIO(exp.text))
    assert "const_col" not in exported_df.columns
    assert int(exported_df["x1"].isna().sum()) == 0
    assert len(exported_df) == 40

    # Validate & Compare
    val_resp = client.post(f"/api/datasets/{ds_id}/validate")
    assert val_resp.status_code == 200
    val = val_resp.json()
    assert val["comparison"]["missing_reduction_pct"] == 100.0
    assert val["comparison"]["duplicate_reduction_pct"] == 100.0
    assert val["downstream_evaluation"]["available"] is True
    assert val["downstream_evaluation"]["task_type"] == "classification"
    assert val["downstream_evaluation"]["optimised_metrics"]["accuracy"] is not None

    # Download Markdown Report
    rep = client.get(f"/api/datasets/{ds_id}/report")
    assert rep.status_code == 200
    assert "TabularOptima Technical Audit Report" in rep.text
