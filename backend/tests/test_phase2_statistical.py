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
    test_db = tmp_path / "test_p2.db"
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


def _build_ground_truth_csv() -> bytes:
    rng = np.random.default_rng(42)
    n = 60
    record_id = np.arange(1, n + 1)
    base_x = rng.normal(100.0, 15.0, size=n)
    derived_x = base_x * 12.0  # linear derived feature -> Pearson ~1.0, high VIF
    dup_x = base_x.copy()  # exact duplicate column
    const_col = np.full(n, "ACTIVE")
    near_const = ["YES"] * (n - 1) + ["NO"]
    noise = rng.normal(0.0, 1.0, size=n)

    # Inject outliers and missing values
    base_x_with_issues = base_x.copy()
    base_x_with_issues[0] = 500.0  # clear outlier
    base_x_with_issues[1] = np.nan
    base_x_with_issues[2] = np.nan

    target = (base_x > 100.0).astype(int)

    df = pd.DataFrame(
        {
            "record_id": record_id,
            "monthly_income": base_x_with_issues,
            "monthly_income_dup": dup_x,
            "annual_income": derived_x,
            "status_flag": const_col,
            "mostly_yes": near_const,
            "random_noise": noise,
            "approved": target,
        }
    )
    # Add one duplicate row
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    return df.to_csv(index=False).encode("utf-8")


def test_phase2_profiling_quality_and_relationships(client: TestClient):
    csv_bytes = _build_ground_truth_csv()
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("synthetic.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"target_column": "approved"},
    )
    assert upload.status_code == 201
    dataset_id = upload.json()["id"]

    run_resp = client.post(f"/api/datasets/{dataset_id}/analyze/statistical")
    assert run_resp.status_code == 200
    summary = run_resp.json()
    assert summary["status"] == "completed"
    assert summary["quality_summary"]["total_findings"] >= 5

    # Check Profile
    profile = client.get(f"/api/datasets/{dataset_id}/profile").json()
    assert profile["duplicate_row_count"] == 1
    cols = {c["name"]: c for c in profile["columns"]}
    assert cols["status_flag"]["is_constant"] is True
    assert cols["mostly_yes"]["is_near_constant"] is True
    assert cols["record_id"]["is_potential_identifier"] is True
    assert cols["monthly_income"]["missing_count"] == 2

    # Check Quality Findings
    quality = client.get(f"/api/datasets/{dataset_id}/quality").json()
    issue_types = {f["issue_type"] for f in quality["findings"]}
    assert "duplicate_rows" in issue_types
    assert "constant_feature" in issue_types
    assert "near_constant_feature" in issue_types
    assert "missing_values" in issue_types
    assert "outliers" in issue_types
    assert "potential_identifier" in issue_types

    # Check Relationships & NetworkX Graph
    rels = client.get(f"/api/datasets/{dataset_id}/relationships").json()
    assert abs(rels["spearman_matrix"]["monthly_income"]["annual_income"]) > 0.8
    assert abs(rels["pearson_matrix"]["monthly_income_dup"]["annual_income"]) > 0.99
    assert len(rels["vif_scores"]) >= 2
    assert len(rels["redundancy_clusters"]) >= 1
    assert len(rels["graph_nodes"]) == 8
    assert len(rels["graph_edges"]) >= 1
    assert len(rels["target_associations"]) >= 1
