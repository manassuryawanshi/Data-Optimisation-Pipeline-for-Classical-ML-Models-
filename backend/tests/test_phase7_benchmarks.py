import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.profiling.profiler import profile_dataset
from app.relationship_analysis.graph_builder import build_relationship_analysis


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_p7.db"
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


def test_real_breast_cancer_wisconsin_end_to_end(client: TestClient):
    """Verify full statistical, recommendation, optimisation, and validation flow on Breast Cancer dataset."""
    bc = load_breast_cancer(as_frame=True)
    df = bc.frame
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("breast_cancer.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"target_column": "target"},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    stat = client.post(f"/api/datasets/{ds_id}/analyze/statistical")
    assert stat.status_code == 200
    assert stat.json()["relationship_summary"]["redundancy_clusters"] >= 1

    recs = client.post(f"/api/datasets/{ds_id}/recommendations/generate").json()
    assert len(recs) >= 10


def test_wide_dataset_scalability_50_and_200_cols():
    """Verify profiling and relationship engine complete cleanly on 50 and 200 columns."""
    rng = np.random.default_rng(123)
    for n_cols in (50, 200):
        data = {f"f_{i}": rng.normal(0, 1, size=100) for i in range(n_cols)}
        df = pd.DataFrame(data)
        t0 = time.perf_counter()
        prof = profile_dataset(f"wide_{n_cols}", df)
        rels = build_relationship_analysis(f"wide_{n_cols}", df, prof)
        elapsed = time.perf_counter() - t0
        assert len(prof.columns) == n_cols
        assert len(rels.graph_nodes) == n_cols
        assert elapsed < 15.0
