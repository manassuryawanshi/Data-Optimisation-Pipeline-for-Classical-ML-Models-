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
    test_db = tmp_path / "test_p4.db"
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


def test_recommendations_generation_and_human_approval(client: TestClient):
    rng = np.random.default_rng(10)
    n = 30
    x = rng.normal(50, 10, size=n)
    x_missing = x.copy()
    x_missing[0] = np.nan
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "feature_a": x_missing,
            "feature_a_dup": x_missing.copy(),
            "const_col": ["SAME"] * n,
            "target": (x > 50).astype(int),
        }
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("rec_test.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
        data={"target_column": "target"},
    )
    ds_id = up.json()["id"]

    # Generate recommendations
    gen = client.post(f"/api/datasets/{ds_id}/recommendations/generate")
    assert gen.status_code == 200
    recs = gen.json()
    assert len(recs) >= 4

    by_feat = {r["feature_name"]: r for r in recs}
    assert by_feat["target"]["decision_category"] == "KEEP"
    assert by_feat["const_col"]["decision_category"] == "REMOVE"
    assert by_feat["id"]["decision_category"] == "REVIEW"
    assert all(r["status"] == "pending" for r in recs)

    # Approve const_col removal
    rec_id = by_feat["const_col"]["id"]
    upd = client.patch(
        f"/api/datasets/{ds_id}/recommendations/{rec_id}",
        json={"status": "approved"},
    )
    assert upd.status_code == 200
    assert upd.json()["status"] == "approved"
