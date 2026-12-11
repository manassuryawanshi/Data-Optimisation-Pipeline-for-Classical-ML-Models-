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
from app.optimisation.pipeline import apply_approved_transformations


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_edge.db"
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


def test_skip_redundant_imputation_when_column_dropped():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [10, 20, 30]})
    recs = [
        {"id": "r1", "status": "approved", "action_payload": {"action": "impute_mean", "column": "a"}},
        {"id": "r2", "status": "approved", "action_payload": {"action": "drop_column", "column": "a"}},
    ]
    out_df, applied, _, skipped = apply_approved_transformations(df, recs)
    assert "a" not in out_df.columns
    assert [a["transformation_type"] for a in applied] == ["drop_column"]
    assert len(skipped) == 1
    assert skipped[0]["transformation_type"] == "impute_mean"


@pytest.mark.parametrize(
    "name,csv_content",
    [
        ("single_row", b"col1,col2\n10,hello\n"),
        ("single_col", b"only_col\n1\n2\n3\n"),
        ("all_null_col", b"a,all_null\n1,\n2,\n3,\n"),
        ("categorical_only", b"c1,c2\nA,X\nB,Y\nA,X\nC,Z\n"),
        ("infinite_vals", b"x,y\n1.0,2.0\ninf,3.0\n-inf,4.0\n5.0,6.0\n"),
        ("duplicate_headers", b"dup,dup,val\n1,2,3\n4,5,6\n7,8,9\n"),
    ],
)
def test_edge_case_datasets_do_not_crash(client: TestClient, name: str, csv_content: bytes):
    up = client.post(
        "/api/datasets/upload",
        files={"file": (f"{name}.csv", io.BytesIO(csv_content), "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    stat = client.post(f"/api/datasets/{ds_id}/analyze/statistical")
    assert stat.status_code == 200

    recs = client.post(f"/api/datasets/{ds_id}/recommendations/generate")
    assert recs.status_code == 200

    val = client.post(f"/api/datasets/{ds_id}/validate")
    assert val.status_code == 200
    assert val.json()["has_optimised_version"] is False
