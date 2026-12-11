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
from app.profiling.profiler import profile_dataset
from app.relationship_analysis.graph_builder import build_relationship_analysis
from app.schemas.semantic import SemanticRelationshipHypothesis
from app.semantic_analysis.verifier import verify_semantic_hypotheses


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_p3.db"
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


def test_verify_mathematical_dependency_hypothesis():
    rng = np.random.default_rng(7)
    monthly = rng.uniform(3000, 9000, size=30)
    annual = monthly * 12.0
    unrelated = rng.normal(50, 10, size=30)
    df = pd.DataFrame(
        {
            "monthly_salary": monthly,
            "annual_salary": annual,
            "age_years": unrelated,
        }
    )
    profile = profile_dataset("ds1", df)
    rels = build_relationship_analysis("ds1", df, profile)

    hypotheses = [
        SemanticRelationshipHypothesis(
            source_feature="monthly_salary",
            related_feature="annual_salary",
            relationship_type="unit_conversion",
            explanation="Annual salary is 12x monthly salary.",
            supporting_context="Mean ratio is 12.",
            llm_confidence=0.90,
            suggested_verification_method="Linear regression / ratio check",
        ),
        SemanticRelationshipHypothesis(
            source_feature="monthly_salary",
            related_feature="age_years",
            relationship_type="conceptual_association",
            explanation="Older employees might earn more.",
            supporting_context="Domain hypothesis.",
            llm_confidence=0.45,
            suggested_verification_method="Pearson correlation",
        ),
    ]
    verified = verify_semantic_hypotheses(df, profile, rels, hypotheses)
    assert len(verified) == 2
    assert verified[0].verification_status == "verified"
    assert verified[0].distinction_category == "mathematically_dependent"
    assert verified[0].verification_metrics["linear_r2"] >= 0.995
    assert verified[1].distinction_category == "semantically_similar_only"


def test_ollama_offline_graceful_fallback(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "ollama_enabled", False)
    csv_bytes = b"emp_id,monthly_pay,annual_pay\n1,4000,48000\n2,5000,60000\n3,6000,72000\n4,7000,84000\n5,8000,96000\n"
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("pay.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    ds_id = up.json()["id"]

    # Statistical analysis must still succeed
    stat_resp = client.post(f"/api/datasets/{ds_id}/analyze/statistical")
    assert stat_resp.status_code == 200

    # Semantic analysis must fail gracefully
    sem_resp = client.post(f"/api/datasets/{ds_id}/analyze/semantic")
    assert sem_resp.status_code == 200
    data = sem_resp.json()
    assert data["status"] == "unavailable"
    assert data["ollama_available"] is False


def test_live_ollama_qwen3_semantic_analysis(client: TestClient):
    csv_bytes = (
        b"emp_id,monthly_salary,annual_salary,qty,unit_price,total_amount\n"
        b"1,4000,48000,2,50,100\n"
        b"2,5000,60000,5,20,100\n"
        b"3,6000,72000,3,30,90\n"
        b"4,7000,84000,4,25,100\n"
        b"5,8000,96000,1,80,80\n"
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("salary_orders.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"description": "Employee compensation and order line totals"},
    )
    ds_id = up.json()["id"]
    sem_resp = client.post(f"/api/datasets/{ds_id}/analyze/semantic")
    assert sem_resp.status_code == 200
    data = sem_resp.json()
    assert data["ollama_available"] is True
    assert data["status"] == "completed", f"Unexpected error: {data.get('error_message')}"
    assert len(data["column_interpretations"]) >= 3
