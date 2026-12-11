import io
from datetime import date
from pathlib import Path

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

ATTACHED_CSV = Path("/Users/manassurvyawanshi/Downloads/tabular_optimisation_test_dataset.csv")


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_audit.db"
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


@pytest.mark.skipif(not ATTACHED_CSV.exists(), reason="Attached test CSV not present")
def test_attached_dataset_full_audit_regressions(client: TestClient):
    raw_bytes = ATTACHED_CSV.read_bytes()
    orig_df = pd.read_csv(ATTACHED_CSV)

    # 1. Upload with target_column='churned'
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("tabular_optimisation_test_dataset.csv", io.BytesIO(raw_bytes), "text/csv")},
        data={"target_column": "churned", "description": "Customer churn dataset"},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # 2. Statistical analysis & ground-truth checks
    stat = client.post(f"/api/datasets/{ds_id}/analyze/statistical")
    assert stat.status_code == 200
    profile = client.get(f"/api/datasets/{ds_id}/profile").json()
    assert profile["row_count"] == len(orig_df)
    assert profile["column_count"] == len(orig_df.columns)
    assert profile["duplicate_row_count"] == int(orig_df.duplicated().sum())
    assert profile["total_missing_cells"] == int(orig_df.isna().sum().sum())

    cols = {c["name"]: c for c in profile["columns"]}
    assert cols["constant_flag"]["is_constant"] is True
    assert cols["constant_flag"]["unique_count"] == 1
    assert cols["near_constant_flag"]["is_near_constant"] is True
    assert cols["near_constant_flag"]["unique_count"] == 2
    assert cols["customer_id"]["is_potential_identifier"] is True

    # Ensure identifier & target are excluded from VIF feature-feature matrix
    rels = client.get(f"/api/datasets/{ds_id}/relationships").json()
    vif_features = {v["feature"] for v in rels["vif_scores"]}
    assert "customer_id" not in vif_features
    assert "churned" not in vif_features

    # 3. Verify Age/DOB & Composite Formula verification in Python
    df_loaded = pd.read_csv(ATTACHED_CSV)
    prof_obj = profile_dataset(ds_id, df_loaded)
    rels_obj = build_relationship_analysis(ds_id, df_loaded, prof_obj, "churned")
    hyps = [
        SemanticRelationshipHypothesis(
            source_feature="age",
            related_feature="date_of_birth",
            relationship_type="temporal_link",
            explanation="Age may be derived from date_of_birth.",
            supporting_context="Demographic columns",
            llm_confidence=0.80,
            suggested_verification_method="Completed years calculation",
        ),
        SemanticRelationshipHypothesis(
            source_feature="quantity",
            related_feature="total_amount",
            relationship_type="composite_component",
            explanation="total_amount = quantity * unit_price",
            supporting_context="Transactional columns",
            llm_confidence=0.85,
            suggested_verification_method="Product formula check",
        ),
    ]
    verified = verify_semantic_hypotheses(
        df_loaded, prof_obj, rels_obj, hyps, reference_date=date(2026, 1, 1)
    )
    assert verified[0].distinction_category == "temporal_derived"
    assert verified[0].verification_status == "verified"
    assert verified[0].verification_metrics["exact_match_ratio"] >= 0.99
    assert verified[1].distinction_category == "composite_formula"
    assert verified[1].verification_status == "verified"

    # 4. Recommendations: identifier is exclude_from_modelling (not drop_column)
    recs = client.post(f"/api/datasets/{ds_id}/recommendations/generate").json()
    id_rec = next(r for r in recs if r["feature_name"] == "customer_id")
    assert id_rec["suggested_action"]["action"] == "exclude_from_modelling"
    assert id_rec["execution_status"] == "not_applied"

    # Approve duplicate row removal, constant_flag drop, customer_id exclude_from_modelling, and imputations
    for r in recs:
        act = r["suggested_action"]["action"]
        if act in ("drop_duplicate_rows", "drop_column", "exclude_from_modelling", "impute_mean", "impute_median", "impute_mode"):
            resp = client.patch(f"/api/datasets/{ds_id}/recommendations/{r['id']}", json={"status": "approved"})
            assert resp.status_code == 200

    # 5. Apply approved transformations once
    opt1 = client.post(f"/api/datasets/{ds_id}/optimise")
    assert opt1.status_code == 200
    opt_data = opt1.json()
    assert opt_data["rows_after"] == 1000
    assert opt_data["columns_after"] == 17  # only constant_flag dropped; customer_id & churned preserved!

    # Repeated optimise must NOT re-execute already-applied recommendations
    opt2 = client.post(f"/api/datasets/{ds_id}/optimise")
    assert opt2.status_code == 400

    # Cannot modify approval status after execution
    locked_resp = client.patch(
        f"/api/datasets/{ds_id}/recommendations/{id_rec['id']}",
        json={"status": "rejected"},
    )
    assert locked_resp.status_code == 400

    # 6. Exported CSV preserves customer_id and churned, removes constant_flag, has 0 missing
    exp = client.get(f"/api/datasets/{ds_id}/export")
    assert exp.status_code == 200
    exp_df = pd.read_csv(io.StringIO(exp.text))
    assert "customer_id" in exp_df.columns
    assert "churned" in exp_df.columns
    assert "constant_flag" not in exp_df.columns
    assert int(exp_df.isna().sum().sum()) == 0
    assert int(exp_df.duplicated().sum()) == 0

    # 7. Downstream evaluation with churned target & customer_id excluded from modelling
    val = client.post(f"/api/datasets/{ds_id}/validate").json()
    eval_res = val["downstream_evaluation"]
    assert eval_res["available"] is True
    assert eval_res["task_type"] == "classification"
    assert "customer_id" in eval_res["excluded_modelling_columns"]
    assert eval_res["optimised_metrics"]["roc_auc"] is not None
    assert eval_res["optimised_metrics"]["pr_auc"] is not None
    assert eval_res["class_distribution"] is not None
