import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pyreadstat
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, Dataset, get_db
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_uni.db"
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
        yield test_client, TestingSessionLocal
    app.dependency_overrides.clear()


def test_adult_census_headerless_data_inspect_and_confirm(client):
    test_client, SessionLocal = client
    adult_data = (
        b"39, State-gov, 77516, Bachelors, 13, <=50K\n"
        b"50, Self-emp-not-inc, 83311, Bachelors, 13, <=50K\n"
        b"38, ?, 215646, HS-grad, 9, <=50K\n"
        b"53, Private, 234721, 11th, 7, >50K\n"
    )
    insp = test_client.post(
        "/api/datasets/inspect",
        files={"file": ("adult.data", io.BytesIO(adult_data), "text/plain")},
    )
    assert insp.status_code == 200
    data = insp.json()
    assert data["detected_format"] == "delimited_text"
    assert data["has_header"] is False
    assert data["generated_column_names"] is True
    assert data["needs_confirmation"] is True
    assert "?" in data["missing_markers_detected"]
    assert data["header_source"] == "system_inferred"
    assert len(data["header_suggestions"]) == 6

    # Confirm import with user-provided column names
    custom_cols = ["age", "workclass", "fnlwgt", "education", "education_num", "income"]
    conf = test_client.post(
        "/api/datasets/confirm-import",
        json={
            "staging_id": data["staging_id"],
            "delimiter": ",",
            "has_header": False,
            "custom_columns": custom_cols,
            "target_column": "income",
        },
    )
    assert conf.status_code == 201
    ds = conf.json()
    assert ds["row_count"] == 4
    assert ds["column_count"] == 6
    assert [c["name"] for c in ds["schema_info"]] == custom_cols

    # Verify original source file preserved untouched and profiling works
    db = SessionLocal()
    ds_row = db.query(Dataset).filter(Dataset.id == ds["id"]).first()
    assert Path(ds_row.source_file_path).read_bytes() == adult_data
    db.close()

    prof = test_client.get(f"/api/datasets/{ds['id']}/profile")
    assert prof.status_code == 200
    assert prof.json()["total_missing_cells"] == 1


def test_csv_latin1_and_tsv(client):
    test_client, _ = client
    latin_csv = "city,val\nSão Paulo,10\nMünchen,20\n".encode("latin-1")
    r1 = test_client.post(
        "/api/datasets/upload",
        files={"file": ("cities.csv", io.BytesIO(latin_csv), "text/csv")},
    )
    assert r1.status_code == 201
    assert r1.json()["row_count"] == 2

    tsv_bytes = b"a\tb\tc\n1\t2\t3\n4\t5\t6\n"
    r2 = test_client.post(
        "/api/datasets/upload",
        files={"file": ("sample.tsv", io.BytesIO(tsv_bytes), "text/tab-separated-values")},
    )
    assert r2.status_code == 201
    assert r2.json()["column_count"] == 3


def test_excel_multisheet_inspect_and_confirm(client):
    test_client, _ = client
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"x": [1, 2], "y": [3, 4]}).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame({"emp_id": [10, 20, 30], "dept": ["Eng", "Sales", "HR"], "score": [90, 85, 88]}).to_excel(
            writer, sheet_name="Employees", index=False
        )
    buf.seek(0)

    insp = test_client.post(
        "/api/datasets/inspect",
        files={"file": ("workbook.xlsx", buf, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert insp.status_code == 200
    info = insp.json()
    assert info["detected_format"] == "excel_xlsx"
    assert info["available_sheets"] == ["Summary", "Employees"]
    assert info["needs_confirmation"] is True

    conf = test_client.post(
        "/api/datasets/confirm-import",
        json={"staging_id": info["staging_id"], "sheet_name": "Employees"},
    )
    assert conf.status_code == 201
    ds = conf.json()
    assert ds["row_count"] == 3
    assert ds["column_count"] == 3
    assert ds["import_metadata"]["worksheet"] == "Employees"


def test_nested_json_and_invalid_json(client):
    test_client, _ = client
    nested = json.dumps(
        [
            {"id": 1, "user": {"name": "Alice", "age": 30}, "score": 95},
            {"id": 2, "user": {"name": "Bob", "age": 25}, "score": 88},
        ]
    ).encode("utf-8")
    r = test_client.post(
        "/api/datasets/upload",
        files={"file": ("users.json", io.BytesIO(nested), "application/json")},
    )
    assert r.status_code == 201
    ds = r.json()
    col_names = {c["name"] for c in ds["schema_info"]}
    assert "user.name" in col_names
    assert "user.age" in col_names

    bad_json = b'{"scalar": 123, "flag": true}'
    bad = test_client.post(
        "/api/datasets/upload",
        files={"file": ("bad.json", io.BytesIO(bad_json), "application/json")},
    )
    assert bad.status_code == 400


def test_arff_with_nominal_and_missing(client):
    test_client, _ = client
    arff_bytes = (
        b"@relation weather\n"
        b"@attribute outlook {sunny, overcast, rainy}\n"
        b"@attribute temperature numeric\n"
        b"@attribute play {yes, no}\n"
        b"@data\n"
        b"sunny, 85, no\n"
        b"overcast, ?, yes\n"
        b"rainy, 70, yes\n"
    )
    r = test_client.post(
        "/api/datasets/upload",
        files={"file": ("weather.arff", io.BytesIO(arff_bytes), "text/plain")},
    )
    assert r.status_code == 201
    ds = r.json()
    assert ds["detected_format"] == "arff"
    assert ds["row_count"] == 3
    assert ds["import_metadata"]["arff_relation"] == "weather"
    assert "outlook" in ds["import_metadata"]["arff_nominal_attributes"]


def test_parquet_stata_and_spss(client, tmp_path: Path):
    test_client, _ = client
    df = pd.DataFrame({"id": [1, 2, 3], "val": [1.5, 2.5, 3.5], "grp": ["A", "B", "A"]})

    # Parquet
    pq_buf = io.BytesIO()
    df.to_parquet(pq_buf, index=False)
    pq_buf.seek(0)
    r_pq = test_client.post(
        "/api/datasets/upload",
        files={"file": ("data.parquet", pq_buf, "application/octet-stream")},
    )
    assert r_pq.status_code == 201
    assert r_pq.json()["detected_format"] == "parquet"
    assert r_pq.json()["row_count"] == 3

    # Export as CSV regardless of Parquet input
    exp = test_client.get(f"/api/datasets/{r_pq.json()['id']}/export")
    assert exp.status_code == 200
    assert len(pd.read_csv(io.StringIO(exp.text))) == 3

    # Stata (.dta)
    dta_buf = io.BytesIO()
    df.to_stata(dta_buf, write_index=False)
    dta_buf.seek(0)
    r_dta = test_client.post(
        "/api/datasets/upload",
        files={"file": ("data.dta", dta_buf, "application/octet-stream")},
    )
    assert r_dta.status_code == 201
    assert r_dta.json()["detected_format"] == "stata"

    # SPSS (.sav)
    sav_path = tmp_path / "data.sav"
    pyreadstat.write_sav(df, str(sav_path))
    r_sav = test_client.post(
        "/api/datasets/upload",
        files={"file": ("data.sav", io.BytesIO(sav_path.read_bytes()), "application/octet-stream")},
    )
    assert r_sav.status_code == 201
    assert r_sav.json()["detected_format"] == "spss"


def test_zip_multi_entry_and_unsafe_traversal_rejected(client):
    test_client, _ = client
    z_buf = io.BytesIO()
    with zipfile.ZipFile(z_buf, "w") as zf:
        zf.writestr("first.csv", "a,b\n1,2\n3,4\n")
        zf.writestr("second.tsv", "x\ty\tz\n10\t20\t30\n40\t50\t60\n")
    z_buf.seek(0)

    insp = test_client.post(
        "/api/datasets/inspect",
        files={"file": ("bundle.zip", z_buf, "application/zip")},
    )
    assert insp.status_code == 200
    info = insp.json()
    assert info["detected_format"] == "zip"
    assert set(info["available_zip_entries"]) == {"first.csv", "second.tsv"}

    conf = test_client.post(
        "/api/datasets/confirm-import",
        json={"staging_id": info["staging_id"], "zip_entry": "second.tsv"},
    )
    assert conf.status_code == 201
    assert conf.json()["column_count"] == 3

    # Unsafe path traversal inside ZIP must be rejected
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.csv", "a,b\n1,2\n")
    bad_zip.seek(0)
    bad_resp = test_client.post(
        "/api/datasets/inspect",
        files={"file": ("evil.zip", bad_zip, "application/zip")},
    )
    assert bad_resp.status_code == 400
