from pathlib import Path

from fastapi.testclient import TestClient

from equivault.api import app


client = TestClient(app)
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def post_audit(name: str, **data: str):
    payload = {
        "target_column": "loan_default",
        "protected_column": "gender",
        "quasi_identifiers": "age,zip_code",
    }
    payload.update(data)
    return client.post(
        "/api/audit",
        files={"file": (name, fixture_bytes(name), "text/csv")},
        data=payload,
    )


def test_root_serves_html() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "EquiVault" in response.text


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_audit_endpoint_returns_ranked_techniques() -> None:
    response = post_audit("balanced.csv", sensitive_column="income_band")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["recommendation"]["optimal_technique"]
    assert len(payload["techniques"]) == 4
    assert payload["techniques"][0]["recommendation_score"] >= payload["techniques"][-1]["recommendation_score"]
    assert payload["profile"]["minority_group"] in {"F", "M"}


def test_audit_accepts_single_class_targets() -> None:
    response = post_audit("single_class.csv", sensitive_column="income_band")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["baseline"]["f1_score"] == 1.0
    assert len(payload["techniques"]) == 4


def test_audit_handles_missing_protected_values_by_dropping_invalid_rows() -> None:
    response = post_audit("missing_protected.csv", sensitive_column="income_band")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["profile"]["row_count"] == 8


def test_audit_handles_missing_sensitive_values() -> None:
    response = post_audit("missing_sensitive.csv", sensitive_column="income_band")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["techniques"]) == 4


def test_audit_allows_blank_sensitive_column_selection() -> None:
    response = post_audit("balanced.csv")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["techniques"]) == 4


def test_audit_handles_three_protected_groups() -> None:
    response = post_audit("high_cardinality.csv", sensitive_column="income_band")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload["profile"]["protected_distribution"]) == {"F", "M", "NB"}


def test_audit_rejects_missing_columns_with_clear_message() -> None:
    response = post_audit("missing_columns.csv", sensitive_column="income_band")

    assert response.status_code == 400
    assert "missing required columns" in response.json()["detail"].lower()


def test_audit_rejects_blank_quasi_identifier_list() -> None:
    response = post_audit("balanced.csv", quasi_identifiers="   ")

    assert response.status_code == 400
    assert response.json()["detail"] == "At least one quasi-identifier is required."


def test_audit_rejects_tiny_multiclass_dataset_with_friendly_error() -> None:
    response = post_audit("tiny_multiclass.csv")

    assert response.status_code == 400
    assert "at least 6 usable rows" in response.json()["detail"]


def test_audit_rejects_empty_csv() -> None:
    response = client.post(
        "/api/audit",
        files={"file": ("empty.csv", b"", "text/csv")},
        data={
            "target_column": "loan_default",
            "protected_column": "gender",
            "quasi_identifiers": "age,zip_code",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded CSV is empty."


def test_audit_rejects_non_utf8_payloads() -> None:
    response = client.post(
        "/api/audit",
        files={"file": ("bad.csv", b"\xff\xfe\x00\x00", "text/csv")},
        data={
            "target_column": "loan_default",
            "protected_column": "gender",
            "quasi_identifiers": "age,zip_code",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file must be UTF-8 encoded CSV data."
