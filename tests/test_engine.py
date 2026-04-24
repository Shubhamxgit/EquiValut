from pathlib import Path

from equivault.engine import EquiVaultEngine
from equivault.models import AuditConfig


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def test_engine_returns_four_techniques_for_balanced_dataset() -> None:
    report = EquiVaultEngine().analyze_csv(
        fixture_bytes("balanced.csv"),
        AuditConfig(
            target_column="loan_default",
            protected_column="gender",
            quasi_identifiers=["age", "zip_code"],
            sensitive_column="income_band",
        ),
    )

    assert len(report.techniques) == 4
    assert report.recommendation["optimal_technique"] in {item.technique for item in report.techniques}


def test_engine_respects_custom_weights_and_parameters() -> None:
    report = EquiVaultEngine().analyze_csv(
        fixture_bytes("high_cardinality.csv"),
        AuditConfig(
            target_column="loan_default",
            protected_column="gender",
            quasi_identifiers=["age", "zip_code"],
            sensitive_column="income_band",
            k_value=4,
            l_value=2,
            t_threshold=0.15,
            epsilon=0.5,
            utility_weight=0.2,
            fairness_weight=0.5,
            privacy_weight=0.3,
        ),
    )

    assert report.config.epsilon == 0.5
    assert all(0.0 <= item.privacy_score <= 1.0 for item in report.techniques)
    assert all(0.0 <= item.fairness_score <= 1.0 for item in report.techniques)
