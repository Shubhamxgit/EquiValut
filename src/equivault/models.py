from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AuditConfig(BaseModel):
    target_column: str
    protected_column: str
    quasi_identifiers: list[str]
    sensitive_column: str | None = None
    k_value: int = 5
    l_value: int = 3
    t_threshold: float = 0.2
    epsilon: float = 1.0
    utility_weight: float = 0.4
    fairness_weight: float = 0.35
    privacy_weight: float = 0.25


class TechniqueReport(BaseModel):
    technique: str
    privacy_score: float
    utility_score: float
    utility_retention: float
    fairness_score: float
    disparate_impact_ratio: float
    equal_opportunity_gap: float
    error_rate_gap: float
    f1_score: float
    accuracy: float
    recommendation_score: float
    notes: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    config: AuditConfig
    profile: dict[str, Any]
    baseline: dict[str, float]
    techniques: list[TechniqueReport]
    recommendation: dict[str, Any]
