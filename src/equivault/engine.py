from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .models import AuditConfig, AuditReport, TechniqueReport


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _normalize_numeric(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    return pd.to_numeric(series, errors="coerce")


class EquiVaultEngine:
    def analyze_csv(self, raw_csv: bytes, config: AuditConfig) -> AuditReport:
        try:
            dataframe = pd.read_csv(StringIO(raw_csv.decode("utf-8")))
        except UnicodeDecodeError as exc:
            raise ValueError("The uploaded file must be UTF-8 encoded CSV data.") from exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV is empty.") from exc
        dataframe = dataframe.dropna(subset=[config.target_column, config.protected_column]).copy()
        if dataframe.empty:
            raise ValueError("The uploaded dataset has no usable rows after removing missing target/protected values.")
        self._validate_columns(dataframe, config)
        self._validate_dataset_size(dataframe, config)

        profile = self._profile_dataset(dataframe, config)
        train_df, test_df = self._split_dataset(dataframe, config)
        baseline_model = self._fit_model(train_df, config)
        baseline_predictions = baseline_model.predict(test_df.drop(columns=[config.target_column]))
        baseline_f1 = f1_score(test_df[config.target_column], baseline_predictions, average="weighted", zero_division=0)
        baseline_accuracy = accuracy_score(test_df[config.target_column], baseline_predictions)
        baseline_fairness = self._fairness_metrics(test_df, baseline_predictions, config)

        anonymized_variants = self._build_variants(train_df, config)
        techniques: list[TechniqueReport] = []
        for technique_name, variant_df, privacy_score, notes in anonymized_variants:
            model = self._fit_model(variant_df, config)
            predictions = model.predict(test_df.drop(columns=[config.target_column]))
            f1 = f1_score(test_df[config.target_column], predictions, average="weighted", zero_division=0)
            accuracy = accuracy_score(test_df[config.target_column], predictions)
            fairness = self._fairness_metrics(test_df, predictions, config)
            utility_retention = f1 / baseline_f1 if baseline_f1 else 0.0
            fairness_score = _clamp(
                1.0
                - 0.45 * fairness["equal_opportunity_gap"]
                - 0.35 * fairness["error_rate_gap"]
                - 0.20 * abs(1.0 - fairness["disparate_impact_ratio"])
            )
            recommendation_score = (
                config.utility_weight * utility_retention
                + config.fairness_weight * fairness_score
                + config.privacy_weight * privacy_score
            )
            techniques.append(
                TechniqueReport(
                    technique=technique_name,
                    privacy_score=round(privacy_score, 4),
                    utility_score=round(f1, 4),
                    utility_retention=round(utility_retention, 4),
                    fairness_score=round(fairness_score, 4),
                    disparate_impact_ratio=round(fairness["disparate_impact_ratio"], 4),
                    equal_opportunity_gap=round(fairness["equal_opportunity_gap"], 4),
                    error_rate_gap=round(fairness["error_rate_gap"], 4),
                    f1_score=round(f1, 4),
                    accuracy=round(accuracy, 4),
                    recommendation_score=round(recommendation_score, 4),
                    notes=notes,
                )
            )

        techniques.sort(key=lambda item: item.recommendation_score, reverse=True)
        winner = techniques[0]
        recommendation = {
            "optimal_technique": winner.technique,
            "summary": (
                f"{winner.technique} best balances privacy, utility, and fairness for this dataset. "
                f"It retained {winner.utility_retention:.0%} of baseline F1 while scoring "
                f"{winner.fairness_score:.0%} on the fairness composite."
            ),
        }
        baseline = {
            "f1_score": round(baseline_f1, 4),
            "accuracy": round(baseline_accuracy, 4),
            "disparate_impact_ratio": round(baseline_fairness["disparate_impact_ratio"], 4),
            "equal_opportunity_gap": round(baseline_fairness["equal_opportunity_gap"], 4),
            "error_rate_gap": round(baseline_fairness["error_rate_gap"], 4),
        }
        return AuditReport(
            config=config,
            profile=profile,
            baseline=baseline,
            techniques=techniques,
            recommendation=recommendation,
        )

    def _validate_columns(self, dataframe: pd.DataFrame, config: AuditConfig) -> None:
        required = {config.target_column, config.protected_column, *config.quasi_identifiers}
        if config.sensitive_column:
            required.add(config.sensitive_column)
        missing = [column for column in required if column not in dataframe.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    def _validate_dataset_size(self, dataframe: pd.DataFrame, config: AuditConfig) -> None:
        if len(dataframe) < 4:
            raise ValueError("The dataset needs at least 4 usable rows to run a stable audit.")

        class_counts = dataframe[config.target_column].value_counts()
        if len(class_counts) > 1 and len(dataframe) < 6:
            raise ValueError("The dataset needs at least 6 usable rows when the target has multiple classes.")

    def _profile_dataset(self, dataframe: pd.DataFrame, config: AuditConfig) -> dict[str, Any]:
        protected_distribution = (
            dataframe[config.protected_column].astype(str).value_counts(normalize=True).round(4).to_dict()
        )
        target_distribution = dataframe[config.target_column].astype(str).value_counts(normalize=True).round(4).to_dict()
        return {
            "row_count": int(len(dataframe)),
            "column_count": int(len(dataframe.columns)),
            "missing_cells": int(dataframe.isna().sum().sum()),
            "quasi_identifiers": config.quasi_identifiers,
            "protected_distribution": protected_distribution,
            "target_distribution": target_distribution,
            "minority_group": min(protected_distribution, key=protected_distribution.get),
        }

    def _split_dataset(self, dataframe: pd.DataFrame, config: AuditConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
        test_size = max(1, int(round(len(dataframe) * 0.25)))
        if len(dataframe) - test_size < 2:
            test_size = max(1, len(dataframe) - 2)
        target_counts = dataframe[config.target_column].value_counts()
        can_stratify = (
            dataframe[config.target_column].nunique() > 1
            and target_counts.min() >= 2
            and test_size >= dataframe[config.target_column].nunique()
        )
        stratify = dataframe[config.target_column] if can_stratify else None
        return train_test_split(dataframe, test_size=test_size, random_state=42, stratify=stratify)

    def _fit_model(self, dataframe: pd.DataFrame, config: AuditConfig) -> Pipeline:
        features = dataframe.drop(columns=[config.target_column])
        target = dataframe[config.target_column]
        if target.nunique() < 2:
            model = Pipeline(
                steps=[
                    ("preprocessor", "passthrough"),
                    ("classifier", DummyClassifier(strategy="constant", constant=target.iloc[0])),
                ]
            )
            model.fit(features, target)
            return model

        numeric_features = features.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = [column for column in features.columns if column not in numeric_features]

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_features,
                ),
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_features,
                ),
            ]
        )
        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(max_iter=800)),
            ]
        )
        model.fit(features, target)
        return model

    def _build_variants(
        self,
        dataframe: pd.DataFrame,
        config: AuditConfig,
    ) -> list[tuple[str, pd.DataFrame, float, list[str]]]:
        jobs = [
            ("k-anonymity", self._apply_k_anonymity),
            ("l-diversity", self._apply_l_diversity),
            ("t-closeness", self._apply_t_closeness),
            ("differential-privacy", self._apply_differential_privacy),
        ]
        results: list[tuple[str, pd.DataFrame, float, list[str]]] = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(func, dataframe.copy(), config) for _, func in jobs]
            for (name, _), future in zip(jobs, futures):
                variant_df, privacy_score, notes = future.result()
                results.append((name, variant_df, privacy_score, notes))
        return results

    def _apply_k_anonymity(self, dataframe: pd.DataFrame, config: AuditConfig) -> tuple[pd.DataFrame, float, list[str]]:
        df = dataframe.copy()
        notes: list[str] = []
        for column in config.quasi_identifiers:
            if pd.api.types.is_numeric_dtype(df[column]):
                numeric = _normalize_numeric(df[column])
                if numeric.nunique(dropna=True) >= config.k_value:
                    bins = min(6, max(2, config.k_value))
                    df[column] = pd.qcut(numeric, q=bins, duplicates="drop").astype(str)
                else:
                    df[column] = numeric.fillna(numeric.median()).round(-1)
            else:
                counts = df[column].astype(str).value_counts()
                rare = counts[counts < config.k_value].index
                df[column] = df[column].astype(str).replace(list(rare), "OTHER")

        grouped = df.groupby(config.quasi_identifiers, dropna=False)
        group_sizes = grouped[config.target_column].transform("size")
        suppressed = int((group_sizes < config.k_value).sum())
        if suppressed:
            df = df.loc[group_sizes >= config.k_value].copy()
            notes.append(f"Suppressed {suppressed} rows that did not satisfy k={config.k_value}.")
        else:
            notes.append(f"Generalized quasi-identifiers to target k={config.k_value}.")
        if df.empty:
            df = dataframe.sample(min(len(dataframe), max(config.k_value + 1, 8)), replace=True, random_state=42).copy()
            notes.append("Fallback sampling used because suppression removed every row.")
        privacy_score = _clamp(0.55 + min(config.k_value / 20, 0.3) + min(suppressed / max(len(dataframe), 1), 0.15))
        return df, privacy_score, notes

    def _apply_l_diversity(self, dataframe: pd.DataFrame, config: AuditConfig) -> tuple[pd.DataFrame, float, list[str]]:
        df, _, notes = self._apply_k_anonymity(dataframe, config)
        if config.sensitive_column and config.sensitive_column in df.columns:
            groups = df.groupby(config.quasi_identifiers, dropna=False)[config.sensitive_column].transform("nunique")
            removed = int((groups < config.l_value).sum())
            if removed:
                df = df.loc[groups >= config.l_value].copy()
                notes.append(f"Removed {removed} rows from groups with fewer than l={config.l_value} sensitive values.")
        else:
            shuffled = df[config.protected_column].sample(frac=1.0, random_state=42).to_list()
            df[config.protected_column] = shuffled
            notes.append("Approximated l-diversity by redistributing protected-group labels across generalized buckets.")
        if df.empty:
            df = dataframe.copy()
            notes.append("Fallback to original rows because diversity suppression removed every row.")
        privacy_score = _clamp(0.72 + min(config.l_value / 15, 0.18))
        return df, privacy_score, notes

    def _apply_t_closeness(self, dataframe: pd.DataFrame, config: AuditConfig) -> tuple[pd.DataFrame, float, list[str]]:
        df, _, notes = self._apply_k_anonymity(dataframe, config)
        reference_column = config.sensitive_column or config.protected_column
        global_distribution = df[reference_column].astype(str).value_counts(normalize=True)
        smoothed_values: list[str] = []
        for _, group in df.groupby(config.quasi_identifiers, dropna=False):
            local = group[reference_column].astype(str).value_counts(normalize=True)
            distance = (global_distribution.subtract(local, fill_value=0).abs().sum()) / 2
            if distance > config.t_threshold:
                majority_value = global_distribution.idxmax()
                smoothed_values.extend([majority_value] * len(group))
            else:
                smoothed_values.extend(group[reference_column].astype(str).tolist())
        df[reference_column] = smoothed_values[: len(df)]
        notes.append(f"Adjusted {reference_column} values to keep group distance below t={config.t_threshold}.")
        privacy_score = _clamp(0.78 + (0.2 - min(config.t_threshold, 0.2)))
        return df, privacy_score, notes

    def _apply_differential_privacy(self, dataframe: pd.DataFrame, config: AuditConfig) -> tuple[pd.DataFrame, float, list[str]]:
        rng = np.random.default_rng(42)
        df = dataframe.copy()
        scale = 1.0 / max(config.epsilon, 0.05)
        notes = [f"Injected Laplace-style noise with epsilon={config.epsilon}."]
        for column in df.columns:
            if column == config.target_column:
                continue
            if pd.api.types.is_numeric_dtype(df[column]):
                numeric = _normalize_numeric(df[column]).fillna(df[column].median())
                df[column] = (numeric + rng.laplace(0, scale, len(df))).round(2)
            else:
                values = df[column].astype(str).tolist()
                replacement_rate = min(0.35, scale * 0.18)
                mask = rng.random(len(values)) < replacement_rate
                shuffled = rng.permutation(values)
                df[column] = [shuffled[idx] if mask[idx] else value for idx, value in enumerate(values)]
        privacy_score = _clamp(0.65 + min((1.5 / max(config.epsilon, 0.1)) * 0.2, 0.3))
        return df, privacy_score, notes

    def _fairness_metrics(self, dataframe: pd.DataFrame, predictions: np.ndarray, config: AuditConfig) -> dict[str, float]:
        working = dataframe[[config.target_column, config.protected_column]].copy()
        working["prediction"] = predictions
        target_values = working[config.target_column].astype(str)
        positive_label = target_values.mode().iat[0]

        positive_rates: list[float] = []
        true_positive_rates: list[float] = []
        error_rates: list[float] = []
        for _, group in working.groupby(config.protected_column):
            group_target = group[config.target_column].astype(str)
            group_prediction = group["prediction"].astype(str)
            positive_pred = (group_prediction == positive_label).mean()
            positives = group_target == positive_label
            if positives.any():
                tpr = ((group_prediction == positive_label) & positives).sum() / positives.sum()
            else:
                tpr = 0.0
            error = (group_prediction != group_target).mean()
            positive_rates.append(float(positive_pred))
            true_positive_rates.append(float(tpr))
            error_rates.append(float(error))

        disparate_impact = min(positive_rates) / max(positive_rates) if max(positive_rates, default=0) else 1.0
        equal_opportunity_gap = max(true_positive_rates, default=0) - min(true_positive_rates, default=0)
        error_rate_gap = max(error_rates, default=0) - min(error_rates, default=0)
        return {
            "disparate_impact_ratio": _clamp(disparate_impact),
            "equal_opportunity_gap": _clamp(equal_opportunity_gap),
            "error_rate_gap": _clamp(error_rate_gap),
        }
