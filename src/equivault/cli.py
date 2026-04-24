from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import EquiVaultEngine
from .models import AuditConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an EquiVault privacy-fairness audit for a CSV dataset.")
    parser.add_argument("csv_path", help="Path to the input CSV dataset")
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--protected-column", required=True)
    parser.add_argument("--quasi-identifiers", required=True, help="Comma-separated quasi-identifier columns")
    parser.add_argument("--sensitive-column")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    csv_path = Path(args.csv_path)
    report = EquiVaultEngine().analyze_csv(
        csv_path.read_bytes(),
        AuditConfig(
            target_column=args.target_column,
            protected_column=args.protected_column,
            quasi_identifiers=[item.strip() for item in args.quasi_identifiers.split(",") if item.strip()],
            sensitive_column=args.sensitive_column,
        ),
    )
    print(json.dumps(report.model_dump(), indent=2))


if __name__ == "__main__":
    main()
