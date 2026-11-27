"""CLI entry point for the 5 additional XGBoost experiments (FC1, FC5, FC2, FC3, FC4)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.run_xgboost_experiments import main

if __name__ == "__main__":
    main()
