"""CLI entry point for Step 5-9: running all 15 experiments (5 feature configs x 3 classifiers)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.run_experiments import main

if __name__ == "__main__":
    main()
