"""CLI entry point for Step 3-4: per-document linguistic and stylometric feature extraction."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.extract_features import main

if __name__ == "__main__":
    main()
