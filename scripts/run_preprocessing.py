"""CLI entry point for Step 1-2: MAGE dataset preprocessing and balanced sampling."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.prepare_data import main

if __name__ == "__main__":
    main()
