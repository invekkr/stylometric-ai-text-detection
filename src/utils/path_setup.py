"""Helper to ensure the repository root is importable when scripts are run directly."""
from pathlib import Path
import sys


def ensure_repo_on_path() -> Path:
    """Add the repository root directory to sys.path if not already present."""
    repo_root = Path(__file__).resolve().parents[2]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root
