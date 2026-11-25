"""CLI entry point for statistical evaluation (McNemar tests) and figure generation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.make_figures import main as make_figures_main
from src.evaluation.paired_tests import main as paired_tests_main


def main() -> None:
    """Run paired statistical tests and/or generate evaluation figures."""
    parser = argparse.ArgumentParser(description="Run evaluation: McNemar tests and figures.")
    parser.add_argument("--tests-only", action="store_true", help="Run only exact McNemar tests.")
    parser.add_argument("--figures-only", action="store_true", help="Run only figure generation.")
    args = parser.parse_args()

    if args.tests_only and args.figures_only:
        parser.error("Cannot specify both --tests-only and --figures-only.")

    if not args.figures_only:
        paired_tests_main()
    if not args.tests_only:
        make_figures_main()


if __name__ == "__main__":
    main()
