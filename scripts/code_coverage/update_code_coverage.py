"""Run the test suite with coverage and update the README coverage badge."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

COVERAGE_BADGE_PATTERN = re.compile(
    r"(?P<prefix>\[!\[Code coverage\]\(https://img\.shields\.io/badge/Coverage-)"
    r"(?P<coverage>\d+(?:\.\d+)?)%25-[^)]+(?P<suffix>\)\]\([^)]*\))"
)
TOTAL_COVERAGE_PATTERN = re.compile(r"^TOTAL\s+\d+\s+\d+\s+(?P<coverage>\d+(?:\.\d+)?)%", re.MULTILINE)
BULK_TEST_PATH = "tests/dille/rules/test_bulk.py"


def run_tests(project_root: Path, exclude_bulk: bool) -> str:
    """Run pytest with coverage enabled and return its combined output."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--cov=dille",
        "--cov-report=term-missing",
    ]
    if exclude_bulk:
        command.append(f"--ignore={BULK_TEST_PATH}")
    command.append(".")
    result = subprocess.run(command, cwd=project_root, capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    print(output, end="")
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, command)
    return output


def get_coverage_percentage(test_output: str) -> str:
    """Extract the total coverage percentage from pytest-cov output."""
    match = TOTAL_COVERAGE_PATTERN.search(test_output)
    if match is None:
        raise RuntimeError("Could not find the total coverage percentage in pytest output.")
    coverage = match.group("coverage")
    return coverage


def coverage_badge_color(coverage: str) -> str:
    """Choose a Shields.io badge color based on the coverage percentage."""
    percentage = float(coverage)
    if percentage >= 90:
        color = "brightgreen"
    elif percentage >= 80:
        color = "green"
    elif percentage >= 70:
        color = "yellow"
    elif percentage >= 60:
        color = "orange"
    else:
        color = "red"
    return color


def update_readme(readme_path: Path, coverage: str) -> None:
    """Update the README's coverage badge with the latest percentage."""
    color = coverage_badge_color(coverage)
    readme = readme_path.read_text(encoding="utf-8")
    updated_readme, replacements = COVERAGE_BADGE_PATTERN.subn(
        rf"\g<prefix>{coverage}%25-{color}\g<suffix>",
        readme,
    )
    if replacements != 1:
        raise RuntimeError(f"Expected exactly one code coverage badge in {readme_path}, found {replacements}.")
    readme_path.write_text(updated_readme, encoding="utf-8")


def main() -> None:
    """Run coverage and update the repository README."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude-bulk",
        action="store_true",
        help=f"Skip the slow bulk tests in {BULK_TEST_PATH}; they barely affect coverage.",
    )
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    test_output = run_tests(project_root, args.exclude_bulk)
    coverage = get_coverage_percentage(test_output)
    update_readme(project_root / "README.md", coverage)


if __name__ == "__main__":
    main()
