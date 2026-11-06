#! /bin/bash

# Exports the current requirements to a requirements.txt file,
# for anyone who doesn't want to use uv for dependency management.
uv pip compile pyproject.toml -o requirements.txt

# Updates the complexity metrics.
python ./scripts/project_complexity/update_complexity_metrics.py

# Updates the test coverage badge.
# Patch bumps skip the slow bulk tests (they barely affect coverage);
# minor/major bumps, and manual runs without bumpver's env vars, run everything.
coverage_args=()
if [[ -n "${BUMPVER_OLD_VERSION:-}" && -n "${BUMPVER_NEW_VERSION:-}" ]] \
    && [[ "${BUMPVER_OLD_VERSION%.*}" == "${BUMPVER_NEW_VERSION%.*}" ]]; then
    echo "Patch bump (${BUMPVER_OLD_VERSION} -> ${BUMPVER_NEW_VERSION}): excluding bulk tests."
    coverage_args+=(--exclude-bulk)
fi
# python ./scripts/code_coverage/update_code_coverage.py "${coverage_args[@]}"

# Formats and lints the Python files changed on this branch. Lint failures are
# reported but don't stop the version bump.
make clean lint || echo "Lint reported issues (see above); continuing."

# Stages changes, so it's added to the automatic bumpver commit.
git add -A
