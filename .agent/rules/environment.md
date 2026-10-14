---
trigger: always_on
---

# Python Environment Rule
- **Virtual Environment:** Use the project-managed `.venv` in the repository root.
- **Execution:** Use `uv run` for project commands so they run in the project environment.
- **Activation:** Do not ask for the venv path; `uv sync --dev` creates and maintains it.
