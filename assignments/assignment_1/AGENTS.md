# Repository Guidelines

## Project Structure & Module Organization
`cs336_basics/` contains the package scaffold and example entry points. Most assignment work is wired through `tests/adapters.py`, which exposes the functions the test suite imports and validates. `tests/` holds unit tests, shared fixtures in `tests/fixtures/`, and snapshot baselines in `tests/_snapshots/`. Root-level files include `pyproject.toml` for project configuration, `README.md` for setup notes, and `make_submission.sh` for packaging a submission zip.

## Build, Test, and Development Commands
Use `uv` for environment and command execution:

- `uv sync`: create/update the pinned Python 3.11 environment from `pyproject.toml` and `uv.lock`.
- `uv run pytest`: run the full test suite with live stdout enabled by pytest config.
- `uv run pytest tests/test_model.py -k rope`: run a targeted subset while iterating.
- `bash make_submission.sh`: execute tests, then build `cs336-spring2025-assignment-1-submission.zip` with caches and fixtures excluded.

## Coding Style & Naming Conventions
Follow Python 3.11 conventions with 4-space indentation and explicit type hints where practical. Keep line length within the Ruff setting of 120 characters. Match the repository’s naming style: `snake_case` for functions and modules, `UPPER_SNAKE_CASE` for constants, and clear tensor variable names such as `q_proj_weight` or `token_positions`. Prefer small, testable functions over large notebook-style blocks.

## Testing Guidelines
Tests use `pytest` with snapshot-based regression checks for tensor outputs. Add or update implementation code so it satisfies existing adapter contracts before changing snapshots. Name new tests `test_<behavior>.py` or `test_<function>_<case>()`. Run the full suite before submitting; use focused commands during development, but do not rely only on partial runs.

## Commit & Pull Request Guidelines
Recent history favors short, imperative commit subjects such as `Fix typing for run_load_checkpoint` and scoped maintenance messages like `Update lockfile, fix minor typing issue for adapters`. Keep subjects concise and descriptive. For pull requests, include a brief summary, list the affected assignment components, note test coverage (`uv run pytest`), and attach screenshots only if documentation or rendered outputs changed.

## Submission & Data Notes
Large datasets belong in a local `data/` directory created during setup and should not be committed. Generated caches, checkpoints, and snapshot artifacts outside the tracked fixtures should stay out of the submission zip and out of Git.
