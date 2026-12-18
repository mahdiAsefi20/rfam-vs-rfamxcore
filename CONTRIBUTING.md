# Contributing

This is a research codebase accompanying a master's thesis. Contributions, bug reports, and
reproducibility fixes are welcome.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Datasets and checkpoints are never committed. See `.gitignore`; artifacts belong in
`checkpoints/`, `outputs/`, `mlruns*`, `logs/`, and `runs/`, all of which are ignored.

## Checks

Run before opening a pull request:

```bash
pytest          # 441 tests; two CUDA-only tests need a GPU-enabled PyTorch
mypy src        # configured in pyproject.toml
ruff check src  # advisory; the existing test suite has a small backlog of lint findings
```

## Configuration changes

- Keep components swappable through `src/registry.py` and YAML configs.
- Any new config option should be validated in `src/config.py` (`validate_config`) so mistakes
  fail at startup.
- Update or add a unit test in `tests/unit/` for every config key, loss term, or model change.
- Protocol rules for research comparisons live in `docs/research/phase-c-plan.md`; experiments
  should follow the pre-registration and paired-bootstrap reporting conventions described there.

## Pull requests and issues

- Use the issue templates for bug reports and feature proposals.
- Keep changes focused; separate research experiments from refactors.
- Do not include datasets, checkpoints, or large generated outputs in commits.
- Describe how you verified a change (commands run, tests added, GPU/CPU environment).
