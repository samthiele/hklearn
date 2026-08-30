# Extend or edit the hklearn codebase

**Goal:** Change hklearn source, tests, or API — not train a specific model.

```
- [ ] Environment probe (`scripts/check_env.py`)
- [ ] Identify scope: Stack, ModelSet, transform, estimator, test
- [ ] Minimal diff; match neighbouring modules
- [ ] Run targeted tests (`pytest tests/test_….py`)
```

## Conventions

- Follow patterns in neighbouring modules; reuse existing helpers.
- Keep code clear and minimal. Avoid private helpers unless used at least twice.
- One short explanatory comment per block of code.
- Each main function needs a docstring matching repository style.
- Use the same `PYTHON:` from the environment probe.

## Adding features

- New estimators: sklearn-compatible (`fit` / `predict`) under `hklearn/estimators/`.
- New transforms: sklearn `TransformerMixin` under `hklearn/transforms/`.
- Wavelength-aware features should take `wavelengths=` and use hylite band selection.
- Do not add extra functions unless they are reused.

For API behaviour, read docstrings, [reference.md](reference.md), and `demo.ipynb`. Verify against tests before documenting new behaviour in this skill.
