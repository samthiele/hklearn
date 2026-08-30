# Python environment for hklearn

Run this protocol **before** using hklearn in scripts, tests or notebooks. Do **not** assume the IDE’s default `python` has `hklearn`.

Use one **verified interpreter** for the whole session (record `PYTHON:` from the probe).

From **this skill directory**:

```bash
python scripts/check_env.py
```

From the **hklearn repo root**:

```bash
python .agents/skills/hklearn/scripts/check_env.py
```

| Result | Action |
|--------|--------|
| Exit 0 | Reuse printed `PYTHON:` for the session |
| Exit 1 (`MISSING_DEPS`) | Stop. Ask the user — do not `pip install` without consent |

**Skip the probe** for conceptual Q&A with no code.

## Install (only if the user asked)

Inside this clone: `pip install -e .` (pulls numpy, scikit-learn, scipy, natsort, dill, hylite).

Optional: `torch` (MLP/CNN), `joblib` (parallel), `pandas` (score tables), `hycore` (`MLAStack`).

Developing against local hylite: install hylite editable first, then hklearn.

Reuse `PYTHON:` for `pytest tests/` and `demo.ipynb`.
