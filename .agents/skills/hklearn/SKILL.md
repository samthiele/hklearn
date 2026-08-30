---
name: hklearn
description: >-
  Multi-sensor hyperspectral machine learning on hylite data — Stack (flatten,
  preprocess, folds) and ModelSet (features, sklearn/PyTorch models, ensembles).
  Covers wavelength presets (VNIR/SWIR/VSWIR/MWIR/LWIR), AbsorptionFeature, BRE,
  LME, LogRatioScaler, MLAStack, and .stack/.mset dill I/O.
  Use when training or applying spectral classification/regression, mineral
  abundance or petrophysical prediction, or editing this repository.
license: MIT
---

# hklearn

Scikit-learn–oriented ML layer for hyperspectral geology. Built on [hylite](https://github.com/hifexplo/hylite). Tutorial: `demo.ipynb` at the repo root.

- GitHub: https://github.com/samthiele/hklearn
- Docs: https://samthiele.github.io/hklearn/hklearn.html
- Literature: [context.md](context.md)

This skill follows the [Agent Skills](https://agentskills.io) format. Prefer live source over this skill if they disagree.

## Workflow

```
Task progress:
- [ ] Step 1: Verify Python environment (if code will run)
- [ ] Step 2: Classify task type
- [ ] Step 3: Follow the task playbook
```

### Step 1: Python environment

Follow **[environment.md](environment.md)**. Probe from this skill directory:

```bash
python scripts/check_env.py
```

From the repo root: `python .agents/skills/hklearn/scripts/check_env.py`.

On `MISSING_DEPS`, stop and ask — do not `pip install` without consent. After `SUCCESS`, reuse `PYTHON:`.

**Skip the probe** for conceptual Q&A with no code.

Declared deps: numpy, scikit-learn, scipy, natsort, dill, hylite. Optional: `torch`, `joblib`, `pandas`, `hycore`.

### Step 2: Classify the task

| Type | When | Playbook |
|------|------|----------|
| **Build a Stack** | Multi-sensor HyData + targets | [workflows.md](workflows.md) §1; `hklearn/stack.py` |
| **Preprocess / split** | Hull, resample, PCA, folds | [workflows.md](workflows.md) §2; `demo.ipynb` |
| **Train models** | `ModelSet.fit_model` / features | [workflows.md](workflows.md) §3; `tests/test_ModelSet.py` |
| **Inference** | New cube, replay preprocess | [workflows.md](workflows.md) §4 |
| **Mineralogy / MLA** | Shed → `MLAStack` | [workflows.md](workflows.md) §5; `tests/test_MLAStack.py` |
| **Extend codebase** | Change source or tests | [extend-codebase.md](extend-codebase.md) |

For API details see [reference.md](reference.md).

## Core concepts

**Stack** — coregistered sensors (`HyImage` / `HyCloud` / `HyLibrary`) plus optional `y`. Flattens valid pixels, stores a preprocessing history, and holds sklearn transforms and train/test/fold masks.

**ModelSet** — feature extractors + predictors bound to a Stack. `bind(new_stack)` replays `stack.preprocessing` when the new stack’s history is empty.

**Data flow**

```
HyImage / HyCloud / HyLibrary  →  Stack  →  ModelSet  →  reshape() → HyImage
```

**Wavelength presets** (`import hklearn`): `VNIR`, `SWIR`, `VSWIR`, `MWIR`, `LWIR` — `(n, 2)` start/end nm pairs for `stack.resample(...)`.

**NaNs** — any non-finite band in a pixel/point drops that sample from `X()` / `y()`.

## Conventions and pitfalls

- Correct to reflectance in hylite and coregister sensors **before** `Stack`.
- `ModelSet.bind` asserts matching preprocessing length, or empty history to replay.
- `pca()` clears X-transforms except `'y'`.
- Compositional mineral abundances: `LogRatioScaler` + `ytransform=True`.
- `AbsorptionFeature` has no inverse; drop features outside the stack wavelength range.
- `ModelSet.save(path, stack=False)` strips the bound stack — re-`bind()` at inference.
- Tests: `pytest tests/`. `test_MLAStack` needs hycore; MLP/CNN skip without torch.
- Primary tutorial: `demo.ipynb`. Bind a raw stack at inference — do not `pca()` first.

## Resources

- Recipes from `demo.ipynb` / tests: [workflows.md](workflows.md)
- API: [reference.md](reference.md)
- Literature: [context.md](context.md)
- Editing this repo: [extend-codebase.md](extend-codebase.md)
- Environment: [environment.md](environment.md)
