# hklearn workflows

Snippets from `demo.ipynb` and `tests/`. Read `hklearn/stack.py` and `hklearn/modelSet.py` first.

## 1. Build a Stack

```python
from hklearn import Stack
from hklearn.utils import genStack  # synthetic; tests / demo only

S = genStack(classification=False)  # HyImage SWIR+LWIR + 3-component y
# or from real data:
S = Stack(
    names=['SWIR', 'LWIR'],
    data=[swir, lwir],           # HyImage | HyCloud | HyLibrary
    y=y,
    target_names=['mineral_A', 'mineral_B', 'mineral_C'],
)
S.print()
```

`X()` / `y()` return flattened arrays over the `valid` mask. `reshape(arr)` maps predictions back to image/cloud shape.

## 2. Preprocess, transform, split

```python
from hklearn.transforms import LogRatioScaler

S = S.smooth(window=7, method='savgol').hc(
    hull={'SWIR': 'upper', 'LWIR': 'lower'}, vb=False
).log()
S.pca(per_sensor=True, concat=True, n_components=0.99, normalise=True)
S.add_transform('y', LogRatioScaler(base=0))

test_set = S.stratified_sample(int(0.25 * S.nsamples))
S.set_test_set(test_set)
S.set_folds(k=5, use_groups=True)
```

Resample to a common grid so models transfer between sensors:

```python
import hklearn
S = S.resample({'SWIR': hklearn.SWIR, 'LWIR': hklearn.LWIR})
```

History lives in `S.preprocessing` and is replayed by `ModelSet.bind`.

## 3. Train a ModelSet

```python
from hklearn import ModelSet
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression

M = ModelSet().bind(S)
M.fit_model(
    'multi_svr_pca', MultiOutputRegressor(SVR()),
    subset='train',
    gs=dict(estimator__kernel=['rbf'], estimator__C=[0.01, 0.1, 1, 5]),
    xtransform=True, ytransform=True,
    gs_kwds=dict(n_jobs=-1),
)
M.fit_model('pls', PLSRegression(n_components=5), subset='fold',
            xtransform=True, ytransform=True)
```

Handcrafted features (from `tests/test_ModelSet.py`):

```python
from hklearn.transforms import AbsorptionFeature, identity

T = AbsorptionFeature(
    {'F2200': dict(minw=2100., maxw=2200., method='poly', minima=True)},
    S.get_wavelengths(),
    depth=True, position=False,
)
M.add_feature('fswir', T, xtransform=False)
M.add_feature('pca', identity, xtransform=True)
M.fit_model('reg', MultiOutputRegressor(SVR()),
            xtransform=True, ytransform=True, subset='fold')
```

Band-ratio feature (`tests/test_estimators.py`):

```python
from hklearn.estimators import BRE
E = BRE(wav=S.get_wavelengths())
M.fit_feature('BR_mineral_A', E, target='mineral_A', subset='all')
```

`subset='fold'` wraps models in `EnsembleEstimator`.

## 4. Save, load, infer

```python
S.save('MyDataStack.stack')
M.save('MyCoolModels.mset')

M = ModelSet.load('MyCoolModels.mset')
M.bind(new_stack)  # replays preprocessing if new_stack.preprocessing == []
y_mean, y_range = M.predict_ensemble(
    combination_method='average', variance_metric='range')
pred_image = M.stack.reshape(y_mean)  # use bound stack; bind() may replace it
```

## 5. MLA / hycore mineralogy

Needs **hycore**. From `tests/test_MLAStack.py` and `hklearn/utils/mineralogy.py`:

```python
from hklearn.utils.mineralogy import MLAStack
stack = MLAStack([shed], y='y')
stack.defineTestTrainSplit(niter=100)
train = stack.getTrainStack(['SWIR', 'LWIR'])
test = stack.getTestStack(['SWIR', 'LWIR'])
```

Presets `F_VNIR`, `F_SWIR`, … in that module are kwargs for `AbsorptionFeature` (Laukamp-style features).
