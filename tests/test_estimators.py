import pytest
import numpy as np
from hklearn.utils import genStack
from hklearn.modelSet import ModelSet
from hklearn.transforms import Closure
import numpy as np

# Define a pytest fixture for setup and teardown
@pytest.fixture
def M():
    """
    Setup and teardown for a test Stack object for regression.
    """
    S = genStack(classification=False).hc().inv()
    M = ModelSet()
    M.bind(S)
    yield M  # Provide test ModelSet

    # Teardown: Clean up the resource
    # (nothing to do here at this point)

def test_LME(M):
    from hklearn.estimators import LME
    from sklearn.metrics import r2_score
    from hklearn.transforms import closure

    # build a LME model with and without splits
    wav = M.stack.get_wavelengths()
    estimators = [LME(wavelengths=wav), LME(breaks=[2250.], wavelengths=wav)]
    for est in estimators:
        M.fit_model('LME',est,subset='all')
        M.models['LME'].getLibrary() # just check this runs

        # check LMT transform has recovered the abundances (given we know this data is truly linear)
        y_pred = M.models['LME'].transform(M.stack.X(), transformLMT=False)
        if y_pred.shape[-1] == 3:
            assert r2_score(M.stack.y(transform=True), y_pred) > 0.9
        else:
            # N.B. we are less strict here as this is a harder problem
            # (and out test data contains quite some noise)
            assert r2_score(M.stack.y(transform=True), y_pred[:,:3]) > 0.6
            assert r2_score(M.stack.y(transform=True), y_pred[:,3:]) >  0.6

        # check that training score is also good
        assert M.models['LME'].score(M.stack.X(), 
                                     M.stack.y(transform=True) ) > 0.9

def test_BRE_and_features(M):
    # test rank estimation code (with numpy)
    from scipy.stats import spearmanr, pearsonr
    from hklearn.estimators.bre import _pearson, _spearman
    x = np.linspace(0,10) # some x-variable
    y = x**4 - 0.09*x**5 # some y-variable
    weight = np.ones(x.shape) # some weight (constant to allow comparison)
    assert _pearson(np, x,y,weight) - pearsonr(x,y).statistic < 1e-6
    assert _spearman(np, x,y,weight) - spearmanr(x,y).statistic <  1e-6

    # create and fit an estimator 
    from hklearn.estimators.bre import BRE
    S = M.stack
    X = S.X()
    y = S.y()

    # try some different styles of estimator
    w = S.get_wavelengths()
    for n,d in zip([1,        1,      [(12,15),-10], [(w[12],15),-w[10]] ],
                    [10, [(12,15),-10],        5    , [w[10], (-w[5],-10)] ]):
        E = BRE(n,d,0.1,
                wav=S.get_wavelengths(),
                wav_range=(S.get_wavelengths()[10], S.get_wavelengths()[-10]))
        E.print()
        br = E.predict( X )
        assert len(br) == len(X)
        assert np.isfinite(br).any()

    E.fit(X,y[:,0],metric='pearson', n_init=10, n_trials=100)
    assert E.best_score > 0.7 # should find a decent result
    br2 = E.predict(X)
    assert pearsonr(br2[:,0],y[:,0]).statistic == pytest.approx(E.best_score, abs=1e-3)

    E.print() # check print works

    # add this as a feature and check that feature code works
    if False:
        M.features['F1'] = E
        M.fit_feature('F2', BRE(None,None,0.1), y=y[:,1],
                        metric='pearson', n_init=10, n_trials=100) # and add a new one
        M.fit_feature('F3', BRE(None,None,0.1), y=y[:,2],
                        metric='pearson', n_init=10, n_trials=100) # and add a new one
        F = S.F() # evaluate and stack features 
        assert (np.array(F.shape) == np.array([S.y().shape[0], 3])).all() # check shape is correct

        # add a linear model that predicts abundance from our features
        from sklearn.linear_model import LinearRegression
        lm = LinearRegression()
        fit = S.fit_model( 'lm1', lm )
        assert fit['train_r2'] > 0.9 # should work ok

        # check that predict works
        y_pred = S.predict('lm1') # check this runs and gives something sensible
        assert pearsonr(y_pred[:,0],y[:,0]).statistic > 0.9

    # run print here too to check it works when features and models are defined
    S.print()

def test_MLP(M):
    try:
        import torch
        from torch import nn
    except:
        print("Could not test MHP without pytorch installed. Skipping.")
        return
    
    from hklearn.estimators.mlp import MLPRegressor
    from sklearn.metrics import r2_score

    # build a MLP estimator
    est = MLPRegressor( layer_sizes=(4,4,4), dtl=0.01, max_iter=25 )
    M.fit_model('MLP', est, subset='all', xtransform=False)
    y_pred = M.models['MLP'].predict(M.stack.X())
    assert r2_score(M.stack.y(transform=True), y_pred) > 0.9

def test_CNN(M):
    try:
        import torch
        from torch import nn
    except:
        print("Could not test MHP without pytorch installed. Skipping.")
        return
    
    from hklearn.estimators.cnn import CNNRegressor
    from sklearn.metrics import r2_score

    # build a CNN estimator
    est = CNNRegressor( dtl=0.01, max_iter=25 )
    M.fit_model('CNN', est, subset='all', xtransform=False, head_input_sizes=[M.stack.X(sensor).shape[1] for sensor in M.stack.get_sensors()])
    y_pred = M.models['CNN'].predict(M.stack.X())
    assert r2_score(M.stack.y(transform=True), y_pred) > 0.9

def test_MHP(M):
    try:
        import torch
        from torch import nn
    except:
        print("Could not test MHP without pytorch installed. Skipping.")
        return
    
    from hklearn.estimators import LME
    from sklearn.metrics import r2_score
    from hklearn.transforms import closure

    # TODO
    