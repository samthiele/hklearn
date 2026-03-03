import pytest
import numpy as np
from hklearn.utils import genStack
import os
# Define a pytest fixture for setup and teardown
@pytest.fixture
def stack():
    """
    Setup and teardown for a test Stack object for regression.
    """
    S = genStack(classification=False)
    yield S  # Provide the resource to the test functions

    # Teardown: Clean up the resource
    # (nothing to do here at this point)

@pytest.fixture
def cstack():
    """
    Setup and teardown for a test Stack object for classification.
    """
    S = genStack(classification=True)
    yield S  # Provide the resource to the test functions

def test_basicRegression(stack, tmpdir, xtransform=False, ytransform=False, getM=False):
    from hklearn.modelSet import ModelSet

    # define a test and train split
    testdata = stack.random_sample( int(0.25*stack.nsamples))
    stack.set_test_set(testdata)

    M = ModelSet()
    M.bind(stack)
    M.print() # just run this

    # fit a PLSR regression using a test/train split
    from sklearn.cross_decomposition import PLSRegression
    model = PLSRegression(n_components=3, scale=True )
    out = M.fit_model('plsr1', model, subset='train', xtransform=xtransform, ytransform=ytransform )
    assert out['test_score'] > 0.9
    assert out['train_score'] > 0.9
    assert out['test_score'] != out['train_score'] # should be different!
    assert (out['train_score_all'] > 0.9).all()
    assert (out['test_score_all'] > 0.9).all()
    
    out = M.fit_model('plsr2', model, subset='all', xtransform=xtransform, ytransform=ytransform )
    assert out['test_score'] == out['train_score'] # should be the same!

    # test utility function for assessing classification and regression accuracy
    from hklearn.utils.mineralogy import get_accuracy
    acc = get_accuracy( M, stack.X(), stack.y(), dtl=0.01, target_names=stack.target_names)
    assert 'plsr1' in acc
    assert 'plsr2' in acc
    
    # check hyperparameter optimisation workflow
    gs = dict(n_components=[4,3,2,1], scale=[True,False])
    out = M.fit_model('plsr3', model, n_jobs=4,
                      gs=gs, xtransform=xtransform, ytransform=ytransform )
    assert out['GridSearch_BestScore'] > 0.9 # check we have gridsearch outputs
    assert 'n_components' in out['GridSearch_BestParams'] # check we have gridsearch outputs
    assert out['test_score'] > 0.9 # and that the model worked
    assert out['train_score'] > 0.9
    assert (len(out['train_score_all']) > 1) # must be a list!
    assert (len(out['test_score_all']) > 1) # must be a list!
    assert (out['train_score_all'] > 0.9).all()
    assert (out['test_score_all'] > 0.9).all()

    # check kfold fitting
    stack.set_folds(5)
    out = M.fit_model('plsr4', model, subset='fold', n_jobs=4,
                      kf_kwds = dict(variance_metric=None, combination_method='average'), xtransform=xtransform, ytransform=ytransform )
    assert out['kfold_score'] > 0.9
    assert (len(out['kfold_score_all']) > 1) # must be a list!
    assert (out['kfold_score_all'] > 0.9).all()
    
    # check hyperparameter optimisation + kfolds
    gs = dict(n_components=[4,3,2,1], scale=[True,False])
    out = M.fit_model('plsr3', model, gs=gs, subset='fold',
                      xtransform=xtransform, ytransform=ytransform )
    assert out['GridSearch_BestScore'] > 0.9 # check we have gridsearch outputs
    assert 'n_components' in out['GridSearch_BestParams'] # check we have gridsearch outputs
    assert out['kfold_score'] > 0.9 # and that the model worked
    assert (out['kfold_score_all'] > 0.9).all()

    # check save and load
    path = os.path.join(tmpdir,'test.models')
    M.save(path)
    M2 = ModelSet.load(path)
    assert (np.array(list(M.models.keys())) == np.array(list(M2.models.keys()))).all()

    # check inference from all fitted models (separately)
    for k in M.models.keys():
        ypred = M.predict(k)
        from sklearn.metrics import r2_score
        assert r2_score(stack.y(), ypred ) > 0.9

    # test ensemble prediction
    mean,std = M.predict_ensemble(combination_method='average',
                                  variance_metric='std', n_jobs=4)
    assert (np.array(mean.shape) == np.array(std.shape)).all()
    from sklearn.metrics import r2_score
    assert r2_score(stack.y(), mean ) > 0.9
    assert np.isfinite(std).all() # not sure how to best check the std estimates
    assert (std>0).any()

    if getM:
        return M

def test_basicClassification(cstack, xtransform=False, getM=False):
    from hklearn.modelSet import ModelSet
    stack=cstack

    # define a test and train split
    testdata = stack.random_sample( int(0.25*stack.nsamples))
    stack.set_test_set(testdata)

    M = ModelSet()
    M.bind(stack)
    M.print() # just run this

    from sklearn.svm import SVC
    model = SVC(kernel='linear')
    out = M.fit_model( 'model1', model, subset='train', scoring='balanced_accuracy', xtransform=xtransform )
    assert out['test_score'] > 0.85
    assert out['train_score'] > 0.85
    assert out['test_score'] != out['train_score'] # should be different!
    assert (np.array(out['train_score_all']) > 0.85).all()
    assert (np.array(out['test_score_all']) > 0.85).all()
    
    out = M.fit_model( 'model1', model, scoring='balanced_accuracy', 
                      subset='all', xtransform=xtransform )
    assert out['test_score'] == out['train_score'] # should be the same!

    # check hyperparameter optimisation workflow
    gs = dict(kernel=['linear','rbf'])
    out = M.fit_model('model3', model, gs=gs, 
                      scoring='balanced_accuracy', xtransform=xtransform )
    assert out['GridSearch_BestScore'] > 0.85 # check we have gridsearch outputs
    assert 'kernel' in out['GridSearch_BestParams'] # check we have gridsearch outputs
    assert out['test_score'] > 0.85 # and that the model worked
    assert out['train_score'] > 0.85
    assert (np.array(out['train_score_all']) > 0.85).all()
    assert (np.array(out['test_score_all']) > 0.85).all()

    # check kfold fitting
    stack.set_folds(5)
    out = M.fit_model('model4', model, subset='fold', scoring='balanced_accuracy',
                kf_kwds = dict(combination_method='mode'), xtransform=xtransform )
    assert out['kfold_score'] > 0.85
    assert (np.array(out['kfold_score_all']) > 0.85).all()

    # also check entropy and uncertainty
    p,e = M.predict('model4', combination_method='probability', variance_metric='entropy')
    assert np.max(e) > 0 # should be some uncertainty
    assert p.shape[-1] == 3 # should have 3 probabilites

    # check inference from all fitted models (separately)
    for k in M.models.keys():
        ypred = M.predict(k)
        from sklearn.metrics import r2_score
        assert r2_score(stack.y(), ypred ) > 0.85

    # test ensemble prediction
    proba,entropy = M.predict_ensemble(combination_method='probability',
                                  variance_metric='entropy')
    assert proba.shape[0] == entropy.shape[0]
    assert proba.shape[-1] == 3 # three classes, so one proba each
    assert np.sum(proba,axis=-1) == pytest.approx(1.0) # probabilites sum to 1
    assert len(np.unique(proba)) > 2 # not just 0 and 1 
    assert np.max(entropy) > 0

    if getM:
        return M

def test_xtransform(stack, tmpdir, cstack):
    """
    Test fitting regression and classification problems AFTER transforming
    X-variables.
    """
    stack.pca(per_sensor=True, concat=False)
    cstack.pca(per_sensor=True, concat=False)
    assert stack.X(transform=True).shape[-1] < stack.X(transform=False).shape[-1]
    assert cstack.X(transform=True).shape[-1] < cstack.X(transform=False).shape[-1]

    # run regression tests on the transformed stack
    M = test_basicRegression(stack, tmpdir, xtransform=True, getM=True)
    assert M.models[ list(M.models.keys())[0] ].xtransform # should be transformed!
    assert M.models[ list(M.models.keys())[0] ]._x_mean.shape[0] == stack.X(transform=True).shape[-1]

    # run classification tests on the transformed stack
    M = test_basicClassification(cstack, xtransform=True, getM=True)
    assert M.models[ list(M.models.keys())[0] ].xtransform # should be transformed!
    assert M.models[ list(M.models.keys())[0] ].support_vectors_.shape[-1] == cstack.X(transform=True).shape[-1]

def test_ytransform(stack, tmpdir):
    """ Test regression models with transformed y-variable """
    from hklearn.transforms import LogRatioScaler
    from sklearn.compose import TransformedTargetRegressor

    lr = LogRatioScaler(base=None) # centered log ratio
    stack.add_transform('y', lr)
    M = test_basicRegression(stack, tmpdir, ytransform=True, getM=True)
    assert isinstance(M.models[ list(M.models.keys())[0] ], TransformedTargetRegressor) # check we've wrapped model in TTR
    
def test_preprocessing(stack, tmpdir):
    from hklearn.modelSet import ModelSet
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.metrics import r2_score

    # apply some spectral preprocessing
    stack2 = stack.hc().inv() 

    # train a model on preprocessed stack
    M = ModelSet()
    M.bind(stack2)
    model = PLSRegression(n_components=3, scale=True )
    out = M.fit_model('plsr', model, subset='all' )
    assert out['test_score'] > 0.9
    assert out['train_score'] > 0.9

    # save and load ModelSet to check that preprocessing is properly serialised
    path = os.path.join(tmpdir,'test.models')
    M.save(path)
    M = ModelSet.load(path)

    # evalutate on a different stack
    M.bind(stack) # N.B. this stack has had no preprocessing done to it
    ypred = M.predict('plsr')
    assert r2_score(stack.y(), ypred ) > 0.9 # check model worked
    assert not (M.stack.X() == stack.X()).all() # should be different

def testFeatures(stack):
    """
    Fit some features to a model and then make a prediction based on those.
    """
    # test features that don't need to be fitted
    from hklearn.transforms import AbsorptionFeature
    from hklearn.utils.mineralogy import F_SWIR
    F_SWIR = {**F_SWIR} # make a copy so we don't edit this!

    for f in ['F1400','F1750','F1900','F2080']:
        del F_SWIR[f] # delete features that are out of the range of our fake sensor
    T = AbsorptionFeature(F_SWIR, stack.get_wavelengths() )

    from hklearn import ModelSet
    M = ModelSet().bind(stack)
    M.add_feature('SWIR', T) # add a feature
    assert M.F().shape[-1] == 5 # should be 5 features returned from this estimator

    # add and fit a band ratio estimator
    from hklearn.estimators import BRE
    for n in stack.target_names:
        T = BRE(None, None, wav=stack.get_wavelengths() )
        fn = "BR_%s"%n
        M.fit_feature(fn, T, target=n, xtransform=False, subset='all')
        assert M.features[fn].best_score > 0.6 # should be a pretty good fit!
    assert M.F().shape[-1] == 8 # should now have 8 features from this estimator

    # try fitting a simple PLSR model now to our features
    from sklearn.cross_decomposition import PLSRegression
    model = PLSRegression(n_components=4, scale=True )
    out = M.fit_model('plsr', model, subset='all' )
    assert out['train_score'] > 0.9 
    assert len(M.models['plsr']._x_mean) == 8 # check this was fit to features and not to spectra

    # add a model that doesn't use features!
    model = PLSRegression(n_components=4, scale=True )
    out = M.fit_model('plsr_full', model, subset='all', force_no_features=True )
    assert out['train_score'] > 0.9 
    assert len(M.models['plsr_full']._x_mean) == stack.X().shape[-1] # check this was fit full spectra

    # check predictions can still be made (ensuring the first model gets F() as input and the second gets X())
    p = M.predict()
    assert 'plsr' in p
    assert 'plsr_full' in p

def test_dtypes( stack, tmpdir ):
    """
    Run all ModelSet functions using a stacks made of HyLibraries and HyClouds rather than HyImages.
    """
    for dtype in ['HyLibrary', 'HyCloud']: # , 'HyCloud'
        S = genStack(classification=False, dtype=dtype)
        Sc = genStack(classification=True, dtype=dtype)

        # run basic tests
        test_basicRegression(S, tmpdir)
        test_basicClassification(Sc, tmpdir)
        
        if False: 
            # not really necessary, but can be good to check
            test_xtransform(S,tmpdir,Sc)
            test_ytransform(S,tmpdir)
            test_preprocessing(S,tmpdir)
            testFeatures(S)
