import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, get_scorer
from sklearn.base import clone
from natsort import natsorted
from typing import Union

from .estimators.ensemble import EnsembleEstimator

class ModelSet(object):
    """
    A utility class for fitting and evaluating one or models to a given
    Stack instance.
    
    This includes functions that manage:
        - combining spectral operations and simple models to create "handcrafted" features.
        - hyperparameter optimisation and model fitting
        - ensemble predictions.
        - accuracy quantification using k-fold or test-set predictions.
    
    ### Features
    Some applications require hand-crafted or otherwise taylored feature extraction, which is facilitated
    by the `ModelSet.features` dictionary, which can be used to store simple models (such as band ratios (BREs) or linear mixture
    estimates (LMEs)) that are expected to derive informative features for a subsequent predictive model. These can be added 
    manually or fit using the `ModelSet.fit_feature(...)` function. Once features have been added, the concatenated outputs of all 
    features can be derived as a vector using `ModelSet.F()`, for input into a subsequent prediction model.  

    ### Models
    Models that predict directly the target variable (`Stack.y()`) can be stored in the `ModelSet.models` dictionary, or fitted and added
    using the `ModelSet.fit_model(...)` function. These models should take as input the outputs of `ModelSet.F()` if any features have been defined,
    or the (optionally transformed) outputs of `ModelSet.X()` if no features have been defined (e.g., for deep models that include feature extraction
    layers internally). Predictions from these models can be then derived using `ModelSet.predict(...)`.

    ### Ensembles
    Lastly, predictions from many different models associated with a ModelSet (and stored in `ModelSet.models`) can be generated and combined
    to derive an ensemble prediction, the (weighted) median of all models, and associated variability (e.g., 25th and 75th percentile). 
    These can be derived using `ModelSet.ensemble()`.
    """

    def __init__(self, stack=None):
        """
        Initialize an empty ModelSet with no transforms, features, or models.

        :param stack: A stack to bind to this ModelSet for training or evaluation. Default is None.
        """
        # estimators will be set here
        self.features = {}
        self.models = {}
        self.preprocessing = None
        self.bind(stack)

    def bind( self, stack ):
        """
        Bind a stack to this ModelSet to perform training or evaluation. Note that this
        stack should either have no preprocessing applied (stack.preprocessing=[]) or have had 
        identical preprocessing already applied, tested if len(stack.preprocessing) == len(self.preprocessing)
        """
        if stack is None:
            self.stack = None
            return
        if self.preprocessing is None: # this is the first stack bound to this object - easy!
            self.stack = stack
            self.preprocessing = stack.preprocessing # store preprocessing
            self.transforms = stack.transforms # also store transforms
        else:
            # fresh stack -- apply preprocessing
            if len(stack.preprocessing) == 0:
                self.stack = stack
                for f,args in self.preprocessing:
                    self.stack = self.stack._transform(f,args) # apply preprocessing!
            # assume the identical preprocessing has already been conducted.
            elif len(stack.preprocessing) == len(self.preprocessing):
                self.stack = stack
            else:
                assert False, "Error - cannot bind stack with different preprocessing applied."
            
            # also copy transforms
            if len(stack.transforms) != 0:
                print("Warning: overwriting predefined transforms when binding stack to ensure compatability.")
            self.stack.transforms = self.transforms
        return self # allow chaining
    
    def __getitem__(self, key):
        if key in self.models:
            return self.models[key]
        elif key in self.features:
            return self.features[key]
        else:
            assert False, "Error - stack does not contain a model or feature called %s" % key

    def print(self):
        """
        Useful function to see what is in this ModelSet.
        """
        print("ModelSet containing %d features and %d models."%(
                                                 len(self.features),len(self.models)))
        if len(self.features) > 0:
            print("\t %d fitted features:"%len(self.features.keys()))
            for k,v in self.features.items():
                print("\t\t %s: %s"%(k,v.__class__.__name__))
        if len(self.models) > 0:
            print("\t %d fitted models:"%len(self.models.keys()))
            for k,v in self.models.items():
                print("\t\t %s: %s"%(k,v.__class__.__name__))

    # The next functions handle fitting procedures. Note that we distinguish
    # three types of "models":
    #   features - simple models designed to extract (data driven or hand-crafted) features
    #   models - models designed to make the best possible predictions of the target variable(s).
    #   ensembles - potentially better predictions obtained by (weighted) combinations of the output of all models in this stack.

    def add_feature(self, name, model, xtransform:bool=False):
        """
        Add the specified model or transform (must already be trained and implement a `predict(...)` function) to the 
        feature stack for this ModelSet.

        :param name: The name of this model. Used as a key in `self.features` to store the result.
        :param model: An sklearn regression or classification model to fit.
        :param xtransform: True if prefit X-transforms (see Stack.add_transform(...) should be applied to when evaluating `stack.X(...)`.

        """
        model.features_in = False # input is X()
        model.xtransform = xtransform # store this for evaluation
        self.features[name] = model
    
    def add_estimator(self, name, model, xtransform, features_in=False ):
        """
        Add an estimator to this ModelSet, and adds the required metadata on data transforms for
        it to be compatible with e.g., ModelSet.predict(...).

        :param name: The name of this model. Used as a key in `self.features` to store the result.
        :param model: An sklearn regression or classification model to fit.
        :param xtransform: True if prefit X-transforms (see Stack.add_transform(...) should be applied to when evaluating `stack.X(...)`.
        :param features_in: True if the input features for this model should be the outputs of this ModelSets features extraction models (i.e. ModelSet.F(...)).
        """
        model.xtransform = xtransform # transform input spectra before passing to model?
        model.features_in = features_in # input to model is output from the feature models? (i.e. ModelSet.F())
        self.models[name] = model # store

    def fit_feature(self, name, model, target : Union[str,int]=0, xtransform:bool=False, ytransform=False, subset='all', **kwds ):
        """
        Fit a feature-extraction model to this stack. All keywords will be passed
        to `self._fit`. Returns the fitting results dictionary.

        :param name: The name of this model. Used as a key in `self.features` to store the result.
        :param model: An sklearn regression or classification model to fit.
        :param target: A string matching one of `ModelSet.target_names` or an integer referring to which of the a 
                       multi-variate y() should be fit to. Default is 0 (e.g., for when y() is univariate).
        :keyword xtransform: True if prefit X-transforms (see Stack.add_transform(...) should be applied to when evaluating `stack.X(...)`.
        :keyword ytransform: True if prefit y-transforms (see Stack.add_transform(...) should be applied to when evaluating `stack.y(...)`.
                             If True, the estimator is wrapped in a TransformedTargetRegressor to ensure appropriate inverse transformation during `predict(...)`.
        :param subset: The subset to fit the data to. Options are 'all', 'train' and 'fold'. If 'fold' is selected then
                       the model is fit independently to each fold (to compute a k-fold CV score), and the resulting set of models stored as a FoldedEstimator (ensemble). 
        :keywords: Keywords are passed to `Stack._fit` and then (mostly) on to the respective `model.fit(...)` function.
        :returns: Results of the fitting procedure, including test scores etc.
        """
        # sort out target variable
        if isinstance(target, str):
            assert target in self.stack.target_names, "%s is an unknown target. Options are %s."%(target, self.stack.target_names)
            target = self.stack.target_names.index(target)
        assert target < self.stack.y().shape[-1]

        # flag if the model runs on F() and not X()
        # (uses F() if any features are defined unless specifically asked not to) 
        model.features_in = False
        model.xtransform = xtransform # transform X?
        model.ytransform = ytransform # transform y?

        # fit feature and store
        model, fit_output = self._fit( model, target=target, subset=subset, **kwds )
        self.add_feature(name, model, xtransform=xtransform) # add feature
        return fit_output
    
    def fit_model(self, name, model, xtransform=False, ytransform=False, force_no_features=False, subset='all', **kwds ):
        """
        Fit a feature-extraction model to this stack. All keywords will be passed
        to `self._fit`. Returns the fitting results dictionary.

        :param name: The name of this model. Used as a key in `self.models` to store the output.
        :param model: An sklearn regression or classification model to fit.
        :keyword xtransform: True if prefit X-transforms (see Stack.add_transform(...) should be applied to when evaluating `stack.X(...)`.
        :keyword ytransform: True if prefit y-transforms (see Stack.add_transform(...) should be applied to when evaluating `stack.y(...)`.
                             If True, the estimator is wrapped in a TransformedTargetRegressor to ensure appropriate inverse transformation during `predict(...)`.
        :param force_no_features: Force the model input to be `self.X()` rather than `self.F()`. Only has an influence
                if `self.features` is not empty.
        :param subset: The subset to fit the data to. Options are 'all', 'train' and 'fold'. If 'fold' is selected then
                       the model is fit independently to each fold (to compute a k-fold CV score), and the resulting set of models stored as a FoldedEstimator (ensemble). 
        :keywords: Other keywords are passed to `model.fit(...)` (via `Stack._fit`).
        :returns: Results of the fitting procedure, including test scores etc.
        """
        # flag if the model runs on F() and not X()
        # (uses F() if any features are defined unless specifically asked not to) 
        model.features_in = (len(self.features) > 0 and not force_no_features)
        model.xtransform = xtransform # transform X?
        model.ytransform = ytransform # transform y?

        # fit model and store
        model, fit_output = self._fit( model, subset=subset, **kwds )
        self.models[name] = model

        return fit_output

    def _fit(self, model, *, target=None, subset='all', scoring='r2', multi_average='uniform_average',
             gs=None, n_jobs=1, gs_kwds={}, kf_kwds={}, **kwds):
        """
        Fit and return the specified model. Usually called internally by `fit_model` and `fit_feature`, 
        but could also be called in other situations (e.g., when a model shouldn't be saved in the stack).

        Note that many estimators support a 'sample_weights' argument that can be used to weight
        sample contributions to ensure a class-balanced loss function. To activate this, add the
        `sample_weight = stack.weights()` keyword, which will in turn be passed to `model.fit(...)`.

        :param model: A scikit-learn regression model, e.g., SVR, Lasso, etc. to fit.
        :param target: An index of the target variable in y() to fit to, or None to fit to all (multivariate) y().
        :param subset: The subset to fit the data to. Options are 'all', 'train' and 'fold'. If 'fold' is selected then
                       the model is fit independently to each fold (to compute a k-fold CV score), and the resulting set of models stored as a FoldedEstimator (ensemble). 
        :param scoring: The scoring method for evaluating model performance. Default is the r2 score. Can be set as None to disable scoring.
        :param multi_average: Averaging method when scoring multi-output regressions. Options are 'uniform_average' and 'variance_weighted' [default].
        :param gs: A dictionary containing parameter ranges for the model. If provided, this will be used to conduct a gridSearchCV hyperparameter optimisation.
        :param n_jobs: How many threads to use for k-fold fitting and hyperparameter optimisation.
        :param gs_kwds: A dictionary of keywords to pass to the sklearn `GridSearchCV` class used to optimise hyperparameters if `grid_search_cv` is not None.
        :param kf_kwds: A dictionary of keywords to pass to the EnsembleEstimator created to combine each model trained if `subset = 'fold'`.
        :keywords: Keywords are passed to model.fit(...).
        """

        # clone model to ensure we don't e.g., overwrite or refit an old one
        xtransform = model.xtransform
        ytransform = model.ytransform
        features_in = model.features_in 
        model = clone(model)

        # get our feature vector
        if features_in:
            X = self.F()
        else:
            X = self.stack.X(transform=xtransform)

        # get y-variable
        y = self.stack.y(transform=False)
        if target is not None:
            y = y[:,target][:,None] # keep shape as (n,1)
        
        assert X.shape[0] == y.shape[0], "Error, X and y have incompatible shapes (%s vs %s)" % (X.shape, y.shape)
        
        # sort out test and train subsets
        folds = None
        if 'all' in subset:
            Xt,yt = X,y # duplicate, easy (but naughty)
        elif 'train' in subset:
            assert 'test' in self.stack.subsets, 'Please define a test subset using `Stack.set_test_set(...)`'
            assert 'train' in self.stack.subsets, 'Please define a test subset using `Stack.set_test_set(...)`'
            tr,te = self.stack.subsets['train'], self.stack.subsets['test']
            Xt, yt = X[te], y[te] # test data
            X, y = X[tr], y[tr] # train data
        elif 'fold' in subset:
            folds = [v for k,v in self.stack.subsets.items() if 'fold' in k]
            assert len(folds) > 0, "Folds must be defined to use k-fold fitting"
            folds = [(np.argwhere(~f).squeeze(), np.argwhere(f).squeeze()) for f in folds] # define into train / test masks

        # wrap model in a TransformedTargetRegressor to transform y-variable?
        if ytransform and ('y' in self.stack.transforms):
            ytransform = self.stack.transforms['y']
            model = TransformedTargetRegressor(model, func=ytransform.transform,
                                               inverse_func=ytransform.inverse_transform,
                                               check_inverse=False)  # N.B. we pass the functions here to avoid re-fitting our transformer!
            
        out = {}  # we put our output (model scores) here later

        # sort out scoring
        if scoring is not None:
            if isinstance(scoring, str):
                sf = get_scorer(scoring)# sort out scoring and closure
            def score_func(y_true, y_pred,multioutput='variance_weighted'):
                try: # try setting the multioutput method
                    return sf._score_func(y_true, y_pred, multioutput=multioutput)
                except: # not available, return without it
                    return sf._score_func(y_true, y_pred)
            def score(estimator, X, y_true, multioutput=multi_average):
                try: # try setting the multioutput method
                    return sf(estimator, X, y_true, multioutput=multioutput)
                except: # not available, return without it
                    return sf(estimator, X, y_true)

        # hyperparameter optimisation
        if gs is not None:  
            # update hyperparameter names for transformed target regressor
            if isinstance(model, TransformedTargetRegressor):
                gs = {'regressor__%s' % k: v for k, v in
                                  gs.items()}  # modify hyperparameter names to allow access within transformed target regressor

            gs_kwds['cv'] = gs_kwds.get('cv',folds)
            gs_kwds['n_jobs'] = gs_kwds.get('n_jobs',n_jobs)
            if scoring is not None:
                gs_kwds['scoring'] = gs_kwds.get('scoring', score)
                
            gs = GridSearchCV(model, gs, **gs_kwds)
            gs.fit(X, y, **kwds)

            # get results
            out['GridSearch_BestScore'] = gs.best_score_
            out['GridSearch_BestParams'] = {}
            for k,v in gs.best_params_.items():
                out['GridSearch_BestParams'][k.replace('regressor__','')]=v
            
            # store best model
            model = gs.best_estimator_
             
        # model fitting
        if folds: # k-fold
            # wrap fitting in a function to facilitate multithreading
            def fit_and_predict(model, train_idx, test_idx):
                m = clone(model).fit(X[train_idx].squeeze(), y[train_idx].squeeze(), **kwds) # fit model to fold
                preds = m.predict(X[test_idx].squeeze()) # aggregate predictions for scoring
                return m, test_idx, preds
            
            ycv = np.zeros_like(y).squeeze()
            if n_jobs == 1:
                # single threaded is easy;
                fits = [fit_and_predict(model, train_idx, test_idx) for (train_idx, test_idx) in folds]
            else:
                try:
                    from joblib import Parallel, Parallel, delayed
                except:
                    assert False, "Please install joblib to use multiple jobs."

                fits = Parallel(n_jobs=n_jobs)(
                    delayed( fit_and_predict)( model, train_idx, test_idx ) for (train_idx, test_idx) in folds
                )
            
            # extract output
            models = []
            for m,tix,p in fits:
                    models.append(m)
                    ycv[tix.squeeze()] = p

            # compute scores
            if scoring is not None:
                # TODO -- allow this without using r2 score?
                out['kfold_score'] = score_func(y,ycv) #r2_score(y, ycv)
                out['kfold_score_all'] = score_func(y,ycv,multioutput='raw_values') # r2_score(y, ycv, multioutput='raw_values')

            # create combined predictor for inference
            kf_kwds['combination_method'] = kf_kwds.get('combination_method','average')
            kf_kwds['variance_metric'] = None # this breaks evaluation later!
            model = EnsembleEstimator(models, **kf_kwds)
            model.ycv_ = ycv # store this as it comes in handy sometimes!

        else: # test/train split
            model = model.fit(X, y, **kwds)
            if scoring is not None:
                yp = model.predict(X)
                out['train_score'] = score_func(y, yp, multioutput='average')
                out['train_score_all'] = score_func(y, yp, multioutput='raw_values')
                yp = model.predict(Xt)
                out['test_score'] = score_func(yt, yp, multioutput='average')
                out['test_score_all'] = score_func(yt, yp, multioutput='raw_values')

        # store these metrics etc. on the model too (coz, why not)
        model.fit_output = out
        model.xtransform = xtransform # needed during inference
        model.features_in = features_in # needed during inference
        return model, out

    def F(self, features: Union[str,list] = None, **kwargs):
        """
        Evaluate all "features" included in this Stack and 
        return them as a feature vector. Note that to ensure consistent
        order, the features will be sorted alphabetically by name.

        :param features: A string or list of string containing the features to evaluate. Default (None) will evaluate all features.
        :Keywords: Keywords will be passed to `Stack.predict(...)`.
        """
        if features is None:
            features = list(self.features.keys())

        # sort alphabetically for consistency and do prediction
        features = kwargs['name'] = natsorted(features)
        result = self.predict(**kwargs)

        # stack results
        if len(features) == 1:
            return result # easy!
        else:
            out = []
            for f in features:
                if len(result[f].shape) != 2:
                    out.append(result[f].reshape((-1,1))) # reshape 1D arrays
                else:
                    out.append(result[f]) # already 2D; easy!
            return np.hstack(out)

    def predict(self, name=None, proba=False, ixx : np.ndarray = None, **kwds):
        """
        Generate predictions with one or more models or features using the currently bound stack.

        :param name: The name (or list of names) of the model to evaluate. If None (default), all models are evaluated.
        :param proba: True if `predict_proba` should be used rather than `predict(...)`. Estimator must have an implementation of `predict_proba`.
        :param ixx: Array of indices (or a boolean mask) used to subset the samples in the Stack bound to this ModelSet before prediction. Default is None (use all).
        :keywords: All keywords are passed to each model.predict(...) function.
        """
        # sort out inputs
        if self.stack is None:
            assert False, "Please bind a stack using `bind(...)` performing inference."
        stack = self.stack # shorter
        
        if name is None:
            name = list(self.models.keys())
        if isinstance(name, str):
            name = [name]

        # generate predictions with each model
        out = {}
        for n in name:
            if n in self.models:
                model = self.models[n]
            elif n in self.features:
                model = self.features[n]
            else:
                assert False, "Model %s not found in self.features or self.models."%n
            
            # get model inputs
            if model.features_in:
                X = self.F()
            else:
                X = stack.X(transform=model.xtransform)

            if ixx is not None:
                X = X[ixx,:] # do subsampling
            
            # generate prediction
            if proba:
                out[n] = model.predict_proba(X, **kwds)
            else:
                if hasattr(model, 'predict'): # model has a predict function
                    out[n] = model.predict(X, **kwds)
                elif hasattr(model, 'transform'): # model has a transform function
                    out[n] = model.transform(X,**kwds)
                else: # problemo
                    raise AttributeError("Model %s has no predict or transform function."%n)
                    
        if len(out) == 1:  # return result from single model
            return out[n]
        else:  # return result from multiple models
            return out

    def predict_ensemble(self, models=None, combination_method='average', variance_metric=None, ixx : np.ndarray = None, n_jobs=1, **kwds):
        """
        Return ensemble predictions using all specified models from this ModelSet.

        :param models: A list of model names to use, or None to use all models in this ModelSet.
        :param combination_method: str, method for combining outputs
          For regression: ['average', 'median']
          For classification: ['mode', 'probability']
        :param variance_metric: str, method to estimate variance
          ['std', 'iqr', 'range', 'entropy'] or None
        :param ixx: Array of indices (or a boolean mask) used to subset the samples in the Stack bound to this ModelSet before prediction. Default is None (use all).
        :param n_jobs: The number of jobs to spawn (such that each sub-model can run in a separate job). Default is 1 (run models sequentially).
        :keywords: All keywords are passed to each model.predict(...) function.
        :returns: The ensemble prediction if `variance_metric=None`, otherwise a tuple containing `(prediction, variance)`.
        """
        
        # pass via EnsembleEstimator to get a combined prediction, possible including variance estimate
        return EnsembleEstimator.predictMS( self, models, 
                                           combination_method=combination_method,
                                           variance_metric=variance_metric, ixx=ixx, n_jobs=n_jobs,
                                           **kwds)

    def get_score_table(self, X_test : np.ndarray = None, y_test: np.ndarray = None, test_stack=None, metric=r2_score, full=False, var_names=None, style=False):
        """
        Create a score table containing r2 scores for all the models in this stack.

        :param X_test: (Transformed) X values for testing this data on. If not defined, these are taken from `test_stack`.
        :param y_test: The known y-values corresponding to the test stack, if not defined, these are taken from `test_stack`.
        :param test_stack: The Stack containing independent test data to evaluate our model on. Note that this must have equivalent x-transforms set! See `Stack.set_transform(...)`.
        :param metric: The metric function to use to compare predicted and observed results. Defaults to `sklearn.metrics.r2_score`. Note that this should implement options for `multioutput` = 'variance_weighted' and `multioutput` = 'raw_values'.
        :param full: If False (default), a shortened score table containing only aggregated statistics is returned (train score, 5-fold cv score and test score). If False, scores for all regression outputs are returned.
        :param var_names: Output variable names (e.g., mineral names). Only used to give columns meaningful headings when summary = True. Defaults to `self.target_names`.
        :param style: If True, a styled pandas data frame is returned for visualisation in notebooks. Default is False.
        :returns: A pandas data frame containing the summary data.
        """

        import pandas as pd  # do this here in-case pandas is not installed

        if y_test is None:
            assert Stack is not None, "Either `y_test` or `test_stack` must be defined."
            y_test = test_stack.y()

        # init output table
        if not full:
            scores = np.full((len(self.models), 2), np.nan)
        else:
            scores = np.full((len(self.models), 2 + y_test.shape[-1]), np.nan)

        # get scores
        for i, (name, model) in enumerate(self.models.items()):

            # get data from model fitting step
            if hasattr(self.models[name], 'fit_output'):
                scores[i, 0] = self.models[name].fit_output.get('train_r2',np.nan)

            # evaluate for test data and get aggregate r2 score
            if X_test is None:
                assert Stack is not None, "Either `X_test` or `test_stack` must be defined."
                y_pred = self.predict(name, stack=test_stack)  # generate predictions for test stack
            else:
                y_pred = self.predict(name, X=X_test)  # generate predictions for test X

            # get score
            try:
                scores[i, 1] = metric(y_test, y_pred, multioutput='variance_weighted')
            except TypeError:
                scores[i, 1] = metric(y_test, y_pred) # try with less arguments

            # get scores for individual regression outputs
            if full:
                try:
                    scores[i, 2:] = metric(y_test, y_pred, multioutput='raw_values')
                except TypeError:
                    scores[i, 2:] = metric(y_test, y_pred)
                
        # build pandas df for output
        if full:
            if var_names is None:
                if (self.target_names is not None) and (len(self.target_names) == y_test.shape[-1]):
                    var_names = self.target_names
                else:
                    var_names = ['Output_%d' % (i + 1) for i in range(y_test.shape[-1])]
            
            df = pd.DataFrame(scores, index=list(self.models.keys()),
                              columns=['train set', 'test set'] + list(var_names))
        else:
            df = pd.DataFrame(scores, index=list(self.models.keys()), columns=['train set', 'test set'])

        # do some funky formatting for notebooks
        if style:
            def style_negative(v, props=''):
                return props if v < -0.5 else None

            def style_positive(v, props=''):
                return props if v > 0.5 else None

            def highlight_max(s, props=''):
                return np.where(s == np.nanmax(s.values), props, '')

            s = df.style.applymap(style_negative, props='color:red;').applymap(
                lambda v: 'opacity: 50%;' if (v < 0.5) and (v > -0.5) else None) \
                .applymap(style_positive, props='color:green;').applymap(
                lambda v: 'opacity: 50%;' if (v < 0.5) and (v > -0.5) else None) \
                .apply(highlight_max, props='background-color:lightgreen', axis=0) \
                .set_table_styles({('test set'): [{'selector': 'td', 'props': 'border-right: 3px solid darkgray'}]},
                                  overwrite=True, axis=0).format('{:.3f}')
            return s
        else:
            return df

    # IO functions for quickly saving and loading Stack objects
    def save(self, path, stack=False, **kwds ):
        """
        Save this ModelSet to the specified location using dill.
        :param path: The place to save this ModelSet.
        :param stack: If True, any bound Stack object will also be saved. Default is False.
        :keywords: Keywords are all passed to dill.dump.
        """
        from dill import dump, load # do this here so dill is an optional dependency
        _stack = self.stack
        if not stack:
            self.stack = None # remove stack before saving
        with open(path,'wb') as f:
            dump(self, f, **kwds)
        self.stack = _stack # put stack back where it belongs

    @classmethod
    def load(cls, path ):
        """
        Load a ModelSet from disk.
        """
        from dill import dump, load # do this here so dill is an optional dependency
        with open(path, 'rb') as f:
            return load(f)
