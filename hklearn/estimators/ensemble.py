import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from scipy.stats import mode, entropy
class EnsembleEstimator(BaseEstimator):
    """
    An estimator that can generate ensemble predictions for regression or classification models.
    This can be used to combine multiple different models, or multiple instances of the same model
    (e.g., if trained using k-folds) to create combined predictions. It can also return a quantification
    of the diversity (variance) in model predictions.
    """
    def __init__(self, models : list , 
                       combination_method : str = 'average', 
                       variance_metric : str = None,
                       n_jobs : int = 1):
        """
        Create a new EnsembleEstimator.
        :param models: list of pretrained models
        :param combination_method: str, method for combining outputs
          For regression: ['average', 'median']
          For classification: ['mode', 'probability']
        :param variance_metric: str, method to estimate variance
          ['std', 'iqr', 'range', 'entropy'] or None
        :param n_jobs: The number of jobs to spawn (such that each sub-model can run in a separate job). Default is 1 (run models sequentially).
        """
        self.models = models
        self.combination_method = combination_method
        self.variance_metric = variance_metric
        self.n_jobs = n_jobs

    def predict(self, X : np.ndarray, combination_method : str = None, variance_metric: str = None, n_jobs=None, **kwds):
        # allow these to be overriden at predict time
        if combination_method is None:
            combination_method = self.combination_method
        if variance_metric is None:
            variance_metric = self.variance_metric
        if n_jobs is None:
            n_jobs = self.n_jobs
        
        # Get predictions from all models
        if n_jobs == 1: # easy
            predictions = np.array([m.predict(X, **kwds) for m in self.models])
        else:
            try:
                from joblib import Parallel, Parallel, delayed
            except:
                assert False, "Please install joblib to use multiple jobs."
            # wrap fitting in a function to facilitate multithreading
            def _predict(model, X, kwargs):
                return model.predict(X, **kwargs)
            predictions = np.array( Parallel(n_jobs=n_jobs)(
                delayed( _predict)( m, X, kwds ) for m in self.models
            ))
        
        # combine predictions and return
        return self._predict(predictions, combination_method=combination_method, 
                                          variance_metric=variance_metric)
    
    @classmethod
    def predictMS( cls, M, models=None, combination_method : str = 'average', variance_metric: str = None, n_jobs=1, **kwds):
        """
        Generate predictions using a model set (to allow more complex combinations of transforms for inputs).
        """
        # which models to use
        if models is None:
            models = list(M.models.keys())

        # get predictions for each model (this potentially handles various X and F transforms)
        if n_jobs == 1: # easy
            predictions = np.array([M.predict(name=m, **kwds) for m in models])
        else:
            try:
                from joblib import Parallel, Parallel, delayed
            except:
                assert False, "Please install joblib to use multiple jobs."
            # wrap fitting in a function to facilitate multithreading
            def _predict(M, name, kwargs):
                return M.predict(name=name, **kwargs)
            predictions = np.array( Parallel(n_jobs=n_jobs)(
                delayed( _predict)( M, name, kwds ) for name in models
            ))

        # return 
        return cls._predict(predictions, combination_method=combination_method, 
                                          variance_metric=variance_metric)
    
    @classmethod
    def _predict(cls, predictions, combination_method : str, variance_metric: str):
        
        # If regression task (numeric output)
        if combination_method in ['average', 'median']: # Regression task
            combined_prediction = cls._combine_regression(predictions, combination_method) 
        else:  # Classification task
            combined_prediction = cls._combine_classification(predictions, combination_method)
        
        # Compute variance metrics if requested
        if variance_metric:
            variance_estimate = cls._compute_variance(predictions, variance_metric)
            return combined_prediction, variance_estimate
        
        return combined_prediction

    @classmethod
    def _combine_regression(cls, predictions, combination_method):
        """Combine regression outputs."""
        if combination_method == 'average':
            return np.mean(predictions, axis=0)
        elif combination_method == 'median':
            return np.median(predictions, axis=0)
        else:
            raise ValueError("Invalid combination_method for regression. Choose 'average' or 'median'.")

    @classmethod
    def _combine_classification(cls, predictions, combination_method):
        """Combine classification outputs."""
        # Check if models provide probabilities
        if combination_method == 'probability':
            return cls._get_proba( predictions )  # Return class probabilities
        elif combination_method == 'mode':
            return mode(predictions, axis=0).mode.flatten()  # Return mode
        else:
            raise ValueError("%s is an invalid combination_method for classification. Choose 'mode' or 'probability'."%combination_method)

    @classmethod
    def _get_proba( cls, predictions ):
        # get unique values (assumes we have at least one prediction of each possible class...)
        classes = np.unique( predictions )
        n_classes = len(classes)
        npredictions = len(predictions)
        probabilities = np.zeros((predictions[0].shape[0], n_classes))
        for i in classes:
            # Count occurrences of class `i` across predictions and normalize by npredictions
            probabilities[:, i] = np.sum(np.array(predictions) == i, axis=0) / npredictions
        return probabilities
    
    @classmethod
    def _compute_variance(cls, predictions, variance_metric):
        """Compute variance metrics."""
        if variance_metric == 'std':
            return np.std(predictions, axis=0)
        elif variance_metric == 'iqr':
            p25, p75 = np.percentile(predictions, (25,75), axis=0)
            return p75 - p25 # inter-quartile range
        elif variance_metric == 'range':
            return np.ptp(predictions, axis=0)  # Peak-to-peak range
        elif variance_metric == 'entropy':  # Probabilities required
            # Compute entropy for classification probabilities
            prob_predictions = cls._get_proba( predictions )
            return entropy(prob_predictions, axis=1)
        else:
            raise ValueError("Invalid variance_metric. Choose 'std', 'iqr', 'range', or 'entropy'.")