import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, MultiOutputMixin

class Slice(BaseEstimator, RegressorMixin):
    """
    A hklearn compatable model that takes the output of a master model and returns a subset of the output dimension (i.e. slices off unwanted
    outputs). Can be used when e.g., retraining multi-output regressions in different contexts.
    """

    def __init__(self, model, mask ):
        """
        Create a new Slice instance. During predict, the passed model will be evaluated and then the mask applied to the last dimension of the outputs.

        :param model: A hklearn compatible model instance. This should be already trained.
        :param mask: A mask to apply to the model outputs during `predict(...)`.
        """
        self.model = model
        self.mask = mask

    def fit(self, X : np.ndarray, y: np.ndarray, **kwds ):
        self.model.fit( X, y, **kwds) # just pass this on

    def predict(self, X, **kwds ):
        return self.model.predict(X, **kwds)[:, self.mask] # predict and slice