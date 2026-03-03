import numpy as np
from sklearn.base import TransformerMixin, BaseEstimator,  RegressorMixin, MultiOutputMixin

from . import closure

# define sklearn compatable scalers
class Closure(TransformerMixin, BaseEstimator):
    """
    A sklearn compatible Transformer object for performing closure operations
    (ensuring inputs and outputs sum to one). Note that `transform(X)` and 
    inverse_transform(`Xt`) are thus identical, as this simply ensures that
    X sums to 1 along its last axis (see `closure(...)`)
    """
    def __init__(self):
        super().__init__()
    def fit(self, X, y=None):
        return self # no need to do anything
    def transform( self, X : np.ndarray ):
        return closure( X )
    def inverse_transform( self, Xt : np.ndarray ):
        return closure( Xt )