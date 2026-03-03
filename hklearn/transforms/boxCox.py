import numpy as np
from sklearn.base import TransformerMixin, BaseEstimator,  RegressorMixin, MultiOutputMixin
from sklearn.preprocessing import PowerTransformer

from . import closure

class BoxCoxScaler(TransformerMixin, BaseEstimator):
    def __init__(self, c : float = 1e-4, close : bool = False, standardize : bool = True):
        """
        Initialise a BoxCoxScaler. This fits / applies a sklearn.PowerTransformer using the 'box-cox' transform
        for each feature (mineral abundance) in X independently.

        :param c: The shift parameter (detection limit) to apply before the BoxCox transform.
        :param close: True if a closure should be applied before fitting and forward transforms,
                    and after inverse transforms, to ensure sum-to-one. Note that if True, `inverse(forward(X))`
                    need not equal X when (X is not closed). Default is False.
        :param standardize: True if outputs should be scaled to have 0 mean and 1 standard deviation. Default is True.
        """
        self.c = c
        self.close = close
        self.standardize = standardize
        self._transformers = []

    def fit(self, X, y=None):
        """
        Determine the optimum lambda parameter for this transform.
        :param X: Data to find optimal lambda parameter for
        :param y: This will be ignored
        :return: A copy of this transformer.
        """
        if self.close:
            X = closure(X)
        if len(X.shape) == 1: # quick hack for 1D arrays
            X = X[:, None]
        self._transformers = []
        for i in range(X.shape[-1]):
            _x = X[..., i].ravel()
            _x = _x[ _x > self.c ] # only fit to non-zero components
            self._transformers.append( PowerTransformer( method='box-cox', standardize=self.standardize).fit(_x[:,None] + self.c) )

        # compute valid range (needed to avoid issues when doing inverse transforms on out-of-range data)
        bnds = np.vstack([[0.,1.] for i in range(X.shape[-1])]).T
        self.range = self.transform(bnds)
        return self

    def transform( self, X : np.ndarray ):
        """
        Apply a BoxCox transform to the specified data X.
        :param X: A vector of compositional data with shape (..., c).
        :param close: True if the input vector (X) should be closed (to sum to one) before transforming.
        :return: A Box-Cox transformed vector with shape (..., c).
        """
        if len(X.shape) == 1: # quick hack for 1D arrays
            return self.transform( X[:, None] ).ravel()
        if len(X.shape) >= 3: # quick hack for 3D arrays
            return np.reshape( self.transform( np.reshape(X, (-1, X.shape[-1]))), X.shape )

        if self.close:
            X = closure(X)
        Xt = np.zeros_like(X)
        for i in range(X.shape[-1]):
            Xt[:, i] = self._transformers[i].transform(X[:,i][:, None]+self.c).ravel()
        return Xt

    def inverse_transform( self, Xt : np.ndarray ):
        """
        Find original compositions from BoxCox transformed data.
        :param Xt: BoxCox transformed compositional data with shape (..., c-1).
        :return: A vector of compositions with shape (..., c).
        """
        if len(Xt.shape) == 1:  # quick hack for 1D arrays
            return self.inverse_transform(Xt[:,None]).ravel()
        if len(Xt.shape) >= 3: # quick hack for 3D arrays
            return np.reshape( self.inverse_transform( np.reshape(Xt, (-1, Xt.shape[-1]))), Xt.shape )

        X = np.zeros_like(Xt)
        for i in range(X.shape[-1]):
            _x = np.clip( Xt[:, i], self.range[0,i], np.inf ) # clip so that output values are not <= 0 (resulting in nans)
            X[:, i] = (self._transformers[i].inverse_transform( _x[:,None] ) - self.c).ravel()
        if self.close:
            X = closure(X)
        return X

        # self.range = self.transform(np.vstack([[0., 1.] for i in range(len(X.shape[-1]))]))