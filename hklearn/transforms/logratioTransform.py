import numpy as np
from sklearn.base import TransformerMixin, BaseEstimator,  RegressorMixin, MultiOutputMixin
from . import closure, ALR, CLR, iALR, iCLR

class LogRatioScaler(TransformerMixin, BaseEstimator):
    """
    A sklearn compatible Scaler for doing additive or centered log ratio transforms.
    """
    def __init__(self, base : int = None, dtl: float = 1e-2 ):
        """
        Initialise a LogRatioScaler.
        :param base: Specify which dimension is used as the denominator for abundance ratios. Default is 0. 
                     If None, a centred log ratio will be performed.
        :param dtl: The detection limit value that is used instead of 0 values to avoid log(0) errors. Default is 1%.
        """

        self.dtl = dtl
        self.base = base

    def fit(self, X, y=None):
        """
        In the future this will be used to automatically select the appropriate reference mineral and detection limit.
        Currently it does nothing.

        :param X: Will be ignored.
        :param y: Will also be ignored.
        :return: An reference to this transformer.
        """
        return self

    def transform( self, X ):
        """
        Apply a log transform to the specified data X.
        :param X: A vector of compositional data with shape (..., c).
        :return: An additive log ratio transformed vector with shape (..., c-1).
        """
        X = closure(X)
        if self.base is not None:
            return ALR(X, self.base, self.dtl)
        else:
            return CLR(X, self.dtl )

    def inverse_transform( self, R ):
        """
        Apply a log transform to the specified data X.
        :param R: A vector additive log transformed compositional data with shape (..., c-1).
        :return: A vector of compositions with shape (..., c).
        """
        if self.base is not None:
            return iALR( R, self.base )
        else:
            return iCLR( R )