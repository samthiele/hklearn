import numpy as np

# define some util functions for working with compositional data
def closure(X : np.ndarray):
    """
    Close abundances X such that the sum to one (by dividing each measurement by its sum).
    :param X: A numpy array of shape (..., c), where c are the number of components in each measurement.
    :return: A closed copy of X.
    """
    #assert not (X < 0.).any(), "Error - compositions cannot contain negative values!"
    X = np.clip(X, 0, np.inf) # drop negatives
    X[ (X == 0).all(axis=-1), : ] += 1 # edge case, but replace complete 0s with uniform value
    return X / np.sum(X, axis=-1)[...,None]

def ALR(X: np.ndarray, base: int = 0, dtl: float = 1e-2):
    """
    Perform an additive log ratio transformation to compositional data X.
    :param X: A numpy array of shape (..., c) containing c compositions per measurement.
    :param base: An integer such that X[...,base] will be used as the denominator for the ratio transform.
    :param dtl: A detection limit to use as a lower limit to composition values. Needed to avoid log(0) errors.
    :returns: An additive log ratio transformed version of X.
    """

    X = np.clip(X, dtl, np.inf)  # apply hard detection limit
    X = X / X[..., base][..., None]  # apply ratio
    X = np.log(X)  # take log
    return np.delete(X, base, axis=-1)  # remove redundant dimension and return

def iALR(R: np.ndarray, base: int = 0):
    """
    Inverts an additive log ratio transformation to derive compositional data X from its log ratio R.
    :param R: A numpy array of shape (..., c-1) containing the additive log ratios of c compositions.
    :param base: An integer such that X[...,base] will contain the base compositon after undoing the transform.
    :returns: A composition array X with shape (..., c) derived from R.
    """

    # add in zero column
    if base < 0:  # handle negative bases
        base = 1 + R.shape[-1] + base
    R = np.insert(R, base, 0, axis=-1)

    # invert log and do closure to get original values back
    R = np.exp(R)
    return closure(R)

def CLR( X: np.ndarray, dtl: float = 1e-2 ):
    X = np.clip(X, dtl, np.inf)  # apply hard detection limit
    X = closure( X ) # close
    Y = np.log(X) 
    G = np.nanmean( Y, axis=-1 ) # compute arithmetic mean of log data (== geometric mean of original data)
    return Y - G[..., None]

def iCLR( X: np.ndarray ):
    return closure( np.exp(X) ) # easy!

def mask_minor(X: np.ndarray, athresh: float = 0.1, cthresh: int = 50):
    """
    Find the subset of phases in X containing sufficient abundances to be potentially
    estimated. Useful for e.g., dropping accessory minerals. Phases will be included if >= cthresh measurements
    have an abundance of >= athresh (for each phase). Note that this assumes X is closed (sums to one) but does
    not check this.

    :param X: A (..., n) array containing the abundances of n phases.
    :param athresh: The abundance threshold that must be exceeded for the phase to be considered significant.
                    Default is 0.1 (10%).
    :param cthresh: The number of measurements / pixels in which athresh must be exceeded to include this phase.
                    Default is 50.
    :return: A boolean numpy array of shape (n,) with True's for phases that contain >= cthresh in >= athresh
             measurements, and False otherwise.
    """

    out = np.full(X.shape[-1], False)
    for i in range(X.shape[-1]):
        nvalid = np.sum(X[:, i] >= athresh)
        if nvalid >= cthresh:
            out[i] = True
    return out

# expose transforms more easily
from .boxCox import BoxCoxScaler
from .closureTransform import Closure
from .linearMixtureTransform import LMT
from .logratioTransform import LogRatioScaler
from .absorptionDepth import AbsorptionFeature

# also create an identity transformer
# this can be used to e.g., concatentate input features
# and the original spectra when fitting an estimator
from sklearn.preprocessing import FunctionTransformer
identity = FunctionTransformer(func=None, inverse_func=None)
"""
A simple identity transformer. This can be added as a feature to ModelSet
in order to fit models to concatentated features and spectra (i.e. calling
`mset.F()` will then concatentate any added features and the outputs of
`mset.X()`.) 
"""