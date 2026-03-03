import numpy as np
from sklearn.base import TransformerMixin, BaseEstimator,  RegressorMixin, MultiOutputMixin
from scipy.optimize import nnls
from scipy.optimize import lsq_linear
from . import closure

class LMT(TransformerMixin, BaseEstimator, RegressorMixin, MultiOutputMixin):
    """
    A class for performing linear mixture analysis based transformations. This supervised transformer
    can be fit to known abundance data to estimate pure-endmember compositions, assuming linear mixing,
    and then applied to derive a dimensionality reduced abundance representation of high-d (e.g. hyperspectral data)
    using conventional linear unmixing approaches.
    """

    def __init__(self, unmix_method: str = 'non-negative', endmember_method='non-negative', close=True):
        """

        :param unmix_method: The method used to do linear unmixing during `transform(...)`.
        :param endmember_method: The method used to solve for endmember spectra during `fit(...)`.
        :param close: True if a closure operator should be applied to linear unmixing outputs during data transformation.
        """
        self.unmix_method = unmix_method
        self.endmember_method = endmember_method
        self.close = close

        self.D = None  # this will be initialised once fit(...) has been called.
        self.rnorm = None  # this will be initialised once fit(...) has been called.
        self.phases = None  # this will be initialised once fit(...) has been called.
        self.wavelengths = None  # this will be initialised once fit(...) has been called.

    def fit(self, X: np.ndarray, y: np.ndarray, 
            phase_names: list = None, wav: np.ndarray = None ):
        """
        Estimate end-member spectra from a vector of mixed spectra (X) and known abundances (y). This
        uses the non-linear least squares optimisation describe by: dx.doi.org/10.1109/IGARSS.2019.8898441

        :param X: a numpy array with shape (n,b) containing n spectral measurements with b bands.
        :param y: a numpy array with shape (n,c) containing the abundance of c components in n samples.
        :param phase_names: (optional) A list of phase names corresponding to bands in y. Default is None. This is
                            only used when constructing spectral libraries for visualisation.
        :param wav: (optional) A list of wavelengths corresponding to bands in X. Default is None. This is
                            only used when constructing spectral libraries for visualisation.
        :returns: this estimator as per sklearn conventions.
        """

        # store any relevant metadata
        if phase_names is None:
            self.phases = ['Phase_%d' % (i + 1) for i in range(y.shape[-1])]
        else:
            assert len(phase_names) == y.shape[-1], "Error - data has %d phases but %d phase names" % (
                y.shape[-1], len(phase_names))
            self.phases = phase_names

        if wav is None:
            self.wavelengths = np.arange(X.shape[-1])
        else:
            assert len(wav) == X.shape[-1], "Error - data has %d bands but %d wavelengths" % (X.shape[-1], len(wav))
            self.wavelengths = wav

        # initialise our endmember dictionary
        self.D = np.zeros((y.shape[-1], X.shape[-1]))

        # residuals
        self.rnorm = np.zeros(X.shape[-1])

        # do optimisation per-band to get endmember spectra
        if 'non-negative' in self.endmember_method.lower():
            for b in range(self.D.shape[-1]):
                self.D[:, b], self.rnorm[b] = nnls(y, X[:, b])
        elif 'fully-constrained' in self.endmember_method.lower():
            for b in range(self.D.shape[-1]):
                x = lsq_linear(y.astype(float), X[:, b].astype(float), bounds=(0., 1.))
                self.D[:, b] = x.x
                self.rnorm[b] = x.cost
        else:
            assert False, "Error - %s is an unknown endmember_method" % self.endmember_method

        # return this estimator to allow chaining
        return self

    def transform(self, X: np.ndarray):
        """
        Use the fitted endmember spectra to derive spectral abundances as a low-dimensionality representation
        of X.

        :param X: The hyperspectral data to convert to spectral abundances.
        :return: A numpy array of transformed abundances.
        """
        if X.ndim == 3: # deal with image arrays
            return np.reshape( self.transform( np.reshape( X, (-1, X.shape[-1]) ) ), X.shape[:-1] + (-1,) )

        # get abundance estimates
        from pysptools.abundance_maps.amaps import NNLS, FCLS
        if 'non-negative' in self.unmix_method.lower():
            A = NNLS(X, self.D)
        elif 'fully-constrained' in self.unmix_method.lower():
            A = FCLS(X, self.D)
        else:
            assert False, "Error - %s is an unknown unmix_method" % self.unmix_method

        if self.close:
            A = closure(A)

        return A

    def inverse_transform( self, A : np.ndarray ):
        """
        Convert abundances back to spectral data using forward linear mixing and the
        spectral library that was computed in `fit(...)`.

        :param A: An array of abundance data to convert to spectra.
        :return: An array of spectra derived by linearly combining the endmember spectra weighted by their abundance.
        """
        if A.ndim == 3: # deal with potential image arrays
            return np.reshape( self.inverse_transform( np.reshape( A, (-1, A.shape[-1]) ) ), A.shape[:-1] + (-1,) )
        return np.dot( A, self.D)

    def predict(self, X):
        """
        In this case, the transformation could also be treated as a prediction. Hence we include it here for
        compatability with e.g., hyperparameter optimisation. Note that this is identical to calling `transform(...)`.
        :param X: The hyperspectral data to convert to spectral abundances.
        :return: A numpy array of transformed abundances.
        """
        return self.transform( X )

    def getLibrary(self):
        """
        Return a HyLibrary instance containing the estimated pure endmembers (found during `fit(...)`.
        """
        assert self.D is not None, "Error - endmember dictionary is not defined. Please call fit(...)" + \
                                   " with appropriate training data."
        import hylite
        return hylite.HyLibrary(self.D[:, None, :], self.phases, wav=self.wavelengths)