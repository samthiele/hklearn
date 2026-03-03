import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, MultiOutputMixin
from sklearn.linear_model import Lasso
from hklearn.transforms import LogRatioScaler, LMT, closure

class LME(BaseEstimator, RegressorMixin, MultiOutputMixin, ):
    """
    A scikit-learn compatible estimator class for doing linear-mixture based estimation. This, in essence,
    works as follows:
     1. Training data are used to estimate ideal "endmember" spectra.
     2. Linear unmixing is performed with these endmembers to derive a feature set
        (that ideally corellates well with the target variable or abundances).
     3. A simple (linear or lasso) regression model is fit to predict the target variable from 
        the unmixing results. 
    """
    def __init__(self, *, unmix_method: str = 'non-negative', endmember_method='non-negative',
                       regressor = Lasso(0.01), transformer=LogRatioScaler(), transformLMT=True,
                       breaks=None, phase_names=None, wavelengths=None ):
        """
        Initialise a linear mixture estimator for doing supervised unmixing. This combines an LMT transform,
        which is used to dimensionality reduce a hyperspectral dataset to a set of spectral endmember abundances
        that theoretically correlate well with the regression target (e.g., measured modal mineral abundances).

        :param unmix_method: The unmixing method used by the LMT transform (see `hklearn.transforms.LMT`).
        :param endmember_method: The endmember method used by the LMT transform (see `hklearn.transforms.LMT`).
        :param regressor: A sklearn regressor instance that will be fit to the outputs of the LMT transform(s). Default
                          is a Lasso regression.
        :param transformer: A transformer to apply to y-values before fitting the regressor (but after fitting the LMT).
                           Works like `sklearn.compose.TransformedTargetRegressor`. Default is a LogRatioScaler() as
                           y normally contains compositional data.
        :param transformLMT: True if the above transformer should also be applied to the outputs of the LMT (as these are,
                             in essence, also compositional data).
        :param breaks: A list containing indices or wavelengths of bands to split the data on, such that the LMT transform
                       can be applied separately to different spectral ranges. This can be handy working with e.g.,
                       multiple spectra, for which we want to unmix different ranges separately.
        :param phase_names: (optional) A list of phase names corresponding to bands in y. Default is None. Only used for display.
        :param wav: (optional) A list of wavelengths corresponding to bands in X. Default is None. Only used for display
                    or if `self.breaks` contains wavelengths rather than band indices.
        """
        # init settings
        self.unmix_method = unmix_method
        self.endmember_method = endmember_method
        self.regressor = regressor
        self.transformer = transformer
        self.transformLMT = transformLMT
        self.breaks = breaks
        self.wavelengths = wavelengths
        self.phase_names = phase_names

        # init some properties that may be stored later
        self.lmt = None

    def fit(self, X: np.ndarray, y: np.ndarray, fix_library=False, sample_weight=None ):
        """
        Estimate end-member spectra from a vector of mixed spectra (X) and known abundances (y). This
        uses the non-linear least squares optimisation describe by: dx.doi.org/10.1109/IGARSS.2019.8898441

        :param X: a numpy array with shape (n,b) containing n spectral measurements with b bands.
        :param y: a numpy array with shape (n,c) containing the abundance of c components in n samples.
        :param fix_library: If True, the previously fitted endmember library(ies) will be retained and only,
                            the regressor updated / refit.
        :param sample_weight: [optional] Weights that emphasise the importance of some samples over others during fitting, if the 
                              regressor used supports weights.
        """

        # validate shapes against metadata
        if self.phase_names is None:
            self.phase_names = ['Phase_%d' % (i + 1) for i in range(y.shape[-1])]
        else:
            assert len(self.phase_names) == y.shape[-1], "Error - data has %d phases but %d phase names" % (
                y.shape[-1], len(self.phase_names))
        if self.wavelengths is None:
            self.wavelengths = np.arange(X.shape[-1])
        else:
            assert len(self.wavelengths) == X.shape[-1], "Error - data has %d bands but %d wavelengths" % (X.shape[-1], len(self.wavelengths))

        # init our LMT transforms
        if self.lmt is None:
            fix_library = False # we need to fit something...
        if not fix_library:
            if self.breaks is None:
                self.lmt = LMT(unmix_method=self.unmix_method, endmember_method=self.endmember_method)
            else:
                self.lmt = {}
                breaks = sorted( list(self.breaks) )
                for ix0,ix1 in zip( [0,]+breaks, breaks+[-1,] ): # compute start and end bands of each interval
                    self.lmt[(ix0, ix1)] = LMT(unmix_method=self.unmix_method, endmember_method=self.endmember_method)

        # sort out splitting and fit our MLA transforms
        if fix_library:
            F = self.transform( X )
        else:
            F = self.fit_transform(X, y)

        # transform y?
        if self.transformer is not None:
            y = self.transformer.transform(y)

        # fit our estimator
        try:
            self.regressor.fit(F, y, sample_weight=sample_weight)
        except TypeError:
            self.regressor.fit(F, y)
        
        # return this estimator to allow chaining
        return self

    def getLibrary(self):
        """
        Return a HyLibrary instance containing the
        """
        if self.breaks is None:
            return self.lmt.getLibrary()
        else:
            return [l.getLibrary() for l in self.lmt.values()]

    def fit_transform(self, X, y, **kwds ):
        """
        Fit and transform data using the underlying LMT instances.
        :param X: The data to transform
        :keyword transformLMT: True if the LMT outputs should be transformed with `self.transformer` also. Defaults
                               to the value set when this LME instance was created.
        :return: A (n,b) array of LMT outputs.
        """

        transformLMT = kwds.get("transformLMT", self.transformLMT)

        if self.breaks is None: # easy!
            # fit LMT
            if y is not None: # hack used by `self.transform( ... )` to avoid duplicating this code
                self.lmt.fit(X, y, phase_names = self.phase_names, wav = self.wavelengths)

            # apply transform
            F = self.lmt.transform(X) # these are our features for the subsequent regression
            if transformLMT and self.transformer is not None:
                F = self.transformer.transform(F)
        else: # harder as we need to break X into chunks
            F = []
            for (s,e), lma in self.lmt.items():
                if isinstance(s, float):
                    assert (s > self.wavelengths[0]) and (s < self.wavelengths[-1]), \
                        "Error - breakpoint %s not in wavelength array" % s
                    s = np.argwhere( self.wavelengths > s ).ravel()[0]
                if isinstance(e, float):
                    assert (e > self.wavelengths[0]) and (e < self.wavelengths[-1]), \
                        "Error - breakpoint %s not in wavelength array" % e
                    e = np.argwhere( self.wavelengths < e ).ravel()[-1]
                assert s != e, "Error - cannot have interval with lenth 0. Check breaks %s" % (self.breaks)

                _X = X[:, s:e ] # get subset of X to fit to
                if y is not None: # hack used by `self.transform( ... )` to avoid duplicating this code
                    lma.fit(_X, y, phase_names = self.phase_names, wav =self.wavelengths[s:e]) # fit our LMA
                F.append(lma.transform(_X)) # store the transformed output
            F = np.hstack(F)  # these are our features for the subsequent regression
            if transformLMT and self.transformer is not None:
                F = self.transformer.transform(F)
        return F

    def transform(self, X, **kwds ):
        """
        Fit and transform data using the underlying LMT instances.
        :param X: The data to transform
        :keyword transformLMT: True if the LMT outputs should be transformed with `self.transformer` also. Defaults
                               to the value set when this LME instance was created.
        :return: A (n,b) array of LMT outputs.
        """
        return self.fit_transform(X, y=None, **kwds ) # arguably a nasty hack

    def predict(self, X, close=True ):
        """
        Perform linear unmixing using the fitted endmembers to derive abundance estimates for a set of unknown
        spectra. Note that this requires pysptools to be installed (`pip install pysptools`).

        :param X: A (n,b) numpy array containing a vector of n spectra with b bands.
        :param close: True if a closure should be applied to ensure predictions sum to one. Default is True.
                      (N.B. if the default LogRatioScaler is used then this closure should not do anything).
        :returns: A (n,c) shaped numpy array of abundance estimates.
        """

        # apply LMT transforms to our spectra
        F = self.transform(X) # n.b. if self.transform is not None, this will also be applied to F in transform(...).

        # feed these into our internal regression model
        y_pred = self.regressor.predict(F)

        # transform predictions
        if self.transformer is not None:
            y_pred = self.transformer.inverse_transform(y_pred)

        # close?
        if close:
            y_pred = closure(y_pred)

        return y_pred

