import numpy as np
from sklearn.base import TransformerMixin, BaseEstimator,  RegressorMixin, MultiOutputMixin

from . import closure

class AbsorptionFeature(TransformerMixin, BaseEstimator):
    """
    A sklearn compatible Transformer object for extraction absorption depth
    (and optionally position) using feature-fitting (minimum wavelength mapping)
    techniques. These facilitate the creation of hand-crafted features targeted
    at specific absorptions for input into a ML modelling workflow. 
    """
    def __init__(self, features, wavelengths, depth = True,
                 position=False, width=False, asymmetry=False ):
        """
        Initialise a new AbsorptionFeature transformer.

        :param features: A dictionary keyed by feature name and containing 
                         values that are a dictionary of arguments for the
                         `hylite.minimum_wavelength` function. For example:

                         `features={'F2200':{minw=2100., maxw=2200., method='poly', minima=True},
                                    'F11200':{minw=11000., maxw=11500., method='poly', minima=False} }`
        
        :param wavelengths: A list of wavelengths corresponding to the expected input vector (X). Can be optionally overridden during transform.
        :param depth: True if the estimated feature depth should be returned for each fitted feature.
        :param position: True if the estimated feature position should be returned for each fitted feature.
        :param width: True if the estimated feature width should be returned for each fitted feature.
        :param asymmetry: True if the estimated feature asymmetry should be returned for each fitted feature.
        """
        super().__init__()
        self.features = features
        self.wavelengths = wavelengths
        self.depth = depth
        self.position = position
        self.width = width 
        self.asymmetry = asymmetry
        
    def fit(self, X, y=None):
        """ Does nothing as this transform is explicit."""
        return self
    
    def fit_transform(self, X, y=None, **kwargs):
        """
        Identical to `transform(...)`.
        """
        return self.transform(X, **kwargs)
    
    def predict(self, X, **kwargs ): 
        """
        Identical to `transform(...)`.
        """
        return self.transform(X, **kwargs)

    def transform( self, X : np.ndarray, wav=None, names=False):
        """
        Apply the feature transformer to the specified vector of spectra.

        :param X: Array of shape `(n,b)` containing `n` spectra with `b` bands.
        :param wav: Wavelengths corresponding to the bands in X, or None to use the default wavelength array passed during initialisation.
        :param names: If True, a list of names for each computed feature will be returned. This can be useful for e.g., debugging.
        :returns: An (n,jxk) array containing the feature properties (depth, position, width and or asymmetry) for each of the k features fitted.
        """
        # do this here to avoid possible import errors
        import hylite
        from hylite.analyse import minimum_wavelength
        
        # prepare data for fitting
        data = hylite.HyData( X )
        if wav is None:
            wav = self.wavelengths
        data.set_wavelengths( wav )
        
        # do fitting
        results = []
        fnames = []

        for f,kwargs in self.features.items():
            kwargs['vb'] = kwargs.get('vb',False) # add some defaults
            kwargs['method'] = kwargs.get('method','poly')
            F = minimum_wavelength(data, **kwargs)
            for i in range(F.n):
                d = F.model.X()[:,0] # depth
                p = F.model.X()[:,1] # position
                w = F.model.X()[:,2] # width
                a = w * 0 # zero assymetry
                if not F.sym:
                    w += F.model.X()[:,3]
                    a = (F.model.X()[:,2] / F.model.X()[:,3]) - 1
                
                # return what is needed
                out = []
                n = []
                if self.depth: 
                    out.append(d)
                    n.append('depth')
                if self.position: 
                    out.append(p)
                    n.append('position')
                if self.width: 
                    out.append(w)
                    n.append('width')
                if self.asymmetry: 
                    out.append(a)
                    n.append('asymmetry')
                results.append(out)
                fnames.append(['%s_%s'%(f,p) for p in n])
        if names:
            return np.nan_to_num( np.vstack(results).T ), np.hstack(fnames)
        else:
            return np.nan_to_num( np.vstack(results).T )
    
    def inverse_transform( self, Xt : np.ndarray ):
        assert False, "Error - this transform has no inverse!"


