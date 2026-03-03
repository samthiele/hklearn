import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, MultiOutputMixin
from sklearn.linear_model import Lasso
from hylite.analyse import band_ratio
from hylite import HyData

class BRE(BaseEstimator, RegressorMixin):
    """
    Estimate target variables using band ratio operations. These can be established
    or otherwise physics based, e.g., NDVI, alteration index, or found using an optimisation
    routine that automatically selects relevant bands on a training dataset.

    Note that band ratio estimators are best use as "features" (in the context of `stack.fit_feature(...)`), the
    results of which can then be passed to a different model to get quantitative predictions.
    """

    def __init__(self, numerator=None, denominator=None, negative=False,
                 thresh=None, mint=-10, maxt=10, wav=None, wav_range=None):
        """
        Construct a predefined band ratio (if numerator and denominator are known), or a stub class to use
        for fitting. In this latter case, numerator and denominator should both be None.
         
        Predefined ratios can be specified using syntax similar to `hylite.analyse.band_ratio`. For example,
        the following band ratio (NDVI):

            br = [ 5 - 4 ] / [ 5 + 4 ],

        Could be represented with `numerator=[5,-4], denominator=[5,4]`.

        Similarly, `numerator=[5,-4]`, `denominator=[(3,5)]` would compute the difference between
        band 5 and band 4, and divide this by the average of band three to five.

        :param numerator: a list of band indices to use to compute the numerator. Positive integers represend band
                        that should be summed, negative integers bands that should be subtracted, and tuples
                        containing two bands used to represent averages of multiple bands.
        :param denominator: a list of band indices to use to compute the denominator. Will be parsed the same as the numerator argument.
        :param negative: If True, -numerator / denominator will be returned. Default is False.
        :param thresh: Output values lower than this threshold will be set to 0. This can be useful for many band ratios that are
                       only meaningful if e.g., their value exceeds 1. Set as None to disable (both during evalutation and fitting). To enable for
                       band ratio fitting, set to some initial threshold value (e.g., 1.0 is always a good guess). 
        :param mint: minimum thresh value to use during fitting. Default is -10.
        :param maxt: maximum thresh value to use during fitting. Default is 10.
        :param wav: [Optional] a wavelength array that is used to convert floating point values in the numerator and denominator
                    lists to band indices (as is standard in `hylite`).
        :param wav_range: [Optional] Tuple defining the minimum and maximum bands (float = wavelength if wav is defined, int = band index) to consider during the fitting process.
        """
        self.numerator = numerator
        self.denominator = denominator
        self.thresh = thresh
        self.mint = mint
        self.maxt = maxt
        self.wav = wav
        self.wav_range = wav_range
        self.best_score = -np.inf
        self.negative = negative # becomes true if -br correlates with the target 

        # wrap numerator and denominator in lists if needed
        if not (isinstance(self.numerator, list) \
            or isinstance(self.numerator, np.ndarray) \
            or isinstance(self.numerator, tuple) \
            or self.numerator is None):
            self.numerator = [self.numerator]
        if not (isinstance(self.denominator, list) \
            or isinstance(self.denominator, np.ndarray) \
            or isinstance(self.denominator, tuple) \
            or self.numerator is None):
            self.denominator = [self.denominator]

        if self.wav is not None: # replace wavelengths with band indices
            for l in self.numerator, self.denominator:
                if l is None:
                    continue
                for i in range(len(l)):
                    if isinstance(l[i], tuple): # band averaging...
                        l[i] = list(l[i])
                        if not isinstance(l[i][0], int):
                            l[i][0] = int( np.argmin( np.abs(self.wav - np.abs(l[i][0]) ) ) * np.sign(l[i][0]) )
                        if not isinstance(l[i][1], int):
                            l[i][1] = int( np.argmin( np.abs(self.wav - np.abs(l[i][1]) ) ) * np.sign(l[i][1]) )
                        l[i] = tuple(l[i])
                    elif not isinstance(l[i], int):
                        l[i] = int( np.argmin( np.abs(self.wav - np.abs(l[i]) ) ) * np.sign(l[i]) )

    def fit(self, X: np.ndarray, y: np.ndarray, 
            sample_weight=None, metric='pearson',
            n_init=10, n_trials=100, n_jobs=1, np=np  ):
        """
        Fit a band ratio that maximises the (pearsons) corellation to the target variable (y).
        Note that this requires `optuna`, to perform a Tree-Parson optimisation. The fitted band ratio will be
        of the form:

        >    br = (n1 + a * n2) / (d1 + b * d2)
        
        Where a and b are each one of {-1, 0, 1}. Note that if `self.thresh` != None (based on how
        the estimator was constructed), a threshold term will also be fit such that `br < thresh = 0`.
        
        Note that this function has been written to allow cupy GPU accelleration if it is available. This
        can provide a significant speed boost to fitting (as many many many band ratio calculations are 
        performed during fitting). To activate this, pass the `cupy` to the `np` argument of the fit function. 

        :param X: a numpy array containg a vector of spectral data, with spectral bands in the last dimension. 
        :param y: a numpy array containing the target (y) variable to maximise correlation with. 
        :param sample_weight: [optional] weights that emphasise the importance of some samples over others during fitting.
        :param metric: The correlation metric to use for optimisation. Options are 'pearson' [default] or 'spearman'.
        :param n_init: The number of initialisation trials to make before estimating likely good / bad combinations.
        :param n_trials: The total number of trials to perform before sampling a "best" solution to use.
        :param n_jobs: The number of (cpu) threads to use for computation. Default is 1 (single threaded). 
        :param np: The numpy implementation to use. Defaults to `numpy`, but can also be used to pass e.g., `cupy` for faster computation
        """

        # do import here so we don't break systems that don't have optuna but don't need it
        try:
            import optuna
        except:
            assert False, "Please install optuna using e.g., pip install optuna" 
        assert len(y.shape) == 1 or y.shape[-1] <= 1, "%s is an invalid shape for y, which must be a single variable."%(y.shape,)
        y = y.squeeze() # remove any empty dimensions

        # make a copy of our arrays in case we are using cupy (in which case these would be copied to GPU)
        X = np.array(X)
        y = np.array(y)

        # handle weights
        if sample_weight is None:
            sample_weight = np.ones( y.shape[0] )
        else:
            sample_weight = np.array(sample_weight) # make a copy in case we are using cupy
        # define our generic band ratio function (faster than hylite implementation and cupy compatible)
        def BR( X, n1, n2, d1, d2, a, b): # evaluate a generic band ratio
            band_ratio = (X[...,n1] + a * X[...,n2]) / (X[...,d1] + b * X[...,d2])
            band_ratio = np.nan_to_num( band_ratio, nan=0.0, posinf=0., neginf=0.) # no bad numbers
            return band_ratio

        # get range of bands to fit to
        brange = (0,X.shape[-1] - 1)
        if self.wav_range is not None:
            D = HyData(X)
            if self.wav is not None:
                D.set_wavelengths(self.wav)
            brange = [D.get_band_index(b) for b in self.wav_range]

        # define our objective function for optimisation
        if 'spearman' in metric.lower():
            metric = _spearman
        elif 'pearson' in metric.lower():
            metric = _pearson
        else:
            assert False, "%s is an unknown metric. Should be 'pearson' or 'spearman'"%metric
        def objective( trial ):
            # get corresponding bands and band weights
            n1 = trial.suggest_int('n1', brange[0], brange[1])
            n2 = trial.suggest_int('n2', brange[0], brange[1])
            d1 = trial.suggest_int('d1', brange[0], brange[1])
            d2 = trial.suggest_int('d2', brange[0], brange[1])
            a = trial.suggest_categorical('a', [-1,0,1])
            b = trial.suggest_categorical('b', [-1,0,1])
            
            # compute band ratio
            br = BR(X,n1,n2,d1,d2,a,b)

            # get and apply threshold if we are using one
            if self.thresh is not None:
                t = trial.suggest_float('t', self.mint, self.maxt)
                br[br < t] = t
            
            # compute correlation and return it as metric to maximise
            r = metric( np, br, y, sample_weight)
            if not np.isfinite( r ):
                return 0 # bad score, go somewhere else!
            
            return abs( r )

        # create optimiser
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction='maximize', # bigger is better! 
        sampler=optuna.samplers.TPESampler(consider_prior=False, # no gaussian prior makes sense here
                            n_startup_trials=n_init)) # explore randomly for some time
        
        # if numerator and denominator are specified, queue these
        if (self.numerator is not None) and (self.denominator is not None):
            params = dict( n1 = self.numerator[0], n2 = 0,
                           d1 = self.denominator[0], d2 = 0, a=0, b=0 )
            if len(self.numerator) > 1:
                params['n2'] = self.numerator[1]
                params['a'] = 1.
            if len(self.denominator) > 1:
                params['d2'] = self.denominator[1]
                params['b'] = 1.
            if self.thresh is not None:
                params['t'] = self.thresh

            # check for and remove tuples...
            for k,v in params.items():
                if isinstance(v, tuple):
                    params[k] = int(np.mean(v)) # replace with center

            # deal with sign
            params['n1'] = abs(params['n1'])
            params['d1'] = abs(params['d1'])
            for i,k in enumerate(['n2','d2']):
                if params[k] < 0:
                    params['ab'[i]] = -1
                params[k] = abs(params[k])

            study.enqueue_trial(params)
            

        # run optimisation
        study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs, gc_after_trial=True)  # Adjust n_trials as needed
        
        # store best score and band ratio fited
        self.best_score = study.best_value
        self.numerator = [study.best_trial.params.get('n1')]
        self.denominator = [study.best_trial.params.get('d1')]
        if study.best_trial.params.get('a') != 0:
            self.numerator.append( study.best_trial.params.get('n2')*study.best_trial.params.get('a') )
        if study.best_trial.params.get('b') != 0:
            self.denominator.append( study.best_trial.params.get('d2')*study.best_trial.params.get('b') )
        if self.thresh is not None:
            self.thresh = study.best_trial.params.get('t')

        # check if correlation is negative or positive and flag accordingly
        self.negative = False
        if metric( np, BR(X,study.best_trial.params.get('n1'),
                          n2=study.best_trial.params.get('n2'),
                          d1=study.best_trial.params.get('d1'),
                          d2=study.best_trial.params.get('d2'),
                          a=study.best_trial.params.get('a'),
                          b=study.best_trial.params.get('b')), y, sample_weight ) < 0:
            self.negative = True
        
        return self # return this to allow chaining as is standard in sklearn

    def predict(self, X  ): 
        """
        Evaluate and return this band ratio operator on the specified spectral data (X).
        """
        if (self.numerator is None) or (self.denominator is None):
            assert False, "Please define or fit this band ratio first."
        
        # compute band ratio
        if 'cupy' in str(X.__class__): # copy onto CPU if cupy is being used
            X = X.get()
        data = HyData(X) 
        if self.wav is not None:
            data.set_wavelengths(self.wav)
        br = band_ratio( data, self.numerator, self.denominator ).data

        # apply threshold (if set) and return
        if self.thresh is not None:
            br[ br < self.thresh ] = self.thresh

        if self.negative:
            return -br
        else:
            return br
    
    def print(self):
        """
        Useful function for printing band ratios.
        """
        if (self.numerator is None) or (self.denominator is None):
            print("Band ratio is not yet fitted.")
            return

        # convert from band indices to wavelengths
        if self.wav is not None:
            n = []
            d = []
            for a,r in zip([n, d], [self.numerator, self.denominator]):
                for b in r:
                    if isinstance(b, tuple):
                        if b[0] < 0:
                            a.append("-%d:%d"%tuple([self.wav[abs(_b)] for _b in b]))
                        else:
                            a.append("%d:%d"%tuple([self.wav[abs(_b)] for _b in b]))
                    else:
                        a.append("%d"%(self.wav[abs(b)]*np.sign(b)))
                        
        if self.negative:
            print("- ",end='')
        print("(%s"%n[0],end='')
        if (len(n) > 1):
            for b in n[1:]:
                print(" + %s"%b,end='')
        print(") / (",end='')
        
        print("%s"%d[0],end='')
        if (len(d) > 1):
            for b in d[1:]:
                print(" + %s"%b,end='')
        print(")") # adds new line too
        

# define functions for calcluating spearman and pearson
# correlation in a what that is compatible with e.g, cupy
def _wcov(np, x,y,w,mx,my):
    return np.sum(w * (x - mx) * (y - my)) # compute weighted covariance
def _wmean(np, x,y,w):
    # compute weighted averages
    wsum = np.sum(w)
    mx = np.sum(x*w) / wsum
    my = np.sum(y*w) / wsum
    return mx,my
def _pearson(np, x,y,w):
    mx,my = _wmean( np, x, y, w ) # compute weighted averages
    wcxy = _wcov( np, x,y,w,mx,my ) # compute covariance
    wcxx = _wcov( np, x,x,w,mx,mx )
    wcyy = _wcov( np, y,y,w,my,my )
    return wcxy / np.sqrt(wcxx * wcyy)
def _spearman(np, x,y,w):
    xrank = np.argsort( x )
    yrank = np.argsort( y )
    return _pearson(np, xrank, yrank, w)
