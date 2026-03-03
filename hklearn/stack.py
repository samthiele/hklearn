import numpy as np
import hylite
from natsort import natsorted
from hylite import HyData
from hylite.correct import get_hull_corrected
from sklearn.base import TransformerMixin
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import StratifiedKFold, KFold
from typing import Union

from .sampling import stratified_sample, random_sample

class Stack(object):
    """
    A useful class for grouping data from different (hyperspectra) sensors. Useful for ML
    workflows that use multimodal data to derive predictions. This class is designed to handle
    a lot of the annoying data-munging needed when building or applying ML tasks to one or more
    (coregistered) hyperspectral images. 
    
    This includes functions that manage:
        - removing nans and infs.
        - reshaping too and from vector form.
        - common spectral preprocessing, including smoothing, hull corrections, inverse, etc.
        - transforming target data (y) with any sklearn transform (or hklearn ones like LogRatioScaler).
        - clustering training data to get weights that help balance classification and regression problems.

    Importantly, it is designed to combine the following data, transforms and spectral preprocessing:

    ### Sensor data
    Combine data from different (coregistered) hyperspectral HyImages, HyLibraries or HyClouds and
    handle e.g, nan values and flattening to return a spectral vector using `Stack.X()`.

    ### Target data
    Ingest a target (y) variable, which can be multidimensional (e.g., mineralogy) and handle nan / missing
    values and flattening to derive a target vector using `Stack.y()`.
    
    ### Spectral preprocessing
    Perform often essential spectral preprocessing steps, including hull corrections, log-transforms and smoothing.
    See e.g., `Stack.hc()`, `Stack.log()`, `Stack.inv()` and `Stack.smooth()`, among others.

    ### Transforms
    Fit and apply transforms (any sklearn compatible Transform class) to the spectra (`Stack.X()`) and target
    variables (`stack.y()`). These can be added using `add_transform`, or for some common transforms fit to the 
    relevant part of the stack (e.g., `fit_PCA(...)`).
    
    ### Class balancing
    Many classification (and regression!) problems suffer when training data is unevenly distributed. Stack objects
    can thus create and/or store a classification of the training points (see `Stack.set_groups(...)` and `Stack.fit_groups(...)`)
    that are then used to create weights (`Stack.weights()`) that force each cluster to be equally considered during training
    (where models allow weighted loss functions).
    """

    def __init__(self, names: list = [], data: list = [], y=None, target_names=None):
        """
        Initialize the Stack with sensor data and optional target values.

        :param names: List of sensor names.
        :param data: List of HyData instances corresponding to the sensors.
        :param y: Optional target variable to store. Default is None.
        :param target_names: Optional list of names associated with the target variables.
        """
        # handle X and y variables
        self.nsamples = 0 # this will eventually contain the number of (valid) samples in this stack
        self.items = {n: d for n, d in zip(names, data)}
        self.items['y'] = None
        self.valid = None
        self._groups = None
        if isinstance(y, hylite.HyData):
            self.items['y'] = y
        elif isinstance(y, np.ndarray) or isinstance(y, list):
            self.items['y'] = hylite.HyData( np.array(y) )
            self.items['y'].set_band_names(target_names)
        self._generateValid()
        
        # get target names from y variable if needed.
        self.target_names = target_names
        if (self.target_names is None) and isinstance(y, HyData) and (y.has_band_names()):
            self.target_names = y.get_band_names()

        self.subsets = {} # named data masks (boolean numpy arrays) used to define data splits (test, train, validation) or folds.
        self.transforms = {}  # any fitted transforms will be stored here later
        self.preprocessing = [] # this will contain the spectral preprocessing history / pipeline
    
    def __getitem__(self, key):
        if key in self.items:
            return self.items[key]
        elif key in self.transforms:
            return self.transforms[key]
        else:
            assert False, "Error - stack does not contain a sensor or transform called %s" % key

    def _generateValid(self):
        """
        Generate mask defining valid data in all sensors. Also define xmn and xmx to allow slight
        variations in data shape (if e.g. data is one pixel off....).
        """
        masks = [np.isfinite(v.data).all(axis=-1) for v in self.items.values() if v is not None]
        dims = np.array([m.shape for m in masks])
        if len(dims[0]) >= 2: # image and library type data
            self.xmx, self.ymx = np.min(dims, axis=0)
            if not np.all([ (d[0] == self.xmx) & (d[1] == self.ymx) for d in dims]):
                print("Warning: images in stack have different shapes. xdim is %d-%d and ydim %d-%d" % (np.min(dims[:,0]),
                                                                                                        np.max(dims[:,0]),
                                                                                                        np.min(dims[:,1]),
                                                                                                        np.max(dims[:,1])))

            valid = np.all([np.isfinite(v.data[:self.xmx, :self.ymx, :]).all(axis=-1) for v in self.items.values() if v is not None], axis=0)

            if self.valid is None:
                self.valid = valid
            else:
                self.valid = np.logical_and(self.valid[:self.xmx, :self.ymx], valid)
        else: # HyCloud type data
            self.xmx = int(np.min(dims))
            self.ymx = None
            if not np.all([ (d[0] == self.xmx) for d in dims]):
                print("Warning: clouds in stack have different number of points. Count is %d-%d" % (np.min(dims[:,0]),
                                                                                                    np.max(dims[:,0]) ))
            valid = np.all([np.isfinite(v.data[:self.xmx, :]).all(axis=-1) for v in self.items.values() if v is not None], axis=0)
            
            if self.valid is None:
                self.valid = valid
            else:
                self.valid = np.logical_and(self.valid[:self.xmx], valid)
        self.nsamples = np.sum(self.valid)
        if self.nsamples == 0:
            print('Warning - stack contains no valid data!')
        
    # basic functions for data munging
    # (getting, setting, masking and reshaping)
    def print(self):
        """
        Useful function to see what is in a Stack.
        """
        if self.items['y'] is not None:
            print("Stack containing %d observations from %d datasets and %d target variables:"%(
                                                                            len(self.X()),
                                                                            len(self.items)-1,
                                                                            self.y().shape[-1]))
        else:
            print("Stack containing %d observations from %d datasets and 0 target variables:"%(
                                                            len(self.X()),len(self.items)))
        
        print("\tHyperspectral Data:")
        for k,v in self.items.items():
            if k == 'y': continue
            print("\t\t - %s: %d bands" %(k,v.band_count()))
        
        if (self.items['y'] is not None) and (self.target_names is not None):
            print("\tTarget variables:")
            for i,n in enumerate(self.target_names):
                mn,md,mx = np.percentile(self.y()[:,i],(0,50,100))
                print("\t\t %s: min=%.2f median=%.2f max=%.2f"%(n,mn,md,mx))
        
    def set_sensor(self, name: str, data: HyData):
        """
        Add or update a sensor.
        :param name: The name of the sensor (e.g., 'fenix').
        :param data: A HyData instance containing the spectra and associated wavelengths.
        """
        self.items[name] = data
        self._generateValid()
        
    def set_y(self, y : HyData, target_names : list = None ):
        """
        Add or update the y-variable (regression or classification target) of this stack.
        :param y: A HyData instance or numpy array containing the y-variable to add. Should have shape compatible with the underlying data in this stack.
        :param target_names: Name of each variable in y (in case of multivariate regression). If None (default), target names will be taken from the HyData object's band names.
        """
        self.set_sensor('y', y)

        # store row names
        if self.target_names is not None:
            self.target_names = target_names
        elif y.has_band_names():
            self.target_names = y.get_band_names()
    
    def X(self, sensor : Union[str,list] = None, transform : bool =False, subset : str ='all'):
        """
        Get a numpy feature vector for the specified sensor.
        :param sensor: The sensor name. If None (default) then all spectra are concatenated.
        :param transform: If True, any transforms defined in the transform dict will be applied. First, transforms defined for specific
                sensors will be applied (keys with sensor names), then if an 'all' key is defined this transform will be applied to
                the concatenated stack.
        :param subset: The subset to return. Typical options are "train", "test", "validation" and "all". These can be set using `set_test_set(...)` and `set_validation_set(...)` functions.
                       Additionally, n-fold subsets can be set using set_folds(...).
        :return: A (n,b) numpy array as returned by data.X(onlyFinite=True) a(or 1 - data.X(onlyFinite=True) if
                 the sensor was added with invert=True specified).
        """
        if sensor is None:
            X = np.hstack([self.X(k, transform=transform) for k in self.items.keys() if k != 'y'])
            if transform and ('all' in self.transforms):
                X = self.transforms['all'].transform(X)
        elif isinstance(sensor, list) or isinstance(sensor, tuple) or isinstance(sensor, np.ndarray):
            return np.vstack([self.X(n, transform=transform, subset=subset) for n in sensor])
        else:
            assert sensor in self.items, "%s is not part of this stack." % str(sensor)
            if self.ymx: # images and hylibraries
                X = self.items[sensor].data[:self.xmx, :self.ymx, :][self.valid, :]
            else: # hyperclouds
                X = self.items[sensor].data[:self.xmx, :][self.valid, :]
            if transform and (sensor in self.transforms):
                X = self.transforms[sensor].transform(X)
        
        # subset if needed
        if subset != 'all':
            assert subset in self.subsets, "Subset %s not found. Options are %s"%(subset, str(list(self.subsets.keys())))
            return X[self.subsets[subset]]
        return X

    def y(self, name : Union[str,list] = None, *, transform : bool = False, target_names : bool = False, subset : str = 'all'):
        """
        Return any target data associated with this stack, as per `set_y(...)`.
        :param transform: If True, the 'y' transform registered in `self.transforms` will be applied. Default is False.
        :param target_names: If True, target names will be returned alongside y. Default is False.
        :param subset: The subset to return. Typical options are "train", "test", "validation" and "all". These can be set using `set_test_set(...)` and `set_validation_set(...)` functions.
                       Additionally, n-fold subsets can be set using set_folds(...).
        :return: A (n,[v]) array of target values, and optionally v row names.
        """
        # get "y" and apply transform if need be
        y = self.X(sensor='y', transform=transform, subset=subset)

        # return specific targets rather than whole set?
        if name is not None:
            if not isinstance(name, list) or isinstance(name,np.ndarray) or isinstance(name, tuple):
                name = [name]
            ix = []
            for n in name:
                assert n in self.target_names, "Stack has no target called %s"%str(n)
                ix.append( self.target_names.index(n) )
            y = y[:,ix]
        
        # return
        if target_names:
            return y, self.target_names
        else:
            return y
        
    def get_wavelengths(self, sensor: str = None):
        """
        Get the wavelengths associated with the specified sensor.
        :param sensor: The sensor name. If None (default) then all spectra are concatenated.
        :return: A numpy array of wavelengths, as returned by sensor.get_wavelengths()
        """
        if sensor is None:
            return np.hstack([self.items[k].get_wavelengths() for k in self.items.keys() if k != 'y'])
        elif isinstance(sensor, list) or isinstance(sensor, tuple) or isinstance(sensor, np.ndarray):
            return np.hstack([self.get_wavelengths(n) for n in sensor])
        else:
            assert sensor in self.items, "%s is not part of this stack." % str(sensor)
            return self.items[sensor].get_wavelengths()
    
    def get_sensors(self):
        """
        Return the names of the sensors in this stack.
        """
        return [k for k in self.items.keys() if k!='y' ]

    def reshape(self, data: np.ndarray):
        """
        Reshape the specified data array (e.g. prediction results) back to the original image dimensions.
        """
        if self.ymx is not None:
            if len(data.shape) == 1:
                out = np.zeros((self.xmx, self.ymx), dtype=data.dtype)  # 2D array
            else:
                out = np.zeros((self.xmx, self.ymx, data.shape[-1]), dtype=data.dtype)  # 3D array
        else:
            if len(data.shape) == 1:
                out = np.zeros((self.xmx), dtype=data.dtype)  # 1D array
            else:
                out = np.zeros((self.xmx, data.shape[-1]), dtype=data.dtype)  # 2D array

        out[self.valid] = data  # copy data across

        # add nans as background?
        if out.dtype.kind == 'f':
            out[~self.valid] = np.nan

        return out
    
    def mask(self, mask: np.ndarray):
        """
        Values flagged as True in the mask array will not be returned by X(...).
        """
        if self.ymx:
            if len(mask.shape) > 2: # retained band dimension
                self.valid = np.logical_and(self.valid, ~mask[:self.xmx, :self.ymx, 0])
            else: # dropped band dimension
                self.valid = np.logical_and(self.valid, ~mask[:self.xmx, :self.ymx])
        else:
            if len(mask.shape) > 1: # retained band dimension
                self.valid = np.logical_and(self.valid, ~mask[:self.xmx, 0])
            else:  # dropped band dimension
                self.valid = np.logical_and(self.valid, ~mask[:self.xmx])
        
        # update nsamples
        self.nsamples = np.sum(self.valid)
        if self.nsamples == 0:
            print('Warning - stack contains no valid data!')
    
    # The following functions fit transforms that can (optionally) be applied
    # to the outputs of self.X(). E.g., PCA transforms.
    def add_transform(self, name : str, transform : TransformerMixin ):
        """
        Add a transform object (must be compatable with) sklearn TransformerMixin 
        structure to this stack.

        :param name: The name of the sensor that this transform should be applied to. Note that
                     (1) this could overwrite previously fit transforms (e.g., from `fit_pca`), (2)
                     the special term 'all' can be used to specify a transform that should be fit to 
                     all data (after concatenating; i.e. the output of `X(transform=False)`) and (3),
                     the special term 'y' can be used to specify that a transform should be applied to
                     the y-variable (i.e. such that `y(transform=True) = some_transform.transform( y(transform=False) ).
        """
        self.transforms[name] = transform # easy!
    
    def pca(self, sensors:list = None, per_sensor:bool = True, concat:bool =True, n_components:float=0.99, normalise:bool=True, **kwds):
        """
        Utility function to quickly add one or more PCA transforms to this stack to reduce the dimensionality
        of the input (hyperspectral) data. Note that this will clear all other defined transforms (except for the
        'y' transforms). 

        :param sensors: a list of sensors to add PCA transforms for.
        :param per_sensor: If True (default), a PCA is fit/applied first for each sensor independently.
        :param concat: If True (default), a PCA is fit/applied for the concatenated feature vectors each sensor in the stack.
        :param n_components: The cumulative variance threshold to apply. This determines how many bands are retained. Floating point values < 1
                     are treated as a variance threshold. If an integer is passed, this many bands will be retained (for each sensor).
        :param normalise: If True (default), retained bands are normalised to have unit standard deviation.
        :keywords: Keywords are passed to the sklearn.transform.PCA( ... ).
        """
        from sklearn.decomposition import PCA

        # clear all transforms except in y 
        if 'y' in self.transforms:
            self.transforms = {'y':self.transforms['y']}
        else:
            self.transforms = {}
        
        if sensors is None:
            sensors = [k for k in self.items.keys() if k != 'y']
        
        # fit per-sensor PCA
        if per_sensor:
            for k in sensors:
                pca = PCA(n_components=n_components, whiten=normalise, **kwds)
                self.transforms[k] = pca.fit(self.X(k))
        
        # add additional PCA that operates on concatenated components 
        if concat:
            pca = PCA(n_components=n_components, whiten=normalise, **kwds)
            self.transforms['all'] = pca.fit(self.X(transform=True))
    
    # The next functions handle groups for e.g., doing stratified splits 
    # defining test and train subsets, or handle class-balanced loss functions.
    def set_groups( self, groups:np.ndarray ):
        """
        Specify groups for the pixels in this Stack to facilitate stratified splitting, 
        define test, train and validation subsets, or handle class-balanced loss functions.
        
        Note that the group with the ID -1 is used to signify nan, invalid or otherwise removed classes; these
        will be ignored (weight=0) during training.

        :param: A numpy array containing the group IDs.
        """
        target_count = self.X().shape[0]
        if groups.shape[0] == target_count:
            self._groups = groups # easy!
        else:
            try:
                if self.ymx:
                    self._groups = groups[:self.xmx, :self.ymx, : ][self.valid, : ] # groups is a 2D array
                else:
                    self._groups = groups[:self.xmx][self.valid] # groups is a 2D array
            except:
                assert False, "y has incompatible shape %s. Expected (%d,%d,n)." % (str(groups.shape), self.xmx, self.ymx)
        
        self._groups = np.nan_to_num(self._groups, nan=-1, posinf=-1, neginf=-1).astype(int) # convert to integer and remove nans (replace with 0)

    def groups(self):
        """
        Returns the per-pixel group ids to facilitate e.g., stratified splitting or class-balancing.
        """
        if hasattr(self, '_groups'):
            return self._groups
        else:
            return np.zeros( self.X().shape[0] )
    
    def weights(self):
        """
        Get weights corresponding to each entry in self.X() such that 
        class weights are balanced, using sklearn.utils.class_weight.compute_sample_weight. 
        
        Any entries denoted with the special group ID of -1 will get a weight of 0 (as these
        are considered to be invalid or noise).
        """
        n = self.groups()
        w = np.zeros( self.X().shape[0] )
        valid = n != -1
        w[valid] = compute_sample_weight(class_weight="balanced", 
                                         y=n[valid])
        return w
    
    def group_with_hdbscan(self, ndim : int, *, x=False, y=True, 
                   xtransform=True, ytransform=True, plot=False, **kwds):
        """
        Compute per-pixel group ids using the sklearn implementation of HDBSCAN. 
        
        :param ndim: The number of dimensions to perform clustering in (a PCA transform is used to project features into this low-dimensional space)
        :param x: If True, self.X() will be used as features for the clustering.
        :param y: If True, self.y() will be used as features for the clustering.
        :param xtransform: If True, any relevant transforms will be applied to the x-variable before PCA and clustering.
        :param ytransform: If True, any relevant y-transform specified by `add_transform` will be applied to the y-variables before PCA and clustering.
        :param plot: If True, a simple matplotlib plot will be created for checking the clusters make some sense, using the first 3 PCA components.
        :keywords: All keywords are passed directly to sklearn.cluser.HDBSCAN.
        :returns: Two numpy arrays - the PCA components used for clustering, and the corresponding cluster labels. Useful for checking sensible clusters.
        """
        from sklearn.cluster import HDBSCAN
        from sklearn.decomposition import PCA
        
        # prepare features for clustering
        assert x or y, "One of x or y must be true, otherwise no features are available for clustering?"
        X = []
        if x:
            X.append( self.X(transform=xtransform) )
        if y:
            if self.y() is not None:
                X.append( self.y(transform=ytransform) )
        if len(X) > 1:
            X = np.hstack(X)
        else:
            X = X[0]
        
        # fit a PCA and apply
        pca = PCA(ndim).fit_transform(X)

        # do clustering
        C = HDBSCAN(**kwds)
        C.fit(pca)
        self.set_groups(C.labels_) # save groups
        
        #  plot?
        if plot:
            import matplotlib.pyplot as plt
            fig = plt.figure()
            ax = fig.add_subplot(projection='3d')
            n = C.labels_
            mask = n != -1
            ax.scatter( pca[~mask,0], pca[~mask,1], pca[~mask,2], s=1, alpha=0.1, c='gray', zorder=0 )
            ax.scatter( pca[mask,0], pca[mask,1], pca[mask,2], s=1, alpha=0.1, c=n[mask], cmap='gist_ncar',zorder=2 )
            ax.set_xlabel("C1")
            ax.set_ylabel("C2")
            ax.set_zlabel("C3")
            fig.show()

        return pca, C.labels_
    
    def group_with_binning(self, y : Union[str,np.ndarray], nbins:int=5, transform:bool=False):
        """
        Bin the specified target variable into `nbins` different classes and set these as the "groups" associated with this stack. This can be done
        to ensure stratified splitting that corrects for often very inhomogeneous distributions of the target variable (e.g., target variables that are only
        rarely greater than zero).

        :param y: A target y variable (must have the same length as `len(self.y())`) or a string specifying which target variable to use (see `self.y(...)`).
        :param nbins: The number of bins (classes) to split the data into.
        :param transform: If True and y is provided as a string, then the y-variable will be transformed according to `self.transforms['y']` (see `self.y(...)`).
        :returns: Two numpy arrays, one containing the counts per group, and the second the bins used to define them (as returned by `numpy.hist`).
        """
        if isinstance(y, str):
            y = self.y(name=y, transform=transform)
        assert len(y) == len(self.y()), "%d has an incompatible shape with this stack"%(len(y))

        counts,bins = np.histogram( y, bins=nbins ) # bin the data
        classes = np.digitize(y, bins[1:], right=True ).squeeze() # compute which bin each y variable fits in
        self.set_groups(classes) # save groups
        return counts, bins
    
    def stratified_sample( self, n:Union[int,float]=1, ignoreInvalid:bool=True, exclude:list=None, replace:bool=True):
        """
        Return a mask for a stratified sample containing `n` randomly selected points from each defined group, without replacement.

        :param n: The number of samples to draw from each group. If a float, then `int(n*self.nsamples/ngroups)` will be drawn instead.
        :param ignoreInvalid: If True, samples with the group ID of -1 will be ignored.
        :param exclude: [optional] An array with shape (nsamples,) such that all entries scored as True will be ignored during sampling. Useful for 
                        e.g., avoiding sampling from validation samples.
        :returns: A boolean array with shape (nsamples,) containing True for samples included in the split and False otherwise (for use in slicing).
        """
        assert self.groups is not None, "Error - please define groups before doing stratified splitting."
        g = self.groups()
        if isinstance(n, float):
            n = n * self.nsamples / len(np.unique(g[g!=-1]))
        return stratified_sample( g ,n=int(n), ignoreInvalid=ignoreInvalid, exclude=exclude, replace=replace )

    def random_sample(  self, n:Union[int,float]=1, exclude:list=None, replace:bool=True ):
        """
        Generate a random subset of points from this Stack.

        :param n: The number of samples to draw. If a float, then `int(n*self.nsamples)` will be drawn instead.
        :param ignoreInvalid: If True, samples with the group ID of -1 will be ignored.
        :param exclude: [optional] An array with shape (nsamples,) such that all entries scored as True will be ignored during sampling. Useful for 
                        e.g., avoiding sampling from validation samples.
        :returns: A boolean array with shape (nsamples,) containing True for samples included in the split and False otherwise (for use in slicing).
        """
        if isinstance(n, float):
            n = n * self.nsamples
        return random_sample( self.y().shape[0], int(n), exclude=exclude, replace=replace )

    def set_folds(self, k : int = 5, subset='all', use_groups:bool=True):
        """
        Define subsets representing k-folds. 
        
        :param k: The number of folds to create. Default is 5.
        :param subset: The subset to define folds in. Default is all data, but can be changed to e.g., 'train' to keep independent test data.
        :param use_groups: If True (default), and groups are defined, a stratified split will be used to define the folds.
        """
        
        # get subset where folds are being defined
        n = self.y().shape[0]
        
        if subset=='all':
            available = np.full( n, True )
        else:
            assert subset in self.subsets, "No subset %s in stack.subsets. Options are %s."%(subset,list(self.subsets.keys()))
            available = np.full( n, False )
            available[ self.subsets[subset] ] = True # don't use other subsets
        
        # stratified k-fold split (maintains class proportions)
        if (self._groups is not None) and (use_groups):
            kf = StratifiedKFold(k, shuffle=True )
            c = self.groups()[available]

        # random k-fold split
        else: 
            kf = KFold(k, shuffle=True)
            c = np.ones(n)[available] # fake groups
        
        # do splitting
        ixx = np.arange(n)
        for i, (train_index, test_index) in enumerate(kf.split(c,c)):
            fold = np.full(n, False)
            fold[ ixx[available][test_index] ] = True
            self.subsets['fold_%d'%(i)] = fold

    def set_validation_set( self, mask:np.ndarray ):
        """
        Flag certain measurements as part of the validation set (which can be 
        returned using the `subset` argument in X(..,) and y(...)).

        :param mask: A numpy array of the same length as `stack.X()` containing True 
                     for entries to reserve for validation purposes.
        """
        assert len(mask) == len(self.y()), "Error - mask has %d elements but the Stack has %d data" % ( len(mask),len(self.y()) )
        self.subsets['validation'] = mask
        self._updateTrainSubset() # define training subset too
        
    def set_test_set( self, mask:np.ndarray ):
        """
        Flag certain measurements as part of the test set (which can be 
        returned using the `subset` argument in X(..,) and y(...)).

        :param mask: A numpy array of the same length as `stack.X()` containing True 
                     for entries to reserve for validation purposes.
        """
        assert len(mask) == len(self.y()), "Error - mask has %d elements but the Stack has %d data" % ( len(mask),len(self.y()) )
        self.subsets['test'] = mask
        self._updateTrainSubset() # define training subset too
        
    def _updateTrainSubset(self):
        """ Update the train subset given the test and validation subsets"""
        # define training subset too
        self.subsets['train'] = np.full( len(self.y()), True )
        for k in ['validation', 'test']:
            if k in self.subsets:
                self.subsets['train'][self.subsets[k]] = False
        
    # The following functions make a copy of this stack
    # after applying some spectral processing operation
    def _transform(self, func, func_args: dict = {}):
        """
        Apply the specified function to all parts of this Stack and return a new Stack. func_args should be a dict keyed by sensor names and with a HyData instance
        as its first argument. func_args determines the other arguments (specified per sensor). func should also return a HyData instance.

        :param func: The function to call on all sensors in this stack.
        :param func_args: A dict specifying the arguments that will be past to func for each sensor, such that: func( <sensor HyData>, **func_args[<sensor name>] ). Optionally
                          the 'default' key can be used to specify the same arguments for all sensors.
        """
        names = []
        data = []
        for k, v in self.items.items():
            if k == 'y':
                continue

            # get valid data
            arr = hylite.HyData(self.X(k))
            arr.set_wavelengths(self.get_wavelengths(k))

            # determine args
            args = func_args.get('default', {}).copy()
            for k2, v2 in func_args.get(k, {}).items():
                args[k2] = v2

            # apply function
            # print(args)
            arr = func(arr, **args)

            # put back into the original data type
            data.append(self[k].copy(data=False))
            data[-1].data = self.reshape(arr.data)
            data[-1].set_wavelengths(arr.get_wavelengths())

            names.append(k)
        stack = Stack(names, data, y=self['y'], target_names = self.target_names )
        stack._groups = self._groups
        stack.subsets = self.subsets
        stack.preprocessing = self.preprocessing + [(func, func_args)]
        return stack
    
    def hc(self, ranges={}, hull={}, vb=True):
        """
        Get a hull corrected version of this stack.
        :param ranges: An optional dictionary specifying the wavelength range (tuple) to hull correct for each sensor (string keys).
        :param hull: An optional dictionary specifying if 'upper' (default) or 'lower' hull correction should be applied for each sensor (string keys).
        :param vb: True if a progress bar should be created. Default is True.
        """
        args = {'default': {'vb': vb}}
        for k, v in ranges.items():
            if k not in args:
                args[k] = {}
            args[k]['band_range'] = v
        for k, v in hull.items():
            if k not in args:
                args[k] = {}
            args[k]['hull'] = v

        return self._transform(get_hull_corrected, args)

    def log(self, negative=True, ratio=False, dtl=1e-4):
        """
        Return the negative (default) log of the spectra in this Stack. This transform can help exaggerate small absorption features. If 
        ratio is True, this returns the log ratio of the spectra, i.e.: log( (1-spectra) / spectra ). This even further exaggerates small features
        (and noise).

        :param negative: If True (default), return the negative log or log-ratio.
        :param ratio: If True, return the log of (1-spectra) / spectra. Default is False.
        :param dtl: The minimum value allowed (detection limit) to ensure the log transform does not create infs.
        """

        def l(data, **kwargs):
            out = data.copy()
            if ratio:
                out.data = np.log( np.clip( (1 - data.data), dtl, np.inf) / np.clip( data.data, dtl, np.inf ) )
            else:
                out.data = np.log( np.clip( data.data, dtl, np.inf ) )
            if negative:
                out.data *= -1
            return out

        return self._transform(l)

    def inv(self, clip=False):
        """
        :return: A copy of this stack with spectra inversed (1 - r). If clip is True, an output range from 0 - 1 is enforced.
        """
        def i(data, **kwargs):
            out = data.copy()
            out.data = 1 - data.data
            if clip:
                out.data = np.clip( out.data, 0, 1 )
            return out
        return self._transform(i)
    
    def norm(self):
        """
        Normalise spectra to sum to 1.
        """
        def i(data, **kwargs):
            out = data.copy()
            out.data = out.data / np.nansum( out.data, axis=-1)[...,None]
            return out
        return self._transform(i) 

    def subset(self, bands={}):
        """
        Return a copy of this stack with the data subset to the specified ranges.
        """
        args = {'default': {'bands': (0, -1)}}
        for k, v in bands.items():
            if k not in args:
                args[k] = {}
            args[k]['bands'] = v

        #print(args)
        return self._transform(hylite.HyData.export_bands, args)
    
    def resample(self, wavelengths, bthresh=300.):
        """
        Return a copy of this stack with the spectra resampled onto the specified wavelengths.
        See hylite.HyData.resample(...) for more details.
        :param wavelengths: A dictionary containing the wavelength array for each sensor in the stack.
        :param bthresh: Maximum distance (in nm) within which two bands are still treated as related when matching bands. See `hylite.band_select_threshold`.
                        Note that the default here is very very generous, as normally for ML applications we want to force this resampling.
        :param strict: True if strict resampling should be included (throws an error if wavelength ranges do not match). Default is False. 
        """
        args = {'default': {'agg': True, 'vb':False, 'partial':False,
                            'thresh':bthresh}}
        
        # default to no subsampling
        for k in self.get_sensors():
            if k not in args:
                args[k] = {}
            args[k]['w'] = self.get_wavelengths(k)
        
        # add any specifified actually resampling
        for k, v in wavelengths.items():
            if k not in args:
                args[k] = {}
            args[k]['w'] = v
        return self._transform(hylite.HyData.resample, args)

    def smooth(self, window=7, method='savgol', order=1):
        """
        Return a copy of this stack containing smoothed spectra.
        :param window: The window size to use for the (spectral) smoothing.
        :param method: The method to use. Can be 'savgol' or 'median'.
        :param order: The order of the fitted polynomial (for savgol smoothing only).
        """
        def i(data, **kwargs):
            out = data.copy()
            if 'savgol' in method.lower():
                out = out.smooth_savgol(window=window, poly=order)
            elif 'median' in method.lower():
                out.smooth_median(window=window)
            else:
                assert False, "%s is an unknown method. Should be 'savgol' or 'median'."%method
            return out
        
        return self._transform(i)

    # IO functions for quickly saving and loading Stack objects
    def save(self, path, **kwds ):
        """
        Save this stack to the specified location using dill.
        :param path: The place to save this stack.
        :keywords: Keywords are all passed to dill.dump.
        """
        from dill import dump, load # do this here so dill is an optional dependency
        with open(path, mode="wb") as f:
            dump(self, f, **kwds)

    @classmethod
    def load(cls, path ):
        """
        Load a Stack from disk.
        """
        from dill import dump, load # do this here so dill is an optional dependency
        with open(path, mode="rb") as f:
            return load(f)
