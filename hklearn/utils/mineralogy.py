import hylite
from hycore import loadShed
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from sklearn.metrics import r2_score

"""
Define some utility objects and functions that are useful when predicting
mineralogy from hyperspectral data.
"""

# define a set of mineralogy absorption features
# for quick use when defining an AbsorptionFeature 
# transform using hklearn.transforms.AbsorptionFeature
# N.B. These draw heavily on Laukamp et al., 2021 - https://www.mdpi.com/2075-163X/11/4/347 

# Fe related absorptions
F_VNIR = {'F570':dict(minw=500., maxw=600., method='poly', minima=True),
          'F670':dict(minw=600., maxw=750., method='poly', minima=True),
          'F900':dict(minw=750., maxw=950., method='poly', trend=None, minima=False)}
""" Features useful for defining an `hklearn.transforms.AbsorptionFeature` transform that fits and extracts typical mineral absorptions in the VNIR """

# O-H-O and -OH absorptions (plus some e.g., sulfates)
F_SWIR = {'F1400':dict(minw=1350., maxw=1600., method='poly', minima=True), # e.g., water, clays
          'F1750':dict(minw=1700., maxw=1800., method='poly', minima=True), # e.g., sulphates
          'F1900':dict(minw=1800., maxw=2120., method='poly', minima=True), # e.g., H20
          'F2080':dict(minw=2050., maxw=2120., method='poly', minima=True), # e.g., topaz
          'F2160':dict(minw=2120., maxw=2200., method='poly', minima=True), # e.g., kaolinite
          'F2200':dict(minw=2150., maxw=2240., method='poly', minima=True), # e.g., clays, mica
          'F2260':dict(minw=2230., maxw=2300., method='poly', minima=True), # e.g., chlorites
          'F2300':dict(minw=2250., maxw=2340., method='poly', minima=True), # e.g., amphiboles
          'F2340':dict(minw=2250., maxw=2400., method='poly', minima=True), # e.g., carbonates
          }
""" Features useful for defining an `hklearn.transforms.AbsorptionFeature` transform that fits and extracts typical mineral absorptions in the SWIR """

F_VSWIR = {**F_VNIR, **F_SWIR}
""" Features useful for defining an `hklearn.transforms.AbsorptionFeature` transform that fits and extracts typical mineral absorptions in the VSWIR.
    This is just `F_VNIR + F_SWIR`. 
"""

# mwir is a mess... TODO -- work / think about this more! :-)
F_MWIR = {'F4500':dict(minw=4400., maxw=4600., method='poly', minima=True), # e.g., carbonates, quartz
         }
""" Features useful for defining an `hklearn.transforms.AbsorptionFeature` transform that fits and extracts typical mineral absorptions in the MWIR """

# silicate and carbonate peaks
F_LWIR = {'FMI':dict(minw=7640., maxw=10620., method='poly', minima=False), # broad silicate peak [ position is quite informative here ]
          'F11200':dict(minw=10620., maxw=11700., method='poly', minima=False)} # carbonate peak
""" Features useful for defining an `hklearn.transforms.AbsorptionFeature` transform that fits and extracts mineral absorptions in the LWIR """

class MLAStack( object ):
    """
    Load coregistered mineral abundance (MLA) and hyperspectral (HSI) data from 
    one or more `hycore.Shed` instances and preprocess these to:
    
    1. filter the minerals and remove low-abundance phases
    2. define test and train sets
    3. homogenise and combine mineral lists
    4. export to a `hklearn.Stack` object for machine learning applications.

    """

    def __init__( self, sheds, y='MLA_HSI', 
                 thesaurus={}, phases=None, ignore=[], 
                 abundance_thresh=(0.05,100), closure_thresh=0.8,
                 clip=3, vb=True, ):
        """
        Construct a MLAStack instance and homogenise / filter mineral abundances.

        Args:
        - sheds = a list of Shed instances or paths (strings or Path objects) to sheds (that will then be loaded).
        - y = the name of the HyImage within each box in the respective sheds containing our y-variable (e.g., MLA mineral abundances).
        - thesaurus = a dictionary containing mineral names (keys) that should be replaced with a different term (values) before combination.
        - phases = Force the phase list to be as specified. If None, this will be constructed from the input data.
        - ignore = all phase names in this list will be ignored completely (unless they are in the phases list).
        - abundance_thresh = the abundance threshold used to remove minor phases. Should be a tuple containing (t, c) such that at least c pixels must have an abundance > t for a phase to be included.
        - closure_thresh = MLA mineralogy must sum to at least this value. Removes pixels dominated by (1) removed [rare] phases, and (2) porosity. 
        - clip = The number of pixels to clip from the edges of the loaded images (using a binary erode), as these are often dodgy. Default is 3.
        """

        # load sheds
        self.sheds = []
        if not isinstance(sheds, list):
            sheds = list(sheds)
        for s in sheds:
            if hasattr( s, "getBoxes"):
                self.sheds.append(s)
            else:
                self.sheds.append( loadShed(s) )
                
        # extract boxes (this is all we care about)
        self.boxes = list( np.hstack( [ [b for b in S.getBoxes() if ( ('test' not in b.name.lower()) and ('train' not in b.name.lower())) ] for S in self.sheds ] ) )
        self.boxNames = [b.name for b in self.boxes]
        if vb:
            print("Compiling data from %d samples."%len(self.boxes))
            
        # get unique mineral names
        if phases is None:
            names = set() # init to include minerals that we're "forcing"  
            for b in self.boxes:
                if hasattr( b, y ):
                    for n in b.get(y).get_band_names():
                        if (n not in ignore) and (thesaurus.get(n,n) not in ignore):
                            names.add( thesaurus.get(n,n) )
            self.names = list(names)
        else:
            self.names = list(phases) # easy!
        
        if vb:
            print("Found %d phases: "%len(self.names), end='')
            for n in self.names:
                print("%s "%n, end='')
            print('.')
        
        # build abundance matrices
        self.Y = {}
        self.valid_counts = np.zeros( len(self.names), dtype=int )
        self.averages = {}
        for b in self.boxes:
            y_raw = b.get(y)
            
            if clip > 0: # handle clipping
                mask = (y_raw.data > 0).any(axis=-1)
                if hasattr(b, 'mask'):
                    sx = min(b.mask.data.shape[0], mask.shape[0]) # in case of shape mismatch
                    sy = min(b.mask.data.shape[1], mask.shape[1])
                    mask[:sx,:sy] = mask[:sx,:sy] & ( b.mask.data[:sx,:sy,0] != 0 )

                # apply a binary erosion
                from skimage.morphology import binary_erosion
                mask = binary_erosion(mask, np.ones((clip,clip)) )
                y_raw.data[~mask,:] = np.nan # remove these bits of the mask
            
            self.Y[b] = np.zeros((y_raw.xdim(), y_raw.ydim(), len(self.names) ))
            for i,n in enumerate(y_raw.get_band_names()):
                if (n not in ignore) and (thesaurus.get(n,n) not in ignore):
                    if thesaurus.get(n,n) in self.names:
                        ix = self.names.index( thesaurus.get(n,n) )
                        self.Y[b][:,:,ix] += np.nan_to_num( y_raw.data[:,:,i] )

            # compute averages and count pixels above abundance threshold
            for i,n in enumerate(self.names):
                self.valid_counts[i] += np.sum( self.Y[b][:,:,i] > abundance_thresh[0] )
            mask = (self.Y[b] > 0).any(axis=-1)
            self.averages[b] = np.mean( self.Y[b][mask], axis=0 )

            b.free() # cleanup
            
        # remove phases that do not meet abundance requirements
        if phases is None:
            mask = self.valid_counts >= abundance_thresh[1]
            if vb:
                print("...The following phases do not meet abundance threshold and will be removed:", end='')
                for i,m in enumerate(mask):
                    if not m:
                        print( ' ' + self.names[i], end='' )
            print('\n', end='')
        
            for b in self.boxes:
                self.Y[b] = self.Y[b][..., mask]
                self.averages[b] = self.averages[b][mask]
            self.names = list(np.array(self.names)[mask])
            self.valid_counts = self.valid_counts[mask]
        
        # sort by abundance
        ixx = np.argsort(self.valid_counts)[::-1]
        self.valid_counts = self.valid_counts[ixx]
        for b in self.boxes:
            self.Y[b] = self.Y[b][..., ixx]
            self.averages[b] = self.averages[b][ixx]
        self.names = list(np.array(self.names)[ixx])
        
        # remove phases that don't meet the closure threshold (i.e. no longer sum to 1)
        for k,v in self.Y.items():
            total = np.sum( v, axis=-1 )
            self.Y[k][ total < closure_thresh, : ] = 0 # remove these pixels (by setting to all 0)

        # declared but not yet defined
        self.test = []
        self.train = []

    def plotABM(self, ax=None):
        """
        Plot an abundance matrix for this MLA stack.

        Args:
        - ax = an external matplotlib axes to plot to. If not, a new one will be created.
        """
        # compile abundance matrix for visualisation
        A = np.vstack( list(self.averages.values()) )
        
        if ax is None:
            fig, ax = plt.subplots(1,1,figsize=(40,20))
        else:
            fig = plt.gcf()

        ax.imshow(A.T, vmin=0, vmax=0.3 ) 
        ax.set_yticks(np.arange(len(self.names)), self.names)
        ax.set_xticks( np.arange(len(self.boxes)), [b.name[1:] for b in self.boxes], rotation=90  )
        
        for i in np.arange(len(self.boxes)):
            for j in np.arange(len(self.names)):
                c = A[i,j]
                if self.boxes[i] in self.test:
                    ax.text(i, j, "%1.f%%"%(c*100), va='center', ha='center', color='cyan') # test set
                else:
                    ax.text(i, j, "%1.f%%"%(c*100), va='center', ha='center', color='red') # train set
        return fig, ax

    def getBox( self, name ):
        """
        Get a box from its name.
        """
        if isinstance(name, str):
            assert name in self.boxNames, "Error - a box called %s could not be found."%name
            return self.boxes[ self.boxNames.index( name ) ]
        else:
            return name # if it is already a box...
        
    def defineTestTrainSplit(self, ratio=0.3, test=[], train=[], abundance_thresh=(0.0,0), niter=10000, seed=42, vb=True):
        """
        Define a test train split in one of three ways:

        1. set the desired ratio and find an optimum test / train split (with similar distributions of mineral abundance in each set).
        2. find an optimum split, but keeping some samples fixed in the test and/or train split during the optimisation.
        3. set ratio = None and specify explicitely the test and train names.
        """

        if seed is not None:
            np.random.seed(seed) # for (some) reproducibility
        
        # add prespecified samples
        self.test = [self.getBox(b) for b in test]
        self.train = [self.getBox(b) for b in train]
        if ratio is None:
            # put the rest of the boxes in the train set
            self.train = self.train + [b for b in self.boxes if ((b not in self.train) and (b not in self.test))]
        else: # find optimal test split
            nTest = int(ratio * len(self.boxes))
            nChoice = nTest-len(self.test)
            if vb:
                print("Optimising to find %d test samples." % (nChoice))

            # compute population means and (mean) normalised standard deviations
            y = np.vstack([ self.Y[b].reshape((-1,len(self.names))) for b in self.boxes])
            y = y[ ~(y == 0).all(axis=-1), : ] # drop all zero pixels (background)
            mean = np.mean(y, axis=0)
            nstd = np.std(y / mean, axis=0)
                        
            best_loss = np.inf
            best_split = None
            options = [i for i,b in enumerate(self.boxes) if ((b not in self.test) and (b not in self.train))]
            pbar = range(niter)
            if vb:
                pbar = tqdm(pbar, desc='Optimising split... (loss=inf)', leave=False)
            for i in pbar:
                choice = np.random.choice( options, nChoice, replace=False )

                # define test set
                test_boxes = self.test + [self.boxes[i] for i in choice] 

                # compile test and train Y
                y_test = np.vstack([ self.Y[b].reshape((-1,len(self.names))) for b in test_boxes])
                y_train = np.vstack([ self.Y[b].reshape((-1,len(self.names))) for b in self.boxes if b not in test_boxes])
                y_test = y_test[ ~(y_test == 0).all(axis=-1), : ] # drop all zero pixels (background)
                y_train = y_train[ ~(y_train == 0).all(axis=-1), : ] # drop all zero pixels (background)

                # check if split is valid (abundance_thresh is satisfied on both datasets)
                vtest = (np.sum( y_test >= abundance_thresh[0], axis=0 ) >= abundance_thresh[1]).all()
                vtrain = (np.sum( y_train >= abundance_thresh[0], axis=0 ) >= abundance_thresh[1]).all()
                if (vtest==False) and (vtrain==False): # no possible valid split
                    assert False, "Error: no valid splits as data does not meet the specified abundance threshold (>%d pixels with > %.3f abundance)."%abundance_thresh[::-1]
                if vtest and vtrain: # valid split
                    # compute loss from test and train normalised standard deviations
                    nstd_test = np.std(y_test / mean, axis=0)
                    nstd_train = np.std(y_train / mean, axis=0)
                    loss = np.sum( (nstd_test - nstd_train)**2 )
                    if loss < best_loss:
                        best_split = test_boxes
                        best_loss = loss
                        if vb:
                            pbar.set_description( 'Optimising split... (loss=%.5f)'%loss )     
            if best_split is None:
                print("Error: no valid splits were found as data does not meet the specified abundance threshold (>%d pixels with > %.3f abundance)."%abundance_thresh[::-1])
                return

            self.test = best_split
            self.train = [b for b in self.boxes if b not in self.test]

    def plotTestTrainPopulations(self, figsize=(30,5)):
        # get test and train populations
        y_test = np.vstack([ self.Y[b].reshape((-1,len(self.names))) for b in self.test])
        y_train = np.vstack([ self.Y[b].reshape((-1,len(self.names))) for b in self.train])
        y_test = y_test[ ~(y_test == 0).all(axis=-1), : ] # drop all zero pixels (background)
        y_train = y_train[ ~(y_train == 0).all(axis=-1), : ] # drop all zero pixels (background)
        mean = np.mean( np.vstack([y_test,y_train]), axis=0 )
        
        fig,ax = plt.subplots( 2, len(self.names), sharex='col', sharey='all', figsize=figsize)
        for i,n in enumerate(self.names):
            ax[0,i].set_title(n)
            ax[0,i].hist( y_train[:,i], density=False, color='blue', alpha=0.6, bins=10 )
            ax[1,i].hist( y_test[:,i], density=False, color='green', alpha=0.6, bins=10 )
            ax[0,i].set_yscale('log')
            ax[1,i].set_yscale('log')
        ax[0,0].set_ylabel("Train count")
        ax[1,0].set_ylabel("Test count")
        
        fig.tight_layout()
        return fig,ax

    def _combine( self, images ):
        # rotate images if needed be
        for i in images:
            if i.xdim() > i.ydim():
                i.rot90()

        mxx = np.sum([i.xdim() for i in images])
        mxy = np.max([i.ydim() for i in images])
        out = images[0].copy()
        out.data = np.zeros((mxx,mxy,images[0].band_count()), dtype=images[0].data.dtype)
        labels = np.full((mxx,mxy), -1, dtype=int)

        _x = 0
        centers = []
        for j,i in enumerate(images):
            out.data[_x:(_x+i.xdim()),:i.ydim(),:] = i.data
            labels[_x:(_x+i.xdim()),:i.ydim()] = j
            centers.append( _x+ i.xdim() / 2 )
            _x+=i.xdim()
        out.header['block_centers'] = centers
        return out, labels
    
    def getX(self, x):
        """
        Return a list of HyImages from this stack. 

        Args:
        -x = A list of X variables to use. These must exist within the respective boxes.
        """
        out = []
        for n in x:
            images = [b.get(n) for b in self.boxes]
            img, lab = self._combine(images)
            img.header['block_names'] = [str(b.name)[1:] for b in self.boxes]
            out.append( img )
        return out, lab
    
    def getY(self):
        """
        Return a HyImage containing the y-variables. 
        """
        # get and return images
        images = [hylite.HyImage( self.Y[b] ) for b in self.Y.keys()]
        images[0].set_band_names( self.names )
        img, lab = self._combine(images)
        img.header['block_names'] = [str(b.name)[1:] for b in self.Y.keys()]
        return img, lab
    
    def getTestX(self, x):
        """
        Return a list of HyImages containing the test-set x-variables. 

        Args:
        -x = A list of X variables to use. These must exist within the respective boxes.
        """
        assert len(self.test) > 0, "Error - test set is not defined. See defineTestTrainSplit."
        out = []
        for n in x:
            images = [b.get(n) for b in self.test]
            img, lab = self._combine(images)
            img.header['block_names'] = [str(b.name)[1:] for b in self.test]
            out.append( img )
        return out, lab
        
    def getTestY(self):
        """
        Return a HyImage containing the test-set y-variables. 
        """
        assert len(self.test) > 0, "Error - test set is not defined. See defineTestTrainSplit."

        # get and return images
        images = [hylite.HyImage( self.Y[b] ) for b in self.test]
        images[0].set_band_names( self.names )
        img, lab = self._combine(images)
        img.header['block_names'] = [str(b.name)[1:] for b in self.test]
        return img, lab
    
    def getTrainX(self, x):
        """
        Return a list of HyImages containing the test-set x-variables. 
        
        Args:
        -x = A list of X variables to use. These must exist within the respective boxes.
        """
        assert len(self.train) > 0, "Error - train set is not defined. See defineTestTrainSplit."

        assert len(self.test) > 0, "Error - test set is not defined. See defineTestTrainSplit."
        out = []
        for n in x:
            images = [b.get(n) for b in self.train]
            img, lab = self._combine(images)
            img.header['block_names'] = [str(b.name)[1:] for b in self.train]
            out.append( img )
        return out, lab
        
    def getTrainY(self):
        """
        Return a HyImage containing the test-set y-variables. 
        """
        assert len(self.train) > 0, "Error - train set is not defined. See defineTestTrainSplit."

        # get and return images
        images = [hylite.HyImage( self.Y[b] ) for b in self.train]
        images[0].set_band_names( self.names )
        img, lab = self._combine(images)
        img.header['block_names'] = [str(b.name)[1:] for b in self.train]
        return img, lab

    def _buildStack( self, X, Y, x, drop0=True, dtl=1e-3, close=True,
                    mask=None, lab=None, samples=None, test=None, train=None ):
        """
        Build a Stack instance from some subset of images and transfer 
        labels and test or train subset information.
        """
        from hklearn import Stack
        stack = Stack( names=x, data=X )
        
        # mask
        if mask is not None:
            stack.mask( mask.data[...,0] == 0 )            
        if drop0: # remove areas that are all 0 in the y-variable
            stack.mask( (Y.data == 0).all(axis=-1) )
                
        # transform and set Y variable
        if dtl is not None:
            Y.data = np.clip( Y.data, dtl, np.inf )
        if close:
            from hklearn.transforms import closure
            Y.data = closure( Y.data )
        stack.set_y( Y, target_names=self.names )

        # add subsets for each sample group
        stack.samples = samples
        if samples is not None:
            for i,n in enumerate(samples):
                mask = (lab == i)
                mask = mask[ stack.valid ] # reshape to 2D representation
                stack.subsets[n] = mask

        # define test and train splits
        if test is not None:
            t = np.sum([stack.subsets[b.name[1:]] for b in test], axis=0) > 0
            stack.set_test_set(t)
        if train is not None:
            t = np.sum([stack.subsets[b.name[1:]] for b in train], axis=0) > 0
            stack.set_test_set(~t)
        return stack  

    def getTestStack(self, x, drop0 = True, dtl=1e-3, close=True):
        """
        Get a `hklearn.Stack` instance for performing ML tasks using the test samples.

        Args:
            - x = A list of X variables to use. These must exist within the respective boxes.
            - drop0 = True if y variables that are all 0 (typically background) should be masked. Default is True.
            - dtl = Detection limit to apply. Abundance values of 0 will be replaced with this. Set as None to disable.
            - close = If True, a closure will be applied to ensure that abundance estimates sum to 1. Default is True.
        """
        assert len(self.test) > 0, "Error - train set is not defined. See defineTestTrainSplit."
        Y, lab = self.getTestY()
        X, lab = self.getTestX(x)
        try: mask,_ = self.getTestX(['mask']) # try building mask
        except: mask = [None]
        samples = [str(b.name)[1:] for b in self.test]
        return self._buildStack(X,Y,x,drop0,dtl,close,mask[0],lab,samples,self.test,None)
    
    def getTrainStack(self, x, drop0 = True, dtl=1e-3, close=True):
        """
        Get a `hklearn.Stack` instance for performing ML tasks using the train samples.

        Args:
            - x = A list of X variables to use. These must exist within the respective boxes.
            - drop0 = True if y variables that are all 0 (typically background) should be masked. Default is True.
            - dtl = Detection limit to apply. Abundance values of 0 will be replaced with this. Set as None to disable.
            - close = If True, a closure will be applied to ensure that abundance estimates sum to 1. Default is True.
        """
        assert len(self.train) > 0, "Error - train set is not defined. See defineTestTrainSplit."
        Y, lab = self.getTrainY()
        X, lab = self.getTrainX(x)
        try: mask,_ = self.getTrainX(['mask']) # try building mask
        except: mask = [None]
        samples = [str(b.name)[1:] for b in self.train]
        return self._buildStack(X,Y,x,drop0,dtl,close,mask[0],lab,samples,None,self.train) 
    
    def getStack(self,  x, drop0 = True, dtl=1e-3, close=True):
        """
        Get a `hklearn.Stack` instance for performing ML tasks. This will contain both the
        test and train subsets (which will be defined within the `hklearn.Stack` class).

        Args:
            - x = A list of X variables to use. These must exist within the respective boxes.
            - drop0 = True if y variables that are all 0 (typically background) should be masked. Default is True.
            - dtl = Detection limit to apply. Abundance values of 0 will be replaced with this. Set as None to disable.
            - close = If True, a closure will be applied to ensure that abundance estimates sum to 1. Default is True.
        """
        
        Y, lab = self.getY()
        X, lab = self.getX(x)
        try: mask, _ = self.getX(['mask']) # try building mask
        except: mask = [None]
        samples = [str(b.name)[1:] for b in self.boxes]
        return self._buildStack(X,Y,x,drop0,dtl,close,mask[0],lab,samples,self.test,self.train) 
    
def plotStack( I, figsize=(15,20), legend_width=1):
    """"
    Utility function for plotting images of test or train data generated by an MLAStack. The passed image (I) should
    be generated with `getY(...)`, `getTestY(...)` or `getTrainY(...)`.
    """
    minerals = I.get_band_names()
    blocks = I.header.get_list('block_names')
    centers = I.header.get_list('block_centers')
    fig,ax = plt.subplots(len(minerals), 2, figsize=figsize, gridspec_kw={'width_ratios':[30,legend_width]})
    mask = (I.data[...,:] > 0).any(axis=-1)
    I = I.copy() # don't edit my data!
    I.data[~mask, :] = np.nan # nan background
    I.data = I.data * 100 # convert to percentage
    for i,n in enumerate(minerals):
        vmx = np.nanpercentile( I.data[mask,i], 95 )
        I.quick_plot(n, vmin=0.0, vmax=vmx, tscale=True, ax=ax[i,0])
        ax[i,0].set_ylabel(n)
        fig.colorbar(ax[i,0].cbar, cax=ax[i,1], orientation='vertical', shrink=0.6)
    ax[-1,0].set_xticks( centers, labels=blocks, rotation=90 )
    fig.tight_layout()
    return fig,ax

def get_accuracy( model, X=None, y=None, subset='test', dtl=0.05, target_names=None ):
    """
    Return the R2 score and confusion matrix for minerlaogy predictions made by a specific model or model set.

    Parameters
    ----------
    model : ModelSet or Estimator
        Some estimator implementing a `predict(...)` function. If a ModelSet is passed then the accuracy will be evaluated
        for each model in the set.
    X : array-like of shape (n_samples, n_features)
        The input data. Can be None if model is a ModelSet with a bound stack (recommended).
    y : array-like of shape (n_samples,)
        The target values. Can be None if model is a ModelSet with a bound stack (recommended).
    subset : str 
        The name of the subset to draw X and y from if model is a ModelSet instance.
    dtl : float
        The detection limit used when computing phase presence or absence, and selecting which data points
        to include in the r2 score calculation (as this is only calculated for pixels where the phase is
        indicated to be present).
    target_names : list
        List of names associated with the output targets of the regression model, or None to use arbitrary names.
    Returns
    -------
    The R2 score and optionally matplotlib crossplot figure.
    """
    from hklearn import ModelSet
    if isinstance(model, ModelSet): # apply on each model in set
        out = {}
        for k,m in model.models.items():
            
            X = model.stack.X(subset=subset, transform=m.xtransform)
            y = model.stack.y(subset=subset)
            out[k] = get_accuracy(m, X, y, dtl=dtl, target_names=target_names )
        return out
    
    assert X is not None, "Please define X and y or pass a ModelSet instance"
    
    # generate predictions
    y_pred = model.predict(X)

    # feature names
    if target_names is None:
        target_names = ["Output %d"%(i+1) for i in range(y_pred.shape[-1])]

    output = {}
    for i,m in enumerate(target_names):
        _y = y[:,i] # get true y
        mask = _y > dtl # only compute r2 score for pixels where phase is actually present
        _y_pred = y_pred[:,i] # get predicted y
        mask = mask & (_y_pred > dtl) # only consider true positives

        # Compute R2 score
        if np.sum(mask) > 3:
            r2 =  r2_score(_y[mask], _y_pred[mask])
        else:
            r2 = 0

        # Compute confusion matrix
        yt = (_y > dtl).astype(int).squeeze()
        yp = (_y_pred > dtl).astype(int).squeeze()
        cm = confusion_matrix(yt, yp).astype(float) / len(yt)

        # prepare output
        out = dict( r2_score = r2, confusion_matrix = cm )
        
        output[target_names[i]] = out
    
    # Compute "most abundant" confusion matrix
    yt = np.argmax(y, axis=-1)
    yp = np.argmax(y_pred, axis=-1)
    output = {'phases':output, # per-phase info
              'dominant_matrix': confusion_matrix(yt, yp, labels=np.arange(0,len(target_names))).astype(float) / len(yt)} # dominant phase confusion matrix 
    return output

def spider_plot( acc, ax=None, fill='green', cmap='tab10', mmask=None ):
    # get sort order
    r2 = []
    for i, (m, A) in enumerate(acc.items()):
        r2.append( [v['r2_score'] for k,v in A['phases'].items()])
    r2_max = np.max( np.array(r2), axis=0 )
    minerals = np.array( list( A['phases'].keys() ) )
    if mmask is None:
        mmask = np.full( len(minerals), True )
    ixx = np.argsort(r2_max[mmask])[::-1]
    minerals = minerals[mmask][ixx]
    
    if ax is None:
        fig,ax = plt.subplots(1,3,figsize=(30,10))
    else:
        fig = plt.gcf()
        assert len(ax) >= 0, "At least two axes must be provided."
    
    ax[0].set_title("a. Most abundant phase (sensitivity and recall)", loc='left')
    ax[1].set_title("b. Phase occurance (sensitivity and recall)", loc='left')
    ax[2].set_title("c. Regression accuracy", loc='left')
    ax[2].set_ylabel("R2 score")
    for a in [ax[0], ax[1]]:
        a.axhline(0,color='k')
        a.set_ylim(-1,1)
        a.set_yticklabels([round(abs(l),1) for l in a.get_yticks()])
        # a.axhspan(-1,0,color='lightgray', alpha=0.4)
        a.set_ylabel("True negative rate || True positive rate")
    ax[2].set_ylim(0,1)
    
    if 'r2_score' in acc:
        acc = {'' : acc } # wrap in an external dictionary

    cm = plt.get_cmap(cmap)
    for i, (m, A) in enumerate(acc.items()):
        
        # get color
        c = cm((i%cm.N) / cm.N )
        _x = np.arange(len( minerals ) )
        for a in ax:
            a.set_xticks( _x, minerals, rotation=90 )
        
        # get true and false positive rates (most abundant phase)
        D = A['dominant_matrix'][mmask,:][:,mmask] # slice to get correct minerals
        tp = np.array([D[j,j] for j in ixx])
        fp = np.array([ np.sum(D[:,j]) for j in ixx])-tp
        fn = np.array([ np.sum(D[j,:]) for j in ixx])-tp
        
        tn = np.sum(A['dominant_matrix']) - (tp + fp + fn)
        positive_rate = tp / (tp + fn)
        negative_rate = -tn / (tn + fp) 
        for r in [positive_rate, negative_rate]:
            xx = np.hstack([[n-0.5,n,n+0.5] for n in _x])
            yy = np.nan_to_num( np.hstack([[n,n,n] for n in r]) )
            ax[0].fill( [-0.5]+list(xx)+[np.max(xx)], [0]+list(yy)+[0], color=fill, alpha=0.04, zorder=-10 )
            #ax[0].plot( xx, yy, label=m, lw=2.2, color=c, alpha=0.75 )
            for __x,_r in zip(_x,r):
                ax[0].plot( [__x-0.5,__x,__x+0.5], [_r,_r,_r], lw=2.2, color=c, alpha=1.0, zorder=abs(_r) )
                ax[0].scatter( __x, _r, s=50, marker='s', color=c, zorder=100*abs(_r)+1 )
        
        # get true and false positive rates (present vs absent)
        positive_rate = []
        negative_rate = []
        r2score = []
        for k in minerals:
            v = A['phases'][k]
            if v['confusion_matrix'].shape[-1] > 1:
                tn, fp, fn, tp = v['confusion_matrix'].ravel()
                positive_rate.append( tp / (tp + fn) )
                negative_rate.append( -tn / (tn + fp) )
            else:
                positive_rate.append(0)
                negative_rate.append(0)
            r2score.append( v['r2_score'] )
            
        for r in [positive_rate, negative_rate]:
            xx = np.hstack([[n-0.5,n,n+0.5] for n in _x])
            yy = np.nan_to_num( np.hstack([[n,n,n] for n in r]) )
            for __x,_r in zip(_x,r):
                ax[1].plot( [__x-0.5,__x,__x+0.5], [_r,_r,_r], lw=2.2, color=c, alpha=1.0, zorder=abs(_r) )
                ax[1].scatter( __x, _r, s=50, marker='s', color=c, zorder=100*abs(_r)+1 )
            ax[1].fill( [-0.5]+list(xx)+[np.max(xx)], [0]+list(yy)+[0], color=fill, alpha=0.04, zorder=-10 )
            #ax[1].plot( xx, yy, label=m, lw=2.2, color=c, alpha=0.75 )
        
        xx = np.hstack([[n-0.5,n,n+0.5] for n in _x])
        yy = np.nan_to_num( np.hstack([[n,n,n] for n in r2score ]) )
        for __x,_r in zip(_x,r2score):
            ax[2].plot( [__x-0.5,__x,__x+0.5], [_r,_r,_r], lw=2.2, color=c, alpha=1.0, zorder=_r )
            ax[2].scatter(__x, max(_r,0), s=50, marker='s', color=c, zorder=100*_r+1 )
        ax[2].fill( [-0.5]+list(xx)+[np.max(xx)], [0]+list(np.clip(yy,0,1))+[0], color=fill, alpha=0.04, zorder=-10 )
        
        for a in ax: # plots for legend
            a.plot( np.nan, np.nan, label=m, lw=4, color=c, alpha=0.75 ) # for the legend
            
    for a in ax:
        a.grid()

    return fig,ax

