import pytest
import numpy as np
import hylite
import os
from hklearn.utils import genStack

# Define a pytest fixture for setup and teardown
@pytest.fixture
def stack():
    """
    Setup and teardown for a test Stack object.
    """
    S = genStack()
    yield S  # Provide the resource to the test functions

    # Teardown: Clean up the resource
    # (nothing to do here at this point)

# Test function using the resource fixture
def test_basic(stack, tmpdir):
    """
    Test the sum of numbers in the resource.
    """
    from hklearn.stack import Stack

    # get attributes from stack
    S = stack # shorthand
    swir = stack['SWIR']
    lwir = stack['LWIR']
    y = stack['y'] 

    # run these to check they don't break or break anything
    S.set_sensor('SWIR', swir)
    S.set_y(y, target_names=y.get_band_names())
    S.print()

    # check X() and y() have the correct shapes and are all finite
    assert len(S.X()) > 0 # X() must have some valid data
    assert len(S.X()) == len(S.y()) # y() must have the same number of samples
    assert S.X('SWIR').shape[1] == swir.band_count() # band counts should match HSI data
    assert S.X('LWIR').shape[1] == lwir.band_count() # band counts should match HSI data
    assert S.y().shape[1] == y.band_count() # target variable should match the target dataset
    assert S.y(y.get_band_names()[0]).shape[1] == 1 # check we can directly get target variable
    assert np.isfinite(S.y()).all() # all nans should have been removed
    assert np.isfinite(S.X()).all() # all nans should have been removed
    assert len(S.get_wavelengths()) == S.X().shape[-1] # check get_wavelength function
    assert len(S.get_wavelengths('SWIR')) == swir.band_count() # check get_wavelength function

    # test masking
    nv = S.nsamples
    mask = np.full( swir.data.shape[:-1], False )
    mask[:10] = True
    S.mask(mask)
    assert S.nsamples != nv
    
    # test reshaping
    for i in range(len(y.data.shape)):
        assert S.reshape(S.y()).shape[i] == y.data.shape[i]
        assert S.reshape(S.X('SWIR')).shape[i] == swir.data.shape[i]

    # test hull correction preprocessing on stack
    S = S.hc(ranges={'SWIR':(2,-2),'LWIR':(2,-2)}, 
             hull={'SWIR':'upper','LWIR':'lower'})
    assert S.X('SWIR').shape[1] != swir.band_count() # band counts should now be different
    assert S.X('LWIR').shape[1] != lwir.band_count() # band counts should now be different
    assert len(S.preprocessing) == 1 # operation should have been appended to preprocessing
    
    # test other preprocessing methods
    for m in ['log','inv','norm','subset','smooth']:
        f = S.__getattribute__(m)
        S2 = f() # run using default settings
        assert len(S2.preprocessing) == 2 # operation should have been appended to preprocessing
    S = S.inv() # invert spectra for next steps

    # test transforms
    S.pca()
    assert 'SWIR' in S.transforms # check transforms have been added
    assert 'LWIR' in S.transforms # check transforms have been added
    assert 'y' not in S.transforms # except for y-variable
    assert S.X(transform=True).shape[-1] < S.X(transform=False).shape[-1] # check PCA has reduced dimensionality

    # add a standard sklearn transform for the y variable
    from sklearn import preprocessing
    scaler = preprocessing.StandardScaler().fit(S.y())
    S.add_transform('y', scaler)
    assert np.min(S.y(transform=False)) >= 0 # just to be sure
    assert np.min(S.y(transform=True)) <= 0 # should now be negative
    
    # test save and load
    path = os.path.join(tmpdir,'test.stack')
    S.save(path)
    S2 = Stack.load(path)
    assert (S.X(transform=False) == S2.X(transform=False)).all()
    assert (S.X(transform=True) == S2.X(transform=True)).all()
    assert (S.y(transform=False) == S2.y(transform=False)).all()
    assert (S.X(transform=True) == S2.X(transform=True)).all()

def test_stackGroups(stack):
    # test hdbscan grouping
    S=stack # shorthand
    S.group_with_hdbscan(ndim=3, x=True, y=True, xtransform=True, ytransform=True)
    assert len(np.unique(S._groups) ) > 0
    assert (S.groups() == S._groups).all()

    # get groups and weights
    # and check that they result in a balanced weighting
    w = S.weights()
    ucls = np.unique( S._groups[S._groups > 0 ] )
    c = np.zeros_like(ucls, dtype=float)
    for g,_w in zip(S.groups(),w):
        c[ np.argwhere(ucls == g) ] += _w
    assert np.sum( np.sum(np.diff(c)) ) < 1e-6

    # test binning-based groups
    nbins = 5
    counts, bins = S.group_with_binning( S.y()[:,1], nbins=nbins )
    assert np.max(S.groups()) == nbins-1 # max group ID should now be 4 as groups are 0,1,2,3,4
    
    # test stratified sampling
    sample = S.stratified_sample( 1 ) # get one sample from each group
    assert np.sum(sample) == nbins

    validation_set = S.stratified_sample( 2 ) # sample validation points
    assert np.sum(validation_set) == nbins*2 # check this is a valid split

    minibatch = S.stratified_sample( 1, exclude=validation_set )
    assert np.sum(minibatch) == nbins # check this is a valid split

    assert not (minibatch & validation_set).any() # should be no samples that are in both the minibatch and the validation set
    assert (np.histogram( S.y()[minibatch, 1], bins=bins )[0] == 1).all() # check there is indeed one sample per bin!

    # define test, train and validation sets
    S.set_validation_set( validation_set )
    S.set_test_set( S.stratified_sample( 1, exclude=validation_set ) )
    assert 'test' in S.subsets
    assert 'validation' in S.subsets
    assert 'train' in S.subsets
    assert (~(S.subsets['test'] & S.subsets['train'] & S.subsets['validation'])).all() # no overlap allowed
    assert (S.subsets['test'] + S.subsets['train'] + S.subsets['validation']).all() # all samples included

    # k-fold sampling
    for n in [2,3,5]:
        for g in [False,True]:
            for s in ['all', 'train']:
                S.set_folds(k=n,subset=s,use_groups=g)
                folds = [S.subsets['fold_%d'%(k)] for k in range(n)]
                assert len(folds)==n # ensure we have the right number of folds
                c = np.sum( S.subsets.get(s, np.full(S.y().shape[0],True) ) )
                assert np.sum(folds) == np.sum( S.subsets.get(s, np.full(S.y().shape[0],True) ) ) # ensure all data are included

def test_resampling(stack):
    """ Test resampling transform """
    wav = {}
    for k in stack.get_sensors():
        # downsample, shift wavelengths somewhat and subset also
        w = stack[k].get_wavelengths()[0:-1] - 20.
        wav[k] = w[::2]
    
    stack2 = stack.resample(wav)
    assert len(stack2.get_wavelengths()) == int( len(stack.get_wavelengths() ) / 2 )
    for k in wav.keys():
        assert (stack2.get_wavelengths(k) == wav[k]).all()

    # resample only the fenix
    wav = {'SWIR':stack.get_wavelengths('SWIR')[::3]}
    stack3 = stack.resample(wav)
    assert len(stack3.get_wavelengths()) != int( len(stack.get_wavelengths() ) / 2 )
    assert (stack3.get_wavelengths('SWIR') == wav['SWIR']).all()
    assert (stack3.get_wavelengths('LWIR') == stack.get_wavelengths('LWIR')).all()

def test_dtypes( stack, tmpdir ):
    """
    Run all stack test functions using a stack made of HyLibraries or HyClouds rather than HyImages.
    """
    for dtype in ['HyLibrary', 'HyCloud']: # , 'HyCloud'
        S = genStack(classification=False, dtype=dtype)
        test_basic(S, tmpdir)
        test_stackGroups(S)
        test_resampling(S)

def testNoY( stack ):
    from hklearn import Stack
    stack2 = Stack(['SWIR','LWIR'],[ stack['SWIR'], stack['LWIR'] ], y = None) # check we can still construct a stack with no specified target variable(s)
    assert stack2.nsamples > 0 # must have some valid samples

