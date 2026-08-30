import pytest
import numpy as np
import hylite
from hylite.reference import genImage
import os
import shutil

# Define a pytest fixture for setup and teardown
@pytest.fixture
def shed(tmpdir):
    """
    Setup and teardown for a test Shed object.
    """
    # Create a HyCore shed object
    try:
        from hycore import Shed
    except:
        assert False, "Please install hycore to run tests: https://github.com/samthiele/hycore"

    # generate some source data
    hylite.band_select_threshold = 100.
    swir, abundance = genImage(wav=np.linspace(2100,2400,55), seed=42)
    lwir, abundance = genImage(wav=np.linspace(6000,12000,50),
                                A = {'f': [6500.0, 7500.0], 'a': 1.0, 'd':[0.5,0.5], 'w':[10000.,1000.], 'nrand': 2, 'slope':-0.3},
                                B = {'f': [8000.0, 10000.0], 'a': 0.6, 'd':[0.5,0.5], 'w':[1000.,5900.], 'nrand': 3, 'slope':-0.2},
                                C = {'f': [10000.0, 11000.0], 'a': 0.2, 'd':[0.5,0.5], 'w':[10000.,1000.], 'nrand': 2,'slope':-0.05}, 
                                seed=42) 
    lwir.data = np.max(lwir.data) - lwir.data

    # put in a shed structure to similulate MLA upscaling workflow
    S = Shed('test', tmpdir)

    # generate samples
    np.random.seed(42)
    dims = (50,25)
    nblock = 5
    nnan = 100
    for i in range(nblock):
        _x = int(np.random.uniform(low=0,high=lwir.xdim()-dims[0]-1))
        _y = int(np.random.uniform(low=0,high=lwir.ydim()-dims[1]-1))
        for s,image in zip(['SWIR','LWIR','y'],[swir,lwir, abundance]):
            # subset the data
            ss = image.copy()
            ss.data = image.data[_x:(_x+dims[0] ),_y:(_y+dims[0]),:]

            # add some random nans
            ss.data[np.random.randint(0, ss.xdim(), size=100),
                    np.random.randint(0, ss.ydim(), size=100),
                    np.random.choice(3)] = np.nan # only nan one band to be extra hard
                
            S.addHSI(s,"Blocks","Sample%d"%(i+1),ss)
            
            # add an additional mask (uint8 — ENVI has no native bool)
            mask = hylite.HyImage( np.full( (ss.xdim(), ss.ydim(), 1), True, dtype=np.uint8 ) )
            mask.data[0:10,0:10,:] = False
            mask.data[np.random.randint(0, ss.xdim(), size=100),
                        np.random.randint(0, ss.ydim(), size=100),
                        :] = False
            S.addHSI('mask','Blocks',"Sample%d"%(i+1),mask)
 
    S.save()
    
    print("\n[SETUP] Test data initialized")
    yield S  # Provide the resource to the test functions

    # Teardown: Clean up the resource
    if os.path.exists(S.getDirectory()):
        shutil.rmtree(S.getDirectory())

    #print("[TEARDOWN] Test data cleaned up")

def test_MLAStack(shed):
    """
    Test utility class for ingesting automated mineralogy data. 
    """
    # check shed was created properly
    b = shed.getBoxes()[0]
    assert hasattr( b, 'y' )
    assert hasattr( b, 'LWIR' )
    assert hasattr( b, 'SWIR' )

    # build mla stack
    from hklearn.utils.mineralogy import MLAStack
    stack = MLAStack( [shed], y='y' )
    assert len(stack.valid_counts) > 0
    assert ( stack.valid_counts > 0 ).all()
    assert 'mineral' in stack.names[0]
    # stack.plotABM() # just run this

    stack.defineTestTrainSplit(niter=100)
    assert len(stack.test) == 1
    assert len(stack.train) > 1

    # stack.plotTestTrainPopulations() # just run this
    # get separate test and train stacks
    test = stack.getTestStack(['SWIR','LWIR'])
    assert test.nsamples > 0

    train = stack.getTrainStack(['SWIR','LWIR'])
    assert train.nsamples > 0

    # get combined stack with test and train splits
    combi = stack.getStack(['SWIR','LWIR'])
    assert combi.X().shape[-1] == test.X().shape[-1]
    assert combi.y().shape[-1] == test.y().shape[-1]
    assert combi.X().shape[0] == test.X().shape[0] + train.X().shape[0]
    assert combi.X(subset='test').shape[0] == test.X().shape[0]
    assert combi.X(subset='train').shape[0] == train.X().shape[0]
    assert combi.X(subset='Sample2').shape[0] == train.X(subset='Sample2').shape[0]
    assert combi.X(subset='Sample4').shape[0] == train.X(subset='Sample4').shape[0]
    assert combi.X(subset='Sample1').shape[0] == test.X(subset='Sample1').shape[0]