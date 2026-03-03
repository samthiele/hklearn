import numpy as np
import hylite
from hylite.reference import genImage
from hklearn.stack import Stack

# Define a pytest fixture for setup and teardown
def genStack(classification=False, dtype='hylite.HyImage'):
    """
    Create a Stack object for test purposes. This contains two 
    hyperspectral sensors ("SWIR" and "LWIR") and three latent
    features ("y") who's abundances determine the spectral information.

    :param classification: True if the target (y) variable should be converted to a classification.
    :param dtype: Underlying data type in stack. Options are `"hylite.HyImage", "hylite.HyCloud", "hylite.HyLibrary"`.
    """
    
    # generate some source data
    hylite.band_select_threshold = 100.
    swir, abundance = genImage(wav=np.linspace(2100,2400,55), seed=42)
    lwir, abundance = genImage(wav=np.linspace(6000,12000,50),
                                A = {'f': [6500.0, 7500.0], 'a': 1.0, 'd':[0.5,0.5], 'w':[10000.,1000.], 'nrand': 2, 'slope':-0.3},
                                B = {'f': [8000.0, 10000.0], 'a': 0.6, 'd':[0.5,0.5], 'w':[1000.,5900.], 'nrand': 3, 'slope':-0.2},
                                C = {'f': [10000.0, 11000.0], 'a': 0.2, 'd':[0.5,0.5], 'w':[10000.,1000.], 'nrand': 2,'slope':-0.05}, 
                                seed=42) 
    lwir.data = np.max(lwir.data) - lwir.data

    # take a random subset
    np.random.seed(42)
    dims = (50,25)
    _x = int(np.random.uniform(low=0,high=lwir.xdim()-dims[0]-1))
    _y = int(np.random.uniform(low=0,high=lwir.ydim()-dims[1]-1))
    out = {}
    n = ['SWIR','LWIR']
    for s,image in zip(n+['y'],[swir,lwir, abundance]):
        # subset the data
        ss = image.copy()
        ss.data = image.data[_x:(_x+dims[0] ),_y:(_y+dims[0]),:]

        # add some random nans
        ss.data[np.random.randint(0, ss.xdim(), size=100),
                np.random.randint(0, ss.ydim(), size=100),
                np.random.choice(3)] = np.nan # only nan one band to be extra hard
        
        # convert to different data types as needed
        if ss.has_band_names():
            bnames = ss.get_band_names() # preserve these
        else:
            bnames = None
        if 'hylibrary' in dtype.lower():
            names = ["s%d"%i for i in range(ss.X().shape[0])]
            ss = hylite.HyLibrary( ss.X(), lab=names, wav=ss.get_wavelengths() )
        elif 'hycloud' in dtype.lower():
            xyz = np.random.rand(ss.X().shape[0], 3)
            ss = hylite.HyCloud( xyz, bands=ss.X(), wavelengths=ss.get_wavelengths())
        ss.set_band_names(bnames)

        out[s] = ss

    n = ['SWIR','LWIR']
    S = Stack(n,data=[out[k] for k in n if k!='y'], 
              y=out['y'], target_names=out['y'].get_band_names())

    # convert y data in stack to a classification problem
    if classification: 
        cls = S['y'].copy()
        cls.data = np.argmax(cls.data, axis=-1)[...,None]
        assert len(np.unique(cls.data)) == 3 # check we have multiple classes
        S.set_y( cls )

    return S  # Provide the resource to the test functions    