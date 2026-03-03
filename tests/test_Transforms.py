import pytest
import numpy as np
from hklearn.utils import genStack
@pytest.fixture
def stack():
    """
    Setup and teardown for a test Stack object for regression.
    """
    S = genStack(classification=False)
    yield S  # Provide the resource to the test functions

def test_closure():
    from hklearn.transforms import closure

    # test function
    X = np.random.rand(10, 4)
    X = closure(X)
    assert np.max(
        np.abs(1. - np.sum(X, axis=-1))) < 1e-6, "Error - closure operation fails as results do not sum to 1."

    # test Transformer
    from hklearn.transforms import Closure
    scaler = Closure()
    for X in [np.random.rand(10, 4), np.random.rand(10, 10, 4)]:  # test different shapes of X
        X = closure(X)
        X2 = scaler.inverse_transform( scaler.transform(X) )
        assert np.max(np.abs(X - X2)) < 1e-2

def test_ALR():
    from hklearn.transforms import closure, ALR, iALR
    for X in [np.random.rand(10, 4), np.random.rand(10, 10, 4)]:  # test different shapes of X
        X = closure(X)
        for i in range(X.shape[-1]):
            X2 = iALR(ALR(X, base=i), base=i)
            X3 = iALR(ALR(X, base=-i), base=-i)
            assert np.max(np.abs(X - X2)) < 2e-2, "Error - iALR( ALR(X) ) != X with base %d" % i
            assert np.max(np.abs(X - X3)) < 2e-2, "Error - iALR( ALR(X) ) != X with base %d" % (-i)

def test_CLR():
    from hklearn.transforms import closure, CLR, iCLR
    for X in [np.random.rand(10, 4), np.random.rand(10, 10, 4)]:  # test different shapes of X
        X = closure(X)
        X2 = iCLR(CLR(X))
        assert np.max(np.abs(X - X2)) < 1e-2, "Error - iCLR( CLR(X) ) != X"

def test_boxcox():
    from hklearn.transforms import closure, BoxCoxScaler

    # test scaler on univariate data
    T = BoxCoxScaler(close=False)
    X = np.random.rand(10)
    T.fit(X)
    Xt = T.transform(X)
    X2 = T.inverse_transform(Xt)
    assert np.max(np.abs(X - X2)) < 1e-2, "Error - BoxCoxScaler does not invert properly on univariate data"

    # test scaler on compositional data
    for X in [np.random.rand(10, 4), np.random.rand(10, 10, 4)]:  # test different shapes of X
        X = closure(X)
        T = BoxCoxScaler()
        T.fit(X)
        Xt = T.transform(X)
        X2 = T.inverse_transform(Xt)
        assert np.max(np.abs(X - X2)) < 1e-2, "Error - BoxCoxScaler does not invert properly"

def test_LogRatioScaler():
    from hklearn.transforms import LogRatioScaler, closure
    scaler = LogRatioScaler(base=0)
    for X in [np.random.rand(10, 4), np.random.rand(10, 10, 4)]:  # test different shapes of X
        X2 = scaler.inverse_transform( scaler.transform(X) )
        assert np.max(np.abs(closure(X) - X2)) < 1e-2, "Error - scaler additive LogRatioScaler failed"

    # also test on a real image
    from hylite.reference import genImage
    img,A = genImage()
    X2 = scaler.inverse_transform( scaler.transform(A.data) )
    assert np.max(np.abs(closure(A.data) - X2)) < 1e-2, "Error - scaler additive LogRatioScaler failed on real(ish) data."

    # also test centred log ratio scaling
    scaler = LogRatioScaler(base=None)
    for X in [np.random.rand(10, 4), np.random.rand(10, 10, 4)]:  # test different shapes of X
        X = closure(X) # make sure data is actually closed... (sums to 1)
        X2 = scaler.inverse_transform( scaler.transform(X) )
        assert np.max(np.abs(closure(X) - X2)) < 1e-2, "Error - scaler centred LogRatioScaler failed"

    # also test on a real image
    X2 = scaler.inverse_transform( scaler.transform(A.data) )
    assert np.max(np.abs(closure(A.data) - X2)) < 1e-2, "Error - scaler centred LogRatioScaler failed on real(ish) data."

def test_LMA():
    from hklearn.transforms import LMT, closure

    # generate test dataset
    np.random.seed(42)
    E = np.random.rand(4, 10) # 4- endmembers with 10 spectral bands
    E += np.min(E)
    E /= np.max(E) # ensure 0 - 1 range
    A = closure( np.random.rand(20,20,4) ) # spectra abundances
    Sflat = np.dot( np.reshape(A, (-1, 4)), E )
    S = np.reshape( Sflat, (20, 20, 10) )

    # test fitting, transformation and inverse transformation
    for endmember_method in ['non-negative', 'fully-constrained']:
        for unmix_method in ['non-negative', 'fully-constrained']:
            T = LMT(unmix_method=unmix_method, endmember_method=endmember_method)
            T.fit( Sflat, np.reshape(A, (-1, 4) ) )
            for _S in [Sflat, S]: # try transforming and back-transforming different shapes
                Tt = T.transform( _S )
                assert Tt.shape[-1] == 4
                Ti = T.inverse_transform( Tt )
                assert Ti.shape[-1] == 10

                delta = np.abs(_S - Ti) # N.B. this assumes perfect reconstruction, due to synthetic data
                assert np.max(delta) < 1e-3

def test_mask_minor():
    from hklearn.transforms import mask_minor
    X = np.array([[0.1, 0.6, 0.3], [0.05, 0.7, 0.25], [0.15, 0.65, 0.2]])
    assert np.sum(mask_minor(X, athresh=0.15, cthresh=2)) == 2
    assert np.sum(mask_minor(X, athresh=0.1, cthresh=2)) == 3
    assert np.sum(mask_minor(X, athresh=0.15, cthresh=1)) == 3

def test_absorptions(stack):
    from hklearn.transforms import AbsorptionFeature
    T = AbsorptionFeature({'F2200':dict(minw=2100., maxw=2200., method='poly', minima=True),
                           'F11200':dict(minw=11000., maxw=11500., method='poly', minima=False)}, 
                           stack.get_wavelengths(),
                           depth=True, position=False, width=False, asymmetry=False)
    f,n = T.transform(stack.X(), names=True)
    assert f.shape[-1] == 2
    assert np.isfinite(f).all()
    assert np.mean(f) > 0.05 # can't be all zeros!
    assert np.mean(f) < 1 # if positions creep in we get very large means!
    assert 'F2200' in n[0]
    assert 'depth' in n[0]
    assert 'F11200' in n[1]
    assert 'depth' in n[1]

    # check names aren't returned when not wanted
    f = T.transform(stack.X(), names=False)
    assert isinstance(f, np.ndarray) 

    # check it still runs when different wavelengths are provided
    T = AbsorptionFeature({'F2200':dict(minw=2100., maxw=2200., method='poly', minima=True)}, 
                           wavelengths=stack.get_wavelengths() )
    f = T.transform(stack.X(['SWIR']), names=False, wav=stack.get_wavelengths(['SWIR']))
    assert f.shape[-1] == 1 # should only be one property
    assert np.mean(f) > 0.05
    assert np.mean(f) < 1.0
    assert np.mean(T.transform(stack.X())) == np.mean(f) # should be identical!

    # check returning all propreties
    T = AbsorptionFeature({'F2200':dict(minw=2100., maxw=2200., method='poly', minima=True),
                           'F11200':dict(minw=11000., maxw=11500., method='poly', minima=False)}, 
                           stack.get_wavelengths(),
                           depth=True, position=True, width=True, asymmetry=True)
    f,n = T.transform(stack.X(), names=True)
    assert f.shape[-1] == 8
    assert np.isfinite(f).all()
    assert 'F2200' in n[0]
    assert 'depth' in n[0]
    assert 'F2200' in n[1]
    assert 'position' in n[1]
    assert 'F11200' in n[-1]
    assert 'asymmetry' in n[-1]

def test_identity():
    from hklearn.transforms import identity
    X = np.random.rand(25,3)
    assert (X == identity.transform(X)).all()
    assert (X == identity.inverse_transform(X)).all()

