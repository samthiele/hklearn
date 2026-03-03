# expose these publically
from .stack import Stack
from .modelSet import ModelSet

# Define some useful spectral sampling suggestions to facilitate building models that are reusable (e.g., between sensors).
# N.B. using these can help standardise the spectral resolution
# used for building models, while reducing e.g., typically unnecessary bands
# in the VNIR range. But, these suggestions should also be disregarded for
# specific applications (e.g., involving REEs which have tight absorptions in the
# VNIR range so would deserve a higher spectral resolution).

import numpy as np
VNIR =  np.arange(450., 1000., 20.) # 20 nm spacing in VNIR
"""
Default spectral sampling for VNIR range (400 - 1000 nm) data. Note
that the ultra-blue has been removed as often this is very noisy under
(blue-poor) artificial light. The spectral resolution is kept constant at
20 nm. This results in 27 bands.
"""

SWIR = np.hstack( [np.arange( 1000., 1300., 20. ), np.arange( 1300., 2500., 10. )] ) # 7.5 nm spacing in the upper SWIR
"""
Default spectral sampling for the SWIR range (1000-2500 nm). Note that this 
has two different spectral resolutions - 20 nm below 1300 nm (as there are 
rarely significant features in this range) and 10 nm between 1300 and 2500 nm
(a lot of exciting stuff happens in this range!). This results in a total of
134 bands.
"""
SWIR = np.vstack([SWIR[:-1],SWIR[1:]]).T # define start and end


MWIR = np.arange(3000., 5250., 15.)
"""
Default spectral sampling for the MWIR spectral range (2700 - 5500 nm). Note
that we remove the first part of the MWIR (below 3000 nm) as this tends to be
very noisy. Spectral resolution is kept constant at 15 nm, resulting in 149 bands.
"""

LWIR = np.arange(7750., 12000., 50.)
"""
Default spectral sampling for the LWIR spectral range (7700 - 13000 nm). Note
that we remove the first and last bands due to noise, limiting the (default) range
to 7750 - 12000 nm. Spectral resolution is constant at 50 nm, resulting in 84 bands.
"""

# convert to array of (b,[start,end]) form
LWIR = np.vstack([LWIR[:-1],LWIR[1:]]).T
MWIR = np.vstack([MWIR[:-1],MWIR[1:]]).T
VNIR = np.vstack([VNIR[:-1],VNIR[1:]]).T

 # also very handy combination of VNIR and SWIR
VSWIR = np.vstack([VNIR, SWIR] )
"""
Concatenated VNIR and SWIR spectral sampling (for VSWIR sensors). This
results in a total of 161 bands.
"""