"""
Some simple functions for helping sample balanced (stratified) splits.
"""

import numpy as np

def stratified_sample( groups, n=1, ignoreInvalid=True, exclude=None, replace=True):
        """
        Return a mask for a stratified sample containing `n` randomly selected points from each defined group, with replacement.

        :param groups: An array of shape (nsamples,) containing the group index.
        :param n: The number of samples to draw from each group.
        :param ignoreInvalid: If True, samples with the group ID of -1 will be ignored.
        :param exclude: [optional] An array with shape (nsamples,) such that all entries scored as True will be ignored during sampling. Useful for 
                        e.g., avoiding sampling from validation samples.
        :param replace: True if samples should be able to be sampled twice (sampling with replacement).
        :returns: A boolean array with shape (nsamples,) containing True for samples included in the split and False otherwise (for use in slicing).
        """
        out = np.full(len(groups), False)
        ix = np.arange(0, len(out))
        
        for i in np.unique(groups):
            if (i==-1) and ignoreInvalid:
                continue
            mask = (groups == i)
            if exclude is not None:
                mask[exclude] = False
            out[ np.random.choice(ix[ mask ], size=n, replace=replace ) ] = True
            
        return out

def random_sample( nsamples, nsubsamples=1, exclude=None, replace=True):
    """
    Return a mask for a random sample containing `n` randomly selected points, with out replacement.

    :param nsamples: The total number of samples in the dataset. This defines the size of the output array.
    :param nsubsamples: The number of samples to draw.
    :param exclude: [optional] An array with shape (nsamples,) such that all entries scored as True will be ignored during sampling. Useful for 
                    e.g., avoiding sampling from validation samples.
    :param replace: True if samples should be able to be sampled twice (sampling with replacement).
    :returns: A boolean array with shape (nsamples,) containing True for samples included in the split and False otherwise (for use in slicing).
    """
    out = np.full(nsamples, False)
    ix = np.arange(0, len(out))
    if exclude is None:
        out[ np.random.choice(ix, size=nsubsamples, replace=replace ) ] = True 
    else:
        out[ np.random.choice(ix[ ~exclude ], size=nsubsamples, replace=replace ) ] = True
    return out
    
     
