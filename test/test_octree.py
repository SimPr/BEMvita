import numpy as np
from fmm.octree import Octree

def test_CreateBitInterleaved():
    """
    Test case [0.78, 0.12, 0.61] -> 101100 taken from Wilkes PhD.
    """
    # add [0,0,0] and [1,1,1] so that normalization has no effect
    # the given test case of [0.78, 0.12, 0.61] is after normalization
    inArray = np.array([[0.78, 0.12, 0.61], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    # perform bit interleave
    interleaved = Octree.createBitInterleaved(inArray)
    # only use 6 bits
    interleaved = (interleaved / (2 ** (63 - 6))).astype(np.longlong)
    # compare to expected result
    testResult = np.array([0B101100, 0B000000, 0B111111])
    np.testing.assert_array_equal(interleaved, testResult)
