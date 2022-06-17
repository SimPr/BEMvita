from fmm.octree import *
from fmm.kernel import *
import numpy as np
import time


def numbaCompile():
    """
    Executes basic fmm operations with small inputs in order to trigger numba jit compilation.
    Subsequent fmm operations will no longer require compilations, allowing more accurate performance tests.
    """


    start = time.time()

    singularityCheck(np.ones(1,dtype=int), np.ones(1,dtype=int)[0])
    singularityCheck(np.ones(1, dtype=float), 0)

    expansionOrder = np.ones(1,dtype=int)[0]
    coeffMatrixSize = (expansionOrder + 1) ** 2
    coefficientMatrix = np.ones(coeffMatrixSize, dtype=complex)
    vector = np.ones(3, dtype=complex)
    coordinates = np.ones(3, dtype=float)
    elCoords = np.arange(12, dtype=float).reshape((4,3))
    evalDecisionCriterion(2 * elCoords, coordinates)

    wnm = np.zeros((expansionOrder + 1, expansionOrder + 1, 2 * expansionOrder + 1, 2 * expansionOrder + 1, 2 * expansionOrder + 1), dtype=complex)

    Mn = coefficientMatrix
    xVec = vector
    localDofId = 0
    factor = np.ones(1, dtype=complex)
    a = np.ones(1, dtype=float)
    b = 1.0 + 1j
    c = np.ones(1, dtype=float)
    childMn = coefficientMatrix
    interMn = coefficientMatrix
    Ln = coefficientMatrix
    childLn = coefficientMatrix
    k = 1.0
    yVec = vector

    z = np.asarray([[1, 0.5, 0.5], [1, 0.5, 0.5]], dtype=float)
    nxVec_unit = np.asarray([[0, 0, 1], [0, 0, 1]], dtype=float)

    inmDCache = FastDerivInm(2 * expansionOrder, k, z, nxVec_unit).cache
    inmCacheSingle = FastInm(2 * expansionOrder, k, z[0]).cache
    inmCache = FastInm(2 * expansionOrder, k, z).cache
    onmCache = FastOnm(2 * expansionOrder, k, z).cache

    P2M_RHS_FLUX_kernel(Mn, expansionOrder, expansionOrder, inmCache, factor)
    P2M_ADM_kernel(xVec, localDofId, Mn, expansionOrder, expansionOrder, inmCache, inmDCache, a, b)
    P2M_ADM2_kernel(xVec, localDofId, Mn, expansionOrder, expansionOrder, inmCache, a, b)
    P2M_FLUX_kernel(xVec, localDofId, Mn, expansionOrder, expansionOrder, inmDCache, c)
    M2M_kernel(Mn, childMn, wnm, expansionOrder, expansionOrder, expansionOrder, inmCache)
    M2L_kernel(Ln, interMn, wnm, expansionOrder, expansionOrder, onmCache)
    M2L_Lossy_kernel(Ln, interMn, Ln, interMn, wnm, expansionOrder, expansionOrder, onmCache)
    L2L_kernel(Ln, childLn, wnm, expansionOrder, expansionOrder, expansionOrder, inmCache)
    L2P_kernel(yVec, localDofId, Ln, expansionOrder, expansionOrder, k, inmCache)

    toSphericalVec(np.ones(3, dtype=float))
    toSphericalVec(np.ones((1, 3), dtype=float))

    duration = time.time() - start
    print("numba compilation took " + str(duration))
