from fmm.fmmMath import *
from numba import njit
import numpy as np


@njit(nogil=True)
def calcNvecJdet(shapeFuncDeriv, elCoord, intExt):
    J0 = shapeFuncDeriv[0] @ elCoord
    J1 = shapeFuncDeriv[1] @ elCoord

    nVec = np.cross(J0, J1)  # normal vector
    Jdet = np.sqrt(np.sum(nVec * nVec, axis=1))  # jacobian determinante
    nVec_unit = nVec / Jdet.reshape(-1, 1) * intExt  # unit normal vector

    return nVec_unit, Jdet


@njit(nogil=True)
def P2M_RHS(indexArray: np.ndarray, elementStarts: int, elementEnds: int, shapeFunc, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, contNodes: np.ndarray,
            contElements: np.ndarray, discElements: np.ndarray, intExt: int, center: np.ndarray, GPweight: np.ndarray, k: complex, sk: complex, flux: np.ndarray,
            expansionOrder: int, maxExpansionOrder: int, Mn: np.ndarray, skipM2L: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            z = toSphericalVec((GPcoord - center).reshape((-1, 3)))
            a = GPweight * Jdet * intFunc[:, localPNodeId] * sk * flux[pNodeId]
            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    tmp = a * np.conj(inmCache[n, maxExpansionOrder * 2 + m, :])
                    Mn[m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    skipM2L[0] = np.all(Mn == 0)


@njit(nogil=True)
def P2M_H(indexArray: np.ndarray, elementStarts: int, elementEnds: int, shapeFunc, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, contNodes: np.ndarray, contElements: np.ndarray,
          discElements: np.ndarray, intExt: int, center: np.ndarray, GPweight: np.ndarray, k: complex, expansionOrder: int, maxExpansionOrder: int, Mn: np.ndarray,
          xVec: np.ndarray, skipM2L: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            z = toSphericalVec((GPcoord - center).reshape((-1, 3)))
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                    tmp = inmD * a * xVec[pNodeId]
                    Mn[m + n * (n + 1)] += np.sum(tmp, axis=0)

            localPNodeId += 1

    skipM2L[0] = np.all(Mn == 0)


@njit(nogil=True)
def P2M_G(indexArray: np.ndarray, elementStarts: int, elementEnds: int, shapeFunc, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, contNodes: np.ndarray, contElements: np.ndarray,
          discElements: np.ndarray, intExt: int, center: np.ndarray, GPweight: np.ndarray, k: complex, expansionOrder: int, maxExpansionOrder: int, Mn: np.ndarray,
          xVec: np.ndarray, skipM2L: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            z = toSphericalVec((GPcoord - center).reshape((-1, 3)))
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inm = inmCache[n, maxExpansionOrder * 2 + m]
                    tmp = a * (np.conj(inm) * xVec[pNodeId])
                    Mn[m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    skipM2L[0] = np.all(Mn == 0)


@njit(nogil=True)
def P2M_Regular(indexArray: np.ndarray, elementStarts: int, elementEnds: int, shapeFunc, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, contNodes: np.ndarray,
                contElements: np.ndarray, discElements: np.ndarray, intExt: int, center: np.ndarray, GPweight: np.ndarray, k: complex, sk: complex, admittance: np.ndarray,
                expansionOrder: int, maxExpansionOrder: int, Mn: np.ndarray, xVec: np.ndarray, skipM2L: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            z = toSphericalVec((GPcoord - center).reshape((-1, 3)))
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            b = sk * admittance[pNodeId]
            inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                    inm = inmCache[n, maxExpansionOrder * 2 + m]
                    tmp = a * (b * np.conj(inm) * xVec[pNodeId] - inmD * xVec[0])
                    Mn[m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    skipM2L[0] = np.all(Mn == 0)


@njit(nogil=True)
def P2M_Lossy(indexArray: np.ndarray, elementStarts: int, elementEnds: int, shapeFunc, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, contNodes: np.ndarray,
              contElements: np.ndarray, discElements: np.ndarray, intExt: int, center: np.ndarray, GPweight: np.ndarray, k: complex, expansionOrder: int, maxExpansionOrder: int,
              Mn: np.ndarray, Mn2: np.ndarray, xVec: np.ndarray, xVec2: np.ndarray, skipM2L: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            z = toSphericalVec((GPcoord - center).reshape((-1, 3)))
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                    tmp = inmD * a * xVec[pNodeId]
                    Mn[m + n * (n + 1)] += np.sum(tmp, axis=0)

                    inm = inmCache[n, maxExpansionOrder * 2 + m]
                    tmp = a * (np.conj(inm) * xVec2[pNodeId])
                    Mn2[m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    skipM2L[0] = np.all(Mn == 0) and np.all(Mn2 == 0)
