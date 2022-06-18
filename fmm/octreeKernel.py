from fmm.fmmMath import *
from numba import njit, prange
import numpy as np
from fmm.const import MultiplicationMode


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


@njit(cache=False, nogil=True)
def M2M(Mn, childMn, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache, childLengths, childIndices, childDirections):
    for i in range(childLengths):
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                for n1 in range(0, childExpansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        pn1 = (-1) ** (m1 % 2)
                        kStart = max(abs(m + m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1 * childMn[childIndices[i], -m1 + n1 * (n1 + 1)]
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            ctmp += wnm[n][n1][m + maxExpansionOrder][
                                        m1 + maxExpansionOrder][k] * inmCache[childDirections[i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                Mn[m + n * (n + 1)] += ctmp


@njit(cache=False, nogil=True)
def M2M_Lossy(Mn, Mn2, childMn, childMn2, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache, childLengths, childIndices, childDirections):
    for i in range(childLengths):
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                ctmp2 = 0 + 0j
                for n1 in range(0, childExpansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        pn1 = (-1) ** (m1 % 2)
                        kStart = max(abs(m + m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n][n1][m + maxExpansionOrder][m1 + maxExpansionOrder][k] * inmCache[childDirections[i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                            ctmp += add * childMn[childIndices[i], -m1 + n1 * (n1 + 1)]
                            ctmp2 += add * childMn2[childIndices[i], -m1 + n1 * (n1 + 1)]
                Mn[m + n * (n + 1)] += ctmp
                Mn2[m + n * (n + 1)] += ctmp2


#@njit(cache=False, nogil=True)
def upward(maxLevel, numLevelNodes, childLengths, childIndices, elementStarts, elementEnds, mode, indexArray, shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
           discElements, intExt, center, GPweight, k, sk, admittance, flux, expansionOrders, maxExpansionOrder, Mn, Mn2, xVec, xVec2, skipM2L, wnm, inmCache, childDirections):
    for level in range(maxLevel, 1, -1):
        for levelIndex in prange(numLevelNodes[level]):
            if childLengths[level][levelIndex] > 0:
                # M2M
                if mode == MultiplicationMode.LOSSY:
                    M2M_Lossy(Mn[level][levelIndex], Mn2[level][levelIndex], Mn[level + 1], Mn2[level + 1], wnm, maxExpansionOrder, expansionOrders[level],
                              expansionOrders[level + 1], inmCache[level], childLengths[level][levelIndex], childIndices[level][levelIndex], childDirections[level][levelIndex])
                else:
                    M2M(Mn[level][levelIndex], Mn[level + 1], wnm, maxExpansionOrder, expansionOrders[level], expansionOrders[level + 1], inmCache[level],
                        childLengths[level][levelIndex], childIndices[level][levelIndex], childDirections[level][levelIndex])

            else:
                # P2M
                if mode == MultiplicationMode.REGULAR:
                    P2M_Regular(indexArray, elementStarts[level][levelIndex], elementEnds[level][levelIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
                                discElements, intExt, center[level][levelIndex], GPweight, k, sk, admittance, expansionOrders[level], maxExpansionOrder, Mn[level][levelIndex],
                                xVec,
                                skipM2L[level][levelIndex])
                elif mode == MultiplicationMode.G_ONLY:
                    P2M_G(indexArray, elementStarts[level][levelIndex], elementEnds[level][levelIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements, discElements,
                          intExt, center[level][levelIndex], GPweight, k, expansionOrders[level], maxExpansionOrder, Mn[level][levelIndex], xVec, skipM2L[level][levelIndex])
                elif mode == MultiplicationMode.H_ONLY:
                    P2M_H(indexArray, elementStarts[level][levelIndex], elementEnds[level][levelIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements, discElements,
                          intExt, center[level][levelIndex], GPweight, k, expansionOrders[level], maxExpansionOrder, Mn[level][levelIndex], xVec, skipM2L[level][levelIndex])
                elif mode == MultiplicationMode.LOSSY:
                    P2M_Lossy(indexArray, elementStarts[level][levelIndex], elementEnds[level][levelIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
                              discElements, intExt, center[level][levelIndex], GPweight, k, expansionOrders[level], maxExpansionOrder, Mn[level][levelIndex],
                              Mn2[level][levelIndex], xVec, xVec2,
                              skipM2L[level][levelIndex])
                elif mode == MultiplicationMode.RHS:
                    P2M_RHS(indexArray, elementStarts[level][levelIndex], elementEnds[level][levelIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
                            discElements, intExt, center[level][levelIndex], GPweight, k, sk, flux, expansionOrders[level], maxExpansionOrder, Mn[level][levelIndex],
                            skipM2L[level][levelIndex])

