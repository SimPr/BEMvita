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
def M2M(parentIndex, Mn, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache, childLengths, childIndices, childDirections):
    for i in range(childLengths):
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                for n1 in range(0, childExpansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        pn1 = (-1) ** (m1 % 2)
                        kStart = max(abs(m + m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1 * Mn[childIndices[i], -m1 + n1 * (n1 + 1)]
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            ctmp += wnm[n][n1][m + maxExpansionOrder][
                                        m1 + maxExpansionOrder][k] * inmCache[childDirections[i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                Mn[parentIndex, m + n * (n + 1)] += ctmp


@njit(cache=False, nogil=True)
def M2M_Lossy(parentIndex, Mn, Mn2, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache, childLengths, childIndices, childDirections):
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
                            ctmp += add * Mn[childIndices[i], -m1 + n1 * (n1 + 1)]
                            ctmp2 += add * Mn2[childIndices[i], -m1 + n1 * (n1 + 1)]
                Mn[parentIndex, m + n * (n + 1)] += ctmp
                Mn2[parentIndex, m + n * (n + 1)] += ctmp2


@njit(cache=False, nogil=True)
def upward(maxLevel: int, numLevelNodes: np.ndarray, levelStartIndex: np.ndarray, childLengths, childIndices, elementStarts, elementEnds, mode, indexArray, shapeFunc, intFunc,
           shapeFuncDeriv, contNodes, contElements,
           discElements, intExt, center, GPweight, k, sk, admittance, flux, expansionOrders, maxExpansionOrder, Mn, Mn2, xVec, xVec2, skipM2L, wnm, inmCache, childDirections):
    for level in range(maxLevel, 1, -1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if childLengths[globalIndex] > 0:
                # M2M
                if mode == MultiplicationMode.LOSSY:
                    M2M_Lossy(globalIndex, Mn, Mn2, wnm, maxExpansionOrder, expansionOrders[level],
                              expansionOrders[level + 1], inmCache[level], childLengths[globalIndex], childIndices[globalIndex], childDirections[globalIndex])
                else:
                    M2M(globalIndex, Mn, wnm, maxExpansionOrder, expansionOrders[level], expansionOrders[level + 1], inmCache[level],
                        childLengths[globalIndex], childIndices[globalIndex], childDirections[globalIndex])

            else:
                # P2M
                if mode == MultiplicationMode.REGULAR:
                    P2M_Regular(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
                                discElements, intExt, center[globalIndex], GPweight, k, sk, admittance, expansionOrders[level], maxExpansionOrder, Mn[globalIndex],
                                xVec,
                                skipM2L[globalIndex])
                elif mode == MultiplicationMode.G_ONLY:
                    P2M_G(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements, discElements,
                          intExt, center[globalIndex], GPweight, k, expansionOrders[level], maxExpansionOrder, Mn[globalIndex], xVec, skipM2L[globalIndex])
                elif mode == MultiplicationMode.H_ONLY:
                    P2M_H(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements, discElements,
                          intExt, center[globalIndex], GPweight, k, expansionOrders[level], maxExpansionOrder, Mn[globalIndex], xVec, skipM2L[globalIndex])
                elif mode == MultiplicationMode.LOSSY:
                    P2M_Lossy(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
                              discElements, intExt, center[globalIndex], GPweight, k, expansionOrders[level], maxExpansionOrder, Mn[globalIndex],
                              Mn2[globalIndex], xVec, xVec2,
                              skipM2L[globalIndex])
                elif mode == MultiplicationMode.RHS:
                    P2M_RHS(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], shapeFunc, intFunc, shapeFuncDeriv, contNodes, contElements,
                            discElements, intExt, center[globalIndex], GPweight, k, sk, flux, expansionOrders[level], maxExpansionOrder, Mn[globalIndex],
                            skipM2L[globalIndex])


@njit(cache=False, nogil=True)
def M2L_Lossy(globalIndex, Ln, Mn, Ln2, Mn2, wnm, maxExpansionOrder, expansionOrder, onmCache, interactionLength, interactionIndices, skipM2L, M2L_index):
    for i in prange(interactionLength):
        interIndex = interactionIndices[i]
        if skipM2L[interIndex][0] == 0:
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    ctmp = 0 + 0j
                    ctmp2 = 0 + 0j
                    for n1 in range(0, expansionOrder + 1):
                        for m1 in range(-n1, n1 + 1):
                            pn1 = (-1) ** ((m1 + m) % 2)
                            kStart = max(abs(m + m1), abs(n - n1))
                            offset = (n1 + n - kStart) % 2
                            factor = (2 * n1 + 1) * pn1
                            for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                                add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[M2L_index[i], k, maxExpansionOrder * 2 + m + m1, 0] * factor

                                ctmp += Mn[interIndex, m1 + n1 * (n1 + 1)] * add
                                ctmp2 += Mn2[interIndex, m1 + n1 * (n1 + 1)] * add

                    Ln[globalIndex, m + n * (n + 1)] += ctmp
                    Ln2[globalIndex, m + n * (n + 1)] += ctmp2


@njit(cache=False, nogil=True)
def M2L(globalIndex, Ln, Mn, wnm, maxExpansionOrder, expansionOrder, onmCache, interactionLength, interactionIndices, skipM2L, M2L_index):
    for i in prange(interactionLength):
        interIndex = interactionIndices[i]
        if skipM2L[interIndex][0] == 0:
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    ctmp = 0 + 0j
                    for n1 in range(0, expansionOrder + 1):
                        for m1 in range(-n1, n1 + 1):
                            pn1 = (-1) ** ((m1 + m) % 2)
                            kStart = max(abs(m + m1), abs(n - n1))
                            offset = (n1 + n - kStart) % 2
                            factor = (2 * n1 + 1) * pn1
                            for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                                add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[M2L_index[i], k, maxExpansionOrder * 2 + m + m1, 0] * factor

                                ctmp += Mn[interIndex, m1 + n1 * (n1 + 1)] * add

                    Ln[globalIndex, m + n * (n + 1)] += ctmp


@njit(cache=False, nogil=True)
def sideward(maxLevel: int, numLevelNodes: np.ndarray, levelStartIndex: np.ndarray, mode, expansionOrders, maxExpansionOrder, Mn, Mn2, Ln, Ln2, skipM2L, wnm, onmCache,
             interactionLengths, interactionIndices, interactionCacheIndices):
    for level in range(2, maxLevel + 1, 1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if mode == MultiplicationMode.LOSSY:
                M2L_Lossy(globalIndex, Ln, Mn, Ln2, Mn2, wnm,
                          maxExpansionOrder, expansionOrders[level], onmCache,
                          interactionLengths[globalIndex], interactionIndices[globalIndex],
                          skipM2L, interactionCacheIndices[globalIndex])
            else:
                M2L(globalIndex, Ln, Mn, wnm,
                    maxExpansionOrder, expansionOrders[level], onmCache,
                    interactionLengths[globalIndex], interactionIndices[globalIndex],
                    skipM2L, interactionCacheIndices[globalIndex])


@njit(cache=False, nogil=True)
def L2L(parentIndex, Ln, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache, childLengths, childIndices, childDirections):
    for i in range(childLengths):
        for n in range(0, childExpansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                pn1 = (-1) ** (m % 2)
                for n1 in range(0, expansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        kStart = max(abs(m - m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n1][n][m1 + maxExpansionOrder][-m + maxExpansionOrder][k] * inmCache[childDirections[i], k, maxExpansionOrder * 2 + m - m1, 0] * factor
                            ctmp += add * Ln[parentIndex, m1 + n1 * (n1 + 1)]
                Ln[childIndices[i], m + n * (n + 1)] += ctmp


@njit(cache=False, nogil=True)
def L2L_Lossy(parentIndex, Ln, Ln2, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache, childLengths, childIndices, childDirections):
    for i in range(childLengths):
        for n in range(0, childExpansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                ctmp2 = 0 + 0j
                pn1 = (-1) ** (m % 2)
                for n1 in range(0, expansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        kStart = max(abs(m - m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n1][n][m1 + maxExpansionOrder][-m + maxExpansionOrder][k] * inmCache[childDirections[i], k, maxExpansionOrder * 2 + m - m1, 0] * factor
                            ctmp += add * Ln[parentIndex, m1 + n1 * (n1 + 1)]
                            ctmp2 += add * Ln2[parentIndex, m1 + n1 * (n1 + 1)]
                Ln[childIndices[i], m + n * (n + 1)] += ctmp
                Ln2[childIndices[i], m + n * (n + 1)] += ctmp2

@njit(cache=False, nogil=True)
def L2P(indexArray: np.ndarray, elementStarts: int, elementEnds: int, discElements: np.ndarray, discNodes: np.ndarray, center: np.ndarray, k: complex, expansionOrder: int,
        maxExpansionOrder: int,
        Ln: np.ndarray, yVec: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]

        for pNodeId in discElements[elId]:
            z = toSphericalVec((discNodes[pNodeId] - center).reshape((-1, 3)))

            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            ctmp = 0 + 0j
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inm = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
                    factor = (2.0 * n + 1.0) * inm
                    ctmp += factor * Ln[m + n * (n + 1)]
            factor = 1j * k * 1.0 / (4.0 * np.pi)
            yVec[pNodeId] += ctmp * factor

@njit(cache=False, nogil=True)
def L2P_Lossy(indexArray: np.ndarray, elementStarts: int, elementEnds: int, discElements: np.ndarray, discNodes: np.ndarray, center: np.ndarray, k: complex, expansionOrder: int,
              maxExpansionOrder: int,
              Ln: np.ndarray, Ln2: np.ndarray, yVec: np.ndarray, yVec2: np.ndarray):
    for elId in range(elementStarts, elementEnds):
        elId = indexArray[elId]

        for pNodeId in discElements[elId]:
            z = toSphericalVec((discNodes[pNodeId] - center).reshape((-1, 3)))

            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            ctmp = 0 + 0j
            ctmp2 = 0 + 0j
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inm = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
                    factor = (2.0 * n + 1.0) * inm
                    ctmp += factor * Ln[m + n * (n + 1)]
                    ctmp2 += factor * Ln2[m + n * (n + 1)]
            factor = 1j * k * 1.0 / (4.0 * np.pi)
            yVec[pNodeId] += ctmp * factor
            yVec2[pNodeId] += ctmp2 * factor


@njit(cache=False, nogil=True)
def downward(maxLevel: int, numLevelNodes: np.ndarray, levelStartIndex: np.ndarray, childLengths, childIndices, elementStarts, elementEnds, mode, indexArray, discElements,
             discNodes, center, k, expansionOrders, maxExpansionOrder, Ln, Ln2, wnm, inmCache, childDirections, yVec, yVec2):
    for level in range(2, maxLevel + 1, 1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if childLengths[globalIndex] > 0:
                # L2L
                if mode == MultiplicationMode.LOSSY:
                    L2L_Lossy(globalIndex, Ln, Ln2, wnm, maxExpansionOrder, expansionOrders[level],
                              expansionOrders[level + 1], inmCache[level], childLengths[globalIndex], childIndices[globalIndex], childDirections[globalIndex])
                else:
                    L2L(globalIndex, Ln, wnm, maxExpansionOrder, expansionOrders[level], expansionOrders[level + 1], inmCache[level],
                        childLengths[globalIndex], childIndices[globalIndex], childDirections[globalIndex])

            else:
                # L2P
                if mode == MultiplicationMode.LOSSY:
                    L2P_Lossy(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], discElements, discNodes, center[globalIndex], k, expansionOrders[level],
                              maxExpansionOrder, Ln[globalIndex], Ln2[globalIndex], yVec, yVec2)
                else:
                    L2P(indexArray, elementStarts[globalIndex], elementEnds[globalIndex], discElements, discNodes, center[globalIndex], k, expansionOrders[level],
                        maxExpansionOrder, Ln[globalIndex], yVec)
