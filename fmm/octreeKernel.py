from fmm.fmmMath import *
from fmm.const import *
from numba import prange
from fmm.numbaHelper import njit
import numpy as np


@njit(nogil=True)
def calcNvecJdet(shapeFuncDeriv, elCoord, intExt):
    J0 = shapeFuncDeriv[0] @ elCoord
    J1 = shapeFuncDeriv[1] @ elCoord

    nVec = np.cross(J0, J1)  # normal vector
    Jdet = np.sqrt(np.sum(nVec * nVec, axis=1))  # jacobian determinant
    nVec_unit = nVec / Jdet.reshape(-1, 1) * intExt  # unit normal vector

    return nVec_unit, Jdet


@njit(nogil=True)
def P2M_RHS_Kernel(shapeFuncDeriv, elCoord, intExt, discElements, elId, GPweight, intFunc, sk, vectorData,
                   expansionOrder, inmCache, maxExpansionOrder, nodeCoeffData, globalIndex):
    nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)
    localPNodeId = 0
    for pNodeId in discElements[elId]:
        a = GPweight * Jdet * intFunc[:, localPNodeId] * sk * vectorData[VectorData_FLUX, pNodeId]
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                tmp = a * np.conj(inmCache[n, maxExpansionOrder * 2 + m, :])
                nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] -= np.sum(tmp, axis=0)

        localPNodeId += 1


# @njit(nogil=True)
def P2M_RHS(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
            indexArray: np.ndarray, expansionOrder: np.int_,
            maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray,
            nodeCenter: np.ndarray, GPweight: np.ndarray,
            shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_,
            sk: np.complex_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmCache = FastInm(2 * maxExpansionOrder, k, z)
        P2M_RHS_Kernel(shapeFuncDeriv, elCoord, intExt, discElements, elId, GPweight, intFunc, sk, vectorData,
                       expansionOrder, inmCache, maxExpansionOrder, nodeCoeffData, globalIndex)

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True)
def P2M_H_kernel(Jdet, discElements, elId, GPweight, intFunc, vectorData, expansionOrder, inmDCache, maxExpansionOrder,
                 nodeCoeffData, globalIndex):
    localPNodeId = 0
    for pNodeId in discElements[elId]:
        a = GPweight * Jdet * intFunc[:, localPNodeId]
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                tmp = inmD * a * vectorData[VectorData_X, pNodeId]
                nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] += np.sum(tmp, axis=0)

        localPNodeId += 1


# @njit(nogil=True)
def P2M_H(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
          indexArray: np.ndarray, expansionOrder: np.int_,
          maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray,
          nodeCenter: np.ndarray, GPweight: np.ndarray,
          shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)
        inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
        P2M_H_kernel(Jdet, discElements, elId, GPweight, intFunc, vectorData, expansionOrder, inmDCache,
                     maxExpansionOrder, nodeCoeffData, globalIndex)

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True)
def P2M_G_kernel(shapeFuncDeriv, elCoord, intExt, discElements, elId, GPweight, intFunc, vectorData, expansionOrder,
                 inmCache, maxExpansionOrder,
                 nodeCoeffData, globalIndex):
    localPNodeId = 0
    nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)
    for pNodeId in discElements[elId]:
        a = GPweight * Jdet * intFunc[:, localPNodeId]
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                inm = inmCache[n, maxExpansionOrder * 2 + m]
                tmp = a * (np.conj(inm) * vectorData[VectorData_X, pNodeId])
                nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] -= np.sum(tmp, axis=0)

        localPNodeId += 1


# @njit(nogil=True)
def P2M_G(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
          indexArray: np.ndarray, expansionOrder: np.int_,
          maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray,
          nodeCenter: np.ndarray, GPweight: np.ndarray,
          shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmCache = FastInm(2 * maxExpansionOrder, k, z)
        P2M_G_kernel(shapeFuncDeriv, elCoord, intExt, discElements, elId, GPweight, intFunc, vectorData, expansionOrder,
                     inmCache, maxExpansionOrder,
                     nodeCoeffData, globalIndex)

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True)
def P2M_Regular_kernel(Jdet, discElements, elId, GPweight, sk, intFunc, vectorData, expansionOrder, inmCache, inmDCache,
                       maxExpansionOrder,
                       nodeCoeffData, globalIndex):
    localPNodeId = 0
    for pNodeId in discElements[elId]:
        a = GPweight * Jdet * intFunc[:, localPNodeId]
        b = sk * vectorData[VectorData_ADM, pNodeId]

        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                inm = inmCache[n, maxExpansionOrder * 2 + m]
                tmp = a * (b * np.conj(inm) * vectorData[VectorData_X, pNodeId] - inmD * vectorData[
                    VectorData_X, pNodeId])
                nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] -= np.sum(tmp, axis=0)

        localPNodeId += 1


# @njit(nogil=True)
def P2M_Regular(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
                indexArray: np.ndarray,
                expansionOrder: np.int_, maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray,
                discElements: np.ndarray,
                nodeCenter: np.ndarray, GPweight: np.ndarray, shapeFunc: np.ndarray, intFunc: np.ndarray,
                shapeFuncDeriv: np.ndarray, k: np.complex_,
                intExt: np.int_, sk: np.complex_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)
        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))

        inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
        inmCache = FastInm(2 * maxExpansionOrder, k, z)
        P2M_Regular_kernel(Jdet, discElements, elId, GPweight, sk, intFunc, vectorData, expansionOrder, inmCache,
                           inmDCache, maxExpansionOrder,
                           nodeCoeffData, globalIndex)

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True)
def P2M_Lossy_kernel(Jdet, discElements, elId, GPweight, intFunc, vectorData, expansionOrder, inmCache, inmDCache,
                     maxExpansionOrder,
                     nodeCoeffData, globalIndex):
    localPNodeId = 0
    for pNodeId in discElements[elId]:

        a = GPweight * Jdet * intFunc[:, localPNodeId]
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                tmp = inmD * a * vectorData[VectorData_X, pNodeId]
                nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] += np.sum(tmp, axis=0)

                inm = inmCache[n, maxExpansionOrder * 2 + m]
                tmp = a * (np.conj(inm) * vectorData[VectorData_X_LOSSY, pNodeId])
                nodeCoeffData[globalIndex, CoeffData_MN_LOSSY, m + n * (n + 1)] -= np.sum(tmp, axis=0)

        localPNodeId += 1


#@njit(nogil=True)
def P2M_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
              indexArray: np.ndarray, expansionOrder: np.int_,
              maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray,
              nodeCenter: np.ndarray,
              GPweight: np.ndarray, shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray,
              k: np.complex_, intExt: np.int_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
        inmCache = FastInm(2 * maxExpansionOrder, k, z)

        P2M_Lossy_kernel(Jdet, discElements, elId, GPweight, intFunc, vectorData, expansionOrder, inmCache, inmDCache,
                         maxExpansionOrder, nodeCoeffData, globalIndex)

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0) and np.all(
        nodeCoeffData[globalIndex, CoeffData_MN_LOSSY] == 0)


@njit(cache=False, nogil=True)
def M2M(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_,
        childExpansionOrder: np.int_,
        maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                for n1 in range(0, childExpansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        pn1 = (-1) ** (m1 % 2)
                        kStart = max(abs(m + m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n][n1][m + maxExpansionOrder][m1 + maxExpansionOrder][k] * inmCache[
                                nodeIntData[
                                    parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[
                                nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_MN, -m1 + n1 * (n1 + 1)]
                nodeCoeffData[parentIndex, CoeffData_MN, m + n * (n + 1)] += ctmp

    nodeIntData[parentIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[parentIndex, CoeffData_MN] == 0)


@njit(cache=False, nogil=True)
def M2M_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_,
              childExpansionOrder: np.int_,
              maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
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
                            add = wnm[n][n1][m + maxExpansionOrder][m1 + maxExpansionOrder][k] * inmCache[
                                nodeIntData[
                                    parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[
                                nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_MN, -m1 + n1 * (n1 + 1)]
                            ctmp2 += add * nodeCoeffData[
                                nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_MN_LOSSY, -m1 + n1 * (
                                        n1 + 1)]
                nodeCoeffData[parentIndex, CoeffData_MN, m + n * (n + 1)] += ctmp
                nodeCoeffData[parentIndex, CoeffData_MN_LOSSY, m + n * (n + 1)] += ctmp2

    nodeIntData[parentIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[parentIndex, CoeffData_MN] == 0) and np.all(
        nodeCoeffData[parentIndex, CoeffData_MN_LOSSY] == 0)


"""@njit(
    '(i8, i4[:, ::1], c16[:, :, ::1], c16[:, ::1], i8, i4[::1], i4[::1], i4[::1], i4[::1], i4, f8[:, ::1], i4[:, ::1], i4[:, ::1], f8[:, ::1], f8[::1], f8[:, '
    '::1], f8[:, ::1], f8[:, :, ::1], c16[:, :, :, :, ::1], c16[:, :, :, :, ::1], c16, i8, c16)', cache=False, nogil=True, parallel=True)"""


def upward(mode: np.int_, nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, maxLevel: np.int_,
           numLevelNodes: np.ndarray,
           levelStartIndex: np.ndarray, indexArray: np.ndarray, expansionOrders: np.ndarray, maxExpansionOrder: np.int_,
           contNodes: np.ndarray,
           contElements: np.ndarray, discElements: np.ndarray, nodeCenters: np.ndarray, GPweight: np.ndarray,
           shapeFunc: np.ndarray, intFunc: np.ndarray,
           shapeFuncDeriv: np.ndarray, wnm: np.ndarray, inmCache: np.ndarray, k: np.complex_, intExt: np.int_,
           sk: np.complex_):
    for level in range(maxLevel, 1, -1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if nodeIntData[globalIndex, NodeData_CHILD_LENGTH] > 0:
                # M2M
                if mode == MultiplicationMode_LOSSY:
                    M2M_Lossy(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level],
                              expansionOrders[level + 1], maxExpansionOrder, wnm,
                              inmCache[level])
                else:
                    M2M(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], expansionOrders[level + 1],
                        maxExpansionOrder, wnm, inmCache[level])
            else:
                # P2M
                if mode == MultiplicationMode_REGULAR:
                    P2M_Regular(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                                maxExpansionOrder, contNodes,
                                contElements, discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc,
                                shapeFuncDeriv, k, intExt, sk)
                elif mode == MultiplicationMode_G_ONLY:
                    P2M_G(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                          maxExpansionOrder, contNodes, contElements,
                          discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k,
                          intExt)
                elif mode == MultiplicationMode_H_ONLY:
                    P2M_H(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                          maxExpansionOrder, contNodes, contElements,
                          discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k,
                          intExt)
                elif mode == MultiplicationMode_LOSSY:
                    P2M_Lossy(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                              maxExpansionOrder, contNodes,
                              contElements, discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc,
                              shapeFuncDeriv, k, intExt)
                elif mode == MultiplicationMode_RHS:
                    P2M_RHS(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                            maxExpansionOrder, contNodes, contElements,
                            discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k,
                            intExt, sk)


@njit(cache=False, nogil=True)
def M2L(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, globalIndex: np.int_, expansionOrder: np.int_,
        maxExpansionOrder: np.int_, wnm: np.ndarray,
        onmCache: np.ndarray):
    for i in range(nodeIntData[globalIndex, NodeData_INTERACTION_LENGTH]):
        interIndex = nodeIntData[globalIndex, NodeData_INTERACTION_INDICES + i]
        if nodeIntData[globalIndex, NodeData_SKIP_M2L] == 0:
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
                                add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[
                                    nodeIntData[
                                        globalIndex, NodeData_INTERACTION_CACHE_INDICES + i], k, maxExpansionOrder * 2 + m + m1, 0] * factor

                                ctmp += nodeCoeffData[interIndex, CoeffData_MN, m1 + n1 * (n1 + 1)] * add

                    nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)] += ctmp


@njit(cache=False, nogil=True)
def M2L_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, globalIndex: np.int_, expansionOrder: np.int_,
              maxExpansionOrder: np.int_, wnm: np.ndarray,
              onmCache: np.ndarray):
    for i in range(nodeIntData[globalIndex, NodeData_INTERACTION_LENGTH]):
        interIndex = nodeIntData[globalIndex, NodeData_INTERACTION_INDICES + i]
        if nodeIntData[globalIndex, NodeData_SKIP_M2L] == 0:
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
                                add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[
                                    nodeIntData[
                                        globalIndex, NodeData_INTERACTION_CACHE_INDICES + i], k, maxExpansionOrder * 2 + m + m1, 0] * factor

                                ctmp += nodeCoeffData[interIndex, CoeffData_MN, m1 + n1 * (n1 + 1)] * add
                                ctmp2 += nodeCoeffData[interIndex, CoeffData_MN_LOSSY, m1 + n1 * (n1 + 1)] * add

                    nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)] += ctmp
                    nodeCoeffData[globalIndex, CoeffData_LN_LOSSY, m + n * (n + 1)] += ctmp2


@njit('(i8, i4[:, ::1], c16[:, :, ::1], i8, i4[::1], i4[::1], i4[::1], i4, c16[:, :, :, :, ::1], c16[:, :, :, ::1])',
      cache=False, nogil=True, parallel=True)
def sideward(mode: np.int_, nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, maxLevel: np.int_,
             numLevelNodes: np.ndarray, levelStartIndex: np.ndarray,
             expansionOrders: np.ndarray, maxExpansionOrder: np.int_, wnm: np.ndarray, onmCache: np.ndarray):
    for level in range(2, maxLevel + 1, 1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if mode == MultiplicationMode_LOSSY:
                M2L_Lossy(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], maxExpansionOrder, wnm,
                          onmCache)
            else:
                M2L(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], maxExpansionOrder, wnm, onmCache)


@njit(cache=False, nogil=True)
def L2L(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_,
        childExpansionOrder: np.int_,
        maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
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
                            add = wnm[n1][n][m1 + maxExpansionOrder][-m + maxExpansionOrder][k] * inmCache[
                                nodeIntData[
                                    parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 + m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[parentIndex, CoeffData_LN, m1 + n1 * (n1 + 1)]
                nodeCoeffData[
                    nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_LN, m + n * (n + 1)] += ctmp


@njit(cache=False, nogil=True)
def L2L_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_,
              childExpansionOrder: np.int_,
              maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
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
                            add = wnm[n1][n][m1 + maxExpansionOrder][-m + maxExpansionOrder][k] * inmCache[
                                nodeIntData[
                                    parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 + m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[parentIndex, CoeffData_LN, m1 + n1 * (n1 + 1)]
                            ctmp2 += add * nodeCoeffData[parentIndex, CoeffData_LN_LOSSY, m1 + n1 * (n1 + 1)]
                nodeCoeffData[
                    nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_LN, m + n * (n + 1)] += ctmp
                nodeCoeffData[
                    nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_LN_LOSSY, m + n * (n + 1)] += ctmp2


@njit(nogil=True)
def L2P_kernel(expansionOrder, inmCache, maxExpansionOrder, nodeCoeffData, globalIndex, vectorData, pNodeId, kFactor):
    ctmp = 0 + 0j
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            inm = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
            factor = (2.0 * n + 1.0) * inm
            ctmp += factor * nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)]
    vectorData[VectorData_Y, pNodeId] += ctmp * kFactor


# @njit(cache=False, nogil=True)
def L2P(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
        indexArray: np.ndarray, expansionOrder: np.int_,
        maxExpansionOrder: np.int_, discNodes: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray,
        k: np.complex_):
    kFactor = 1j * k * 1.0 / (4.0 * np.pi)
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]

        for pNodeId in discElements[elId]:
            z = toSphericalVec((discNodes[pNodeId] - nodeCenter).reshape((-1, 3)))

            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            L2P_kernel(expansionOrder, inmCache, maxExpansionOrder, nodeCoeffData, globalIndex, vectorData, pNodeId,
                       kFactor)


@njit(nogil=True)
def L2P_Lossy_kernel(expansionOrder, inmCache, maxExpansionOrder, nodeCoeffData, globalIndex, vectorData, pNodeId,
                     kFactor):
    ctmp = 0 + 0j
    ctmp2 = 0 + 0j
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            inm = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
            factor = (2.0 * n + 1.0) * inm
            ctmp += factor * nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)]
            ctmp2 += factor * nodeCoeffData[globalIndex, CoeffData_LN_LOSSY, m + n * (n + 1)]
    vectorData[VectorData_Y, pNodeId] += ctmp * kFactor
    vectorData[VectorData_Y_LOSSY, pNodeId] += ctmp2 * kFactor


# @njit(cache=False, nogil=True)
def L2P_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_,
              indexArray: np.ndarray, expansionOrder: np.int_,
              maxExpansionOrder: np.int_, discNodes: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray,
              k: np.complex_):
    kFactor = 1j * k * 1.0 / (4.0 * np.pi)
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]

        for pNodeId in discElements[elId]:
            z = toSphericalVec((discNodes[pNodeId] - nodeCenter).reshape((-1, 3)))

            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            L2P_Lossy_kernel(expansionOrder, inmCache, maxExpansionOrder, nodeCoeffData, globalIndex, vectorData,
                             pNodeId, kFactor)


"""@njit('(i8, i4[:, ::1], c16[:, :, ::1], c16[:, ::1], i8, i4[::1], i4[::1], i4[::1], i4[::1], i4, f8[:, ::1], i4[:, ::1], f8[:, ::1], c16[:, :, :, :, ::1], '
      'c16[:, :, :, :, ::1], c16)', cache=False, nogil=True, parallel=True)"""


def downward(mode: np.int_, nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray,
             maxLevel: np.int_, numLevelNodes: np.ndarray,
             levelStartIndex: np.ndarray, indexArray: np.ndarray, expansionOrders: np.ndarray,
             maxExpansionOrder: np.int_, discNodes: np.ndarray,
             discElements: np.ndarray, nodeCenters: np.ndarray, wnm: np.ndarray, inmCache: np.ndarray, k: np.complex_):
    for level in range(2, maxLevel + 1, 1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if nodeIntData[globalIndex, NodeData_CHILD_LENGTH] > 0:
                # L2L
                if mode == MultiplicationMode_LOSSY:
                    L2L_Lossy(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level],
                              expansionOrders[level + 1], maxExpansionOrder, wnm,
                              inmCache[level])
                else:
                    L2L(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], expansionOrders[level + 1],
                        maxExpansionOrder, wnm, inmCache[level])

            else:
                # L2P
                if mode == MultiplicationMode_LOSSY:
                    L2P_Lossy(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                              maxExpansionOrder, discNodes,
                              discElements, nodeCenters[globalIndex], k)
                else:
                    L2P(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level],
                        maxExpansionOrder, discNodes, discElements,
                        nodeCenters[globalIndex], k)

# data arrays:
#   nodeIntData:np.ndarray, nodeCoeffData:np.ndarray, vectorData:np.ndarray, globalIndex:np.int_, parentIndex: np.int_
# level information:
#   maxLevel:np.int_, numLevelNodes:np.ndarray, levelStartIndex:np.ndarray, indexArray:np.ndarray
# expansion order:
#   expansionOrder:np.int_, childExpansionOrder:np.int_, expansionOrders:np.ndarray, maxExpansionOrder:np.int_,
# element/node specific:
#   contNodes:np.ndarray, contElements:np.ndarray, discNodes:np.ndarray, discElements:np.ndarray, nodeCenter:np.ndarray, nodeCenters:np.ndarray,
#   GPweight:np.ndarray, shapeFunc:np.ndarray, intFunc:np.ndarray, shapeFuncDeriv:np.ndarray
# caches:
#   wnm:np.ndarray, inmCache:np.ndarray, onmCache:np.ndarray
# physical parameters:
#   k:np.complex_, intExt:np.int_, sk:np.complex_

# all:
# mode:np.int_, nodeIntData:np.ndarray, nodeCoeffData:np.ndarray, vectorData:np.ndarray, globalIndex:np.int_, parentIndex:np.int_, maxLevel:np.int_,
# numLevelNodes:np.ndarray, levelStartIndex:np.ndarray, indexArray:np.ndarray, expansionOrder:np.int_, childExpansionOrder:np.int_,
# expansionOrders:np.ndarray, maxExpansionOrder:np.int_, contNodes:np.ndarray, contElements:np.ndarray, discNodes:np.ndarray, discElements:np.ndarray,
# nodeCenter:np.ndarray, nodeCenters:np.ndarray, GPweight:np.ndarray, shapeFunc:np.ndarray, intFunc:np.ndarray, shapeFuncDeriv:np.ndarray, wnm:np.ndarray,
# inmCache:np.ndarray, onmCache:np.ndarray, k:np.complex_, intExt:np.int_, sk:np.complex_
