from __future__ import annotations
from typing import Optional
from kernel import getAllGaussPoints, getAllShapeIntFunctions, singularIntegration, regularIntegration, \
    singularityCheck
from fmm.fmmMath import *
from fmm.conf import Conf
from fmm.contMesh import ContMesh
from fmm.discMesh import DiscMesh
from scipy import sparse
import scipy.sparse.linalg
from localCoordinates import calcNvecJdet, calcJacobian
from enum import Enum
from numba import njit, prange
import joblib


def printMatrix(matrix):
    if isinstance(matrix, scipy.sparse.coo_matrix):
        printMatrix(matrix.todense())
    if isinstance(matrix, np.ndarray):
        rows, columns = matrix.shape
        print("Matrix >>>>")
        for i in range(rows):
            s = ""
            for j in range(columns):
                s += str(matrix[i, j]) + ", "
            print(s)
        print("<<<< Matrix")


class Morton:
    @staticmethod
    def encode(x: int) -> int:
        """
        https://stackoverflow.com/questions/1024754/how-to-compute-a-3d-morton-number-interleave-the-bits-of-3-ints
        :param x: integer representing binary string with stride 1
        :return: integer representing binary string transformed to stride 3
        """
        x &= 0x1fffff
        x = (x | x << 32) & 0x1f00000000ffff
        x = (x | x << 16) & 0x1f0000ff0000ff
        x = (x | x << 8) & 0x100f00f00f00f00f
        x = (x | x << 4) & 0x10c30c30c30c30c3
        x = (x | x << 2) & 0x1249249249249249
        return x

    @staticmethod
    def decode(x: int) -> int:
        """
        # https://stackoverflow.com/questions/4909263/how-to-efficiently-de-interleave-bits-inverse-morton
        :param x: integer representing binary string with stride 3
        :return: integer representing binary string transformed to stride 1
        """
        x &= 0x9249249249249249
        x = (x | (x >> 2)) & 0x30c30c30c30c30c3
        x = (x | (x >> 4)) & 0xf00f00f00f00f00f
        x = (x | (x >> 8)) & 0x00ff0000ff0000ff
        x = (x | (x >> 16)) & 0xffff00000000ffff
        x = (x | (x >> 32)) & 0x00000000ffffffff
        return x


class MultiplicationMode(Enum):
    # Calculates (H - GY) @ x with one FMM pass
    REGULAR = 1
    # Calculates G @ x
    G_ONLY = 2
    # Calculates H @ x
    H_ONLY = 3
    # Calculates phi_a * H + G @ x with one FMM pass
    LOSSY = 4


class OctreeNode:
    def __init__(self, tree: Octree, nodeKey: int, level: int, minLevel: int, maxLevel: int):
        """
        :param tree: Octree the node belongs to
        :param nodeKey: Integer representing the bit-interleaved binary string of the cell
        :param level: Level of the cell in the octree (level 0 is the root)
        :param maxLevel: Maximum level in the octree
        """

        self.tree: Octree = tree

        self.levelIndex = 0

        self.parent: Optional[OctreeNode] = None
        self.children: [OctreeNode] = []
        self.childIndices: [int] = []
        self.nodeKey: int = nodeKey
        self.elementIds: np.ndarray = np.array([])
        self.level = level
        # de-interleave bits to get cell coordinates
        self.x = Morton.decode(nodeKey >> 2)
        self.y = Morton.decode(nodeKey >> 1)
        self.z = Morton.decode(nodeKey)
        self.center: np.ndarray = (np.asarray([self.x, self.y, self.z]) * 2.0 + 1) / (2 * (2 ** level)) * (
            self.tree.rootDiameter) + self.tree.minBound

        # neighbours are only initialised once the entire octree is built
        self.neighbours: Optional[OctreeNode] = None
        self.interactions: Optional[OctreeNode] = None

        # calculate nodes within the cell
        # all nodes between left and right are in the cell
        # left and right are the nodeKey shifted according to the octree level
        left = nodeKey << (3 * (Octree.MAXIMUM_NUM_LEVELS - level))
        right = (nodeKey + 1) << (3 * (Octree.MAXIMUM_NUM_LEVELS - level))
        # find start and end indices in the sorted node array
        start = np.searchsorted(tree.interleaved, left, 'left')
        end = np.searchsorted(tree.interleaved, right, 'right')
        # select matching nodes and store inside the octree node
        self.elementIds = np.sort(tree.indexArray[start:end])

        self.npnodes = len(self.elementIds) * tree.discMesh.numNodPerEl

        self.leaf: bool = False

        if level == maxLevel or (len(self.elementIds) <= self.tree.maxElementsPerCell and level >= minLevel):
            self.leaf = True

        if self.leaf:
            self.rhs = None
            self.xVec = None
            self.yVec = None
            self.xVec2 = None
            self.yVec2 = None
        else:
            for i in range(8):
                childNode = OctreeNode(tree, (nodeKey << 3) + i, level + 1, minLevel, maxLevel)
                if childNode.npnodes >= 1:
                    self.children.append(childNode)
                    self.childIndices.append(i)
                    childNode.levelIndex = self.tree.numLevelNodes[childNode.level]
                    self.tree.numLevelNodes[childNode.level] += 1
                childNode.parent = self
        self.tree.hierarchy[level][(self.x, self.y, self.z)] = self

        self.reset()

    def reset(self):
        """
        Resets the OctreeNode, so that a new calculation can be started.
        By default only clears coefficient data, but keeps caches. This is required in every matmul operation.
        Clearing the caches is only required if the frequency changes.
        :return:
        """
        if self.leaf:
            self.rhs = np.zeros(self.npnodes, dtype=complex)
            self.xVec = np.zeros(self.npnodes, dtype=complex)
            self.yVec = np.zeros(self.npnodes, dtype=complex)
            if self.tree.mode == MultiplicationMode.LOSSY:
                self.xVec2 = np.zeros(self.npnodes, dtype=complex)
                self.yVec2 = np.zeros(self.npnodes, dtype=complex)

    def __str__(self):
        return "[" + str(self.level) + "][" + str(self.x) + "," + str(self.y) + "," + str(self.z) + "]" + str(
            self.npnodes)

    def getChild(self, i) -> OctreeNode:
        return None if self.leaf else self.children[i]

    def getChildren(self) -> [OctreeNode]:
        return self.children

    def getParent(self) -> OctreeNode:
        return self.parent

    def getNeighbourList(self) -> [OctreeNode]:
        """
        Returns the neighbor list of the OctreeNode for the near field calculation.
        Neighbors include the OctreeNode itself.
        :return: List of OctreeNodes
        """
        if self.neighbours is None:
            self.neighbours = []
            for x in range(-1, 2):
                for y in range(-1, 2):
                    for z in range(-1, 2):
                        neighbourCoord = (self.x + x, self.y + y, self.z + z)
                        if neighbourCoord in self.tree.hierarchy[self.level]:
                            self.neighbours.append(self.tree.hierarchy[self.level][neighbourCoord])
        return self.neighbours

    def getInteractionList(self) -> [OctreeNode]:
        """
        Returns the interaction list of the OctreeNode for the M2L operator.
        :return: List of OctreeNodes
        """
        if self.interactions is None:
            if self.level <= 1:
                return []
            self.interactions = set()
            parentNeighbour: OctreeNode
            for parentNeighbour in self.getParent().getNeighbourList():
                c: OctreeNode
                for c in parentNeighbour.getChildren():
                    self.interactions.add(c)
            self.interactions = list(self.interactions.difference(self.getNeighbourList()))
        return self.interactions

    def P2MHelper(self, ngp, fun):
        """
        Iterate over all nodes in the elements of the cell and apply Gauss integration.
        :param ngp: Number of Gauss points per dimension (integer)
        :param fun: Function to apply on every node
            fun(pNodeId, localDofId, localPNodeId, GPcoord, nxVec_unit, Jdet, shapeFunc, intFunc, shapeFuncDeriv)
            pNodeId = global node index
            localDofId = local degree of freedom index (index of node in cell)
            localPNodeId = local node index (index of node in element)
            GPcoord = coordinates of the Gauss points
            nxVec_unit = normal vector
            shapeFunc = shape function
            intFunc = interpolation function
            shapeFuncDeriv = derivative of shape function
        """
        if self.npnodes > 0:
            shapeInt_dict = getAllShapeIntFunctions(self.tree.conf.conf, self.tree.contMesh.elementType, Octree.GP)
            shapeFunc, intFunc, shapeFuncDeriv = shapeInt_dict[ngp].values()

            localDofId = 0
            for elId in self.elementIds:
                elCoord = self.tree.contMesh.nodes[self.tree.contMesh.elements[elId]]
                GPcoord = np.matmul(shapeFunc, elCoord)
                nxVec_unit, Jdet = calcNvecJdet(calcJacobian(shapeFuncDeriv, elCoord), self.tree.conf.intExt)

                localPNodeId = 0
                for pNodeId in self.tree.discMesh.elements[elId]:
                    fun(pNodeId, localDofId, localPNodeId, GPcoord, nxVec_unit, Jdet, shapeFunc, intFunc,
                        shapeFuncDeriv)
                    localPNodeId += 1
                    localDofId += 1

    def P2Mrhs(self):
        ngp = 6

        def fun(pNodeId, _localDofId, localPNodeId, GPcoord, _nxVec_unit, Jdet, _shapeFunc, intFunc, _shapeFuncDeriv):
            z = toSphericalVec((GPcoord - self.center).reshape((-1, 3)))
            inmCache = FastInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z)
            factor = Octree.GP[ngp]['weight'] * Jdet * intFunc[:, localPNodeId] * self.tree.conf.sk * self.tree.flux[
                pNodeId]
            P2M_RHS_FLUX_kernel(self.tree.Mn[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level], inmCache.cache, factor)

        self.P2MHelper(ngp, fun)

        self.tree.skipM2L[self.level][self.levelIndex] = (np.max(self.tree.Mn[self.level][self.levelIndex]) == 0 and np.min(self.tree.Mn[self.level][self.levelIndex]) == 0)

    def P2M(self):
        ngp = 6

        def fun(pNodeId, localDofId, localPNodeId, GPcoord, nxVec_unit, Jdet, _shapeFunc, intFunc, _shapeFuncDeriv):
            z = toSphericalVec((GPcoord - self.center).reshape((-1, 3)))
            a = Octree.GP[ngp]['weight'] * Jdet * intFunc[:, localPNodeId]
            b = self.tree.conf.sk * self.tree.admittance[pNodeId]
            if self.tree.mode == MultiplicationMode.REGULAR:
                inmDCache = FastDerivInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z, nxVec_unit)
                if self.tree.admittance[pNodeId] != 0:
                    inmCache = FastInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z)
                    P2M_ADM_kernel(self.xVec, localDofId, self.tree.Mn[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                   inmCache.cache, inmDCache.cache, a, b)
                else:
                    P2M_FLUX_kernel(self.xVec, localDofId, self.tree.Mn[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                    inmDCache.cache, a)
            elif self.tree.mode == MultiplicationMode.H_ONLY:
                inmDCache = FastDerivInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z, nxVec_unit)
                P2M_FLUX_kernel(self.xVec, localDofId, self.tree.Mn[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                inmDCache.cache, a)
            elif self.tree.mode == MultiplicationMode.G_ONLY:
                inmCache = FastInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z)
                P2M_ADM2_kernel(self.xVec, localDofId, self.tree.Mn[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                inmCache.cache, a, 1)
            elif self.tree.mode == MultiplicationMode.LOSSY:
                inmDCache = FastDerivInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z, nxVec_unit)
                inmCache = FastInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z)
                P2M_FLUX_kernel(self.xVec, localDofId, self.tree.Mn[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                inmDCache.cache, a)
                P2M_ADM2_kernel(self.xVec2, localDofId, self.tree.Mn2[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                inmCache.cache, a, 1)

        self.P2MHelper(ngp, fun)

        self.tree.skipM2L[self.level][self.levelIndex] = (np.max(self.tree.Mn[self.level][self.levelIndex]) == 0 and np.min(self.tree.Mn[self.level][self.levelIndex]) == 0)

    def M2M(self):
        for i in range(len(self.children)):
            child: OctreeNode = self.children[i]
            if np.max(self.tree.Mn[child.level][child.levelIndex]) == 0 and np.min(self.tree.Mn[child.level][child.levelIndex]) == 0:
                continue

            inmCache = self.tree.cache["tree"]["Inm"][self.level][self.childIndices[i]].cache

            M2M_kernel(self.tree.Mn[self.level][self.levelIndex], self.tree.Mn[child.level][child.levelIndex], self.tree.wigner.wnm, self.tree.maxExpansionOrder,
                       self.tree.expansionOrders[self.level], self.tree.expansionOrders[self.level + 1],
                       inmCache)
            if self.tree.mode == MultiplicationMode.LOSSY:
                M2M_kernel(self.tree.Mn2[self.level][self.levelIndex], self.tree.Mn2[child.level][child.levelIndex], self.tree.wigner.wnm, self.tree.maxExpansionOrder,
                           self.tree.expansionOrders[self.level], self.tree.expansionOrders[self.level + 1],
                           inmCache)

        self.tree.skipM2L[self.level][self.levelIndex] = (np.max(self.tree.Mn[self.level][self.levelIndex]) == 0 and np.min(self.tree.Mn[self.level][self.levelIndex]) == 0)
        if self.tree.mode == MultiplicationMode.LOSSY:
            self.tree.skipM2L[self.level][self.levelIndex] = self.tree.skipM2L[self.level][self.levelIndex] and (
                    np.max(self.tree.Mn2[self.level][self.levelIndex]) == 0 and np.min(self.tree.Mn2[self.level][self.levelIndex]) == 0)

    def M2L_BuildCache(self):
        i = 0
        for inter in self.getInteractionList():
            rvec = self.center - inter.center
            rvecSph = toSphericalVec(rvec).flatten()
            rvecSphKey = (rvecSph * 1000000).astype(int)
            rvecSphKey = (rvecSphKey[0], rvecSphKey[1], rvecSphKey[2])

            if rvecSphKey not in self.tree.cache["M2L"]:
                globalM2LCacheIndex = self.tree.cache["M2L"]["N"]
                onmCache = FastOnm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, rvecSph).cache
                self.tree.cache["M2L"][rvecSphKey] = globalM2LCacheIndex
                self.tree.cache["M2L"]["ONM"].append(onmCache)
                self.tree.cache["M2L"]["N"] += 1
            else:
                globalM2LCacheIndex = self.tree.cache["M2L"][rvecSphKey]
            self.tree.interactionCacheIndices[self.level][self.levelIndex, i] = globalM2LCacheIndex
            i += 1
        self.tree.onmCache = np.asarray(self.tree.cache["M2L"]["ONM"])

    @staticmethod
    @njit(cache=True, nogil=True)
    def M2L_Lossy_numba(Ln, Mn, Ln2, Mn2, wnm, maxExpansionOrder, expansionOrder, onmCache, levelIndex, interactionLength, interactionIndices, skipM2L, M2L_index):
        for i in prange(interactionLength):
            interIndex = interactionIndices[i]
            if skipM2L[interIndex] == 0:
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

                        Ln[levelIndex, m + n * (n + 1)] += ctmp
                        Ln2[levelIndex, m + n * (n + 1)] += ctmp2

    @staticmethod
    @njit(cache=True, nogil=True)
    def M2L_numba(Ln, Mn, wnm, maxExpansionOrder, expansionOrder, onmCache, levelIndex, interactionLength, interactionIndices, skipM2L, M2L_index):
        for i in prange(interactionLength):
            interIndex = interactionIndices[i]
            if skipM2L[interIndex] == 0:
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

                        Ln[levelIndex, m + n * (n + 1)] += ctmp

    def M2L(self):
        """i = 0
        if self.tree.mode == MultiplicationMode.LOSSY:
            for inter in self.getInteractionList():
                if not self.tree.skipM2L[self.level][inter.levelIndex]:
                    onmCache = self.tree.cache["M2L"]["ONM"][self.tree.interactionCacheIndices[self.level][self.levelIndex, i]]
                    M2L_Lossy_kernel(self.tree.Ln[self.level][self.levelIndex], self.tree.Mn[inter.level][inter.levelIndex], self.tree.Ln2[self.level][self.levelIndex],
                                     self.tree.Mn2[inter.level][inter.levelIndex], self.tree.wigner.wnm, self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                                     onmCache)

                i += 1
        else:
            for inter in self.getInteractionList():
                if not self.tree.skipM2L[self.level][inter.levelIndex]:
                    onmCache = self.tree.cache["M2L"]["ONM"][self.tree.interactionCacheIndices[self.level][self.levelIndex, i]]
                    M2L_kernel(self.tree.Ln[self.level][self.levelIndex], self.tree.Mn[inter.level][inter.levelIndex], self.tree.wigner.wnm, self.tree.maxExpansionOrder,
                               self.tree.expansionOrders[self.level], onmCache)
                i += 1"""

        if self.tree.mode == MultiplicationMode.LOSSY:
            OctreeNode.M2L_Lossy_numba(self.tree.Ln[self.level], self.tree.Mn[self.level], self.tree.Ln2[self.level], self.tree.Mn2[self.level], self.tree.wigner.wnm,
                                       self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level], self.tree.onmCache, self.levelIndex,
                                       self.tree.interactionLengths[self.level][self.levelIndex], self.tree.interactionIndices[self.level][self.levelIndex],
                                       self.tree.skipM2L[self.level], self.tree.interactionCacheIndices[self.level][self.levelIndex])
        else:
            OctreeNode.M2L_numba(self.tree.Ln[self.level], self.tree.Mn[self.level], self.tree.wigner.wnm,
                                 self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level], self.tree.onmCache, self.levelIndex,
                                 self.tree.interactionLengths[self.level][self.levelIndex], self.tree.interactionIndices[self.level][self.levelIndex],
                                 self.tree.skipM2L[self.level], self.tree.interactionCacheIndices[self.level][self.levelIndex])

    def L2L(self):
        if np.max(self.tree.Ln[self.level][self.levelIndex]) == 0 and np.min(self.tree.Ln[self.level][self.levelIndex]) == 0:
            if self.tree.mode == MultiplicationMode.LOSSY:
                if np.max(self.tree.Ln2[self.level][self.levelIndex]) == 0 and np.min(self.tree.Ln2[self.level][self.levelIndex]) == 0:
                    return
            else:
                return

        for i in range(len(self.children)):
            child: OctreeNode = self.children[i]
            inmCache = self.tree.cache["tree"]["Inm"][self.level][self.childIndices[i]].cache

            L2L_kernel(self.tree.Ln[self.level][self.levelIndex], self.tree.Ln[child.level][child.levelIndex], self.tree.wigner.wnm, self.tree.maxExpansionOrder,
                       self.tree.expansionOrders[self.level], self.tree.expansionOrders[self.level + 1],
                       inmCache)
            if self.tree.mode == MultiplicationMode.LOSSY:
                L2L_kernel(self.tree.Ln2[self.level][self.levelIndex], self.tree.Ln2[child.level][child.levelIndex], self.tree.wigner.wnm, self.tree.maxExpansionOrder,
                           self.tree.expansionOrders[self.level], self.tree.expansionOrders[self.level + 1],
                           inmCache)

    def L2P(self):
        if np.max(self.tree.Ln[self.level][self.levelIndex]) == 0 and np.min(self.tree.Ln[self.level][self.levelIndex]) == 0:
            if self.tree.mode == MultiplicationMode.LOSSY:
                if np.max(self.tree.Ln2[self.level][self.levelIndex]) == 0 and np.min(self.tree.Ln2[self.level][self.levelIndex]) == 0:
                    return
            else:
                return
        localDofId = 0
        for elId in self.elementIds:
            localPNodeId = 0
            for pNodeId in self.tree.discMesh.elements[elId]:
                z = toSphericalVec(self.tree.discMesh.nodes[pNodeId] - self.center)
                inmCache = FastInm(2 * self.tree.maxExpansionOrder, self.tree.conf.k, z)

                L2P_kernel(self.yVec, localDofId, self.tree.Ln[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level], self.tree.conf.k,
                           inmCache.cache)
                if self.tree.mode == MultiplicationMode.LOSSY:
                    L2P_kernel(self.yVec2, localDofId, self.tree.Ln2[self.level][self.levelIndex], self.tree.maxExpansionOrder, self.tree.expansionOrders[self.level],
                               self.tree.conf.k, inmCache.cache)

                localPNodeId += 1
                localDofId += 1


@njit(cache=True, nogil=True)
def P2M_RHS_FLUX_kernel(Mn, maxExpansionOrder, expansionOrder, inmCache, factor):
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            tmp = factor * np.conj(inmCache[n, maxExpansionOrder * 2 + m, :])
            Mn[m + n * (n + 1)] -= np.sum(tmp, axis=0)


@njit(cache=True, nogil=True)
def P2M_ADM_kernel(xVec, localDofId, Mn, maxExpansionOrder, expansionOrder, inmCache, inmDCache, a, b):
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            inmD = inmDCache[n, maxExpansionOrder * 2 + m]
            inm = inmCache[n, maxExpansionOrder * 2 + m]
            tmp = a * (b * np.conj(inm) * xVec[localDofId] - inmD * xVec[0])
            Mn[m + n * (n + 1)] -= np.sum(tmp, axis=0)


@njit(cache=True, nogil=True)
def P2M_ADM2_kernel(xVec, localDofId, Mn, maxExpansionOrder, expansionOrder, inmCache, a, b):
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            inm = inmCache[n, maxExpansionOrder * 2 + m]
            tmp = a * (b * np.conj(inm) * xVec[localDofId])
            Mn[m + n * (n + 1)] -= np.sum(tmp, axis=0)


@njit(cache=True, nogil=True)
def P2M_FLUX_kernel(xVec, localDofId, Mn, maxExpansionOrder, expansionOrder, inmDCache, c):
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            inmD = inmDCache[n, maxExpansionOrder * 2 + m]
            tmp = inmD * c * xVec[localDofId]
            Mn[m + n * (n + 1)] += np.sum(tmp, axis=0)


@njit(cache=True, nogil=True)
def L2P_kernel(yVec, localDofId, Ln, maxExpansionOrder, expansionOrder, k, inmCache):
    ctmp = 0 + 0j
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            itmp = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
            ctmp += (2.0 * n + 1.0) * itmp * Ln[m + n * (n + 1)]
    yVec[localDofId] += ctmp * 1j * k * 1.0 / (4.0 * np.pi)


@njit(cache=True, nogil=True)
def M2M_kernel(Mn, childMn, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache):
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            ctmp = 0 + 0j
            for n1 in range(0, childExpansionOrder + 1):
                for m1 in range(-n1, n1 + 1):
                    pn1 = (-1) ** (m1 % 2)
                    kStart = max(abs(m + m1), abs(n - n1))
                    offset = (n1 + n - kStart) % 2
                    factor = (2.0 * n1 + 1.0) * pn1 * childMn[-m1 + n1 * (n1 + 1)]
                    for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                        ctmp += wnm[n][n1][m + maxExpansionOrder][
                                    m1 + maxExpansionOrder][k] * inmCache[k, maxExpansionOrder * 2 - m - m1, 0] * factor
            Mn[m + n * (n + 1)] += ctmp


@njit(cache=True, nogil=True)
def L2L_kernel(Ln, childLn, wnm, maxExpansionOrder, expansionOrder, childExpansionOrder, inmCache):
    for n in range(0, childExpansionOrder + 1):
        for m in range(-n, n + 1):
            ctmp = 0 + 0j
            pn1 = (-1) ** (m % 2)
            for n1 in range(0, expansionOrder + 1):
                for m1 in range(-n1, n1 + 1):
                    kStart = max(abs(m - m1), abs(n - n1))
                    offset = (n1 + n - kStart) % 2
                    factor = Ln[m1 + n1 * (n1 + 1)] * (2.0 * n1 + 1.0) * pn1
                    for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                        ctmp += wnm[n1][n][m1 + maxExpansionOrder][
                                    -m + maxExpansionOrder][k] * inmCache[k, maxExpansionOrder * 2 + m - m1, 0] * factor

            childLn[m + n * (n + 1)] += ctmp


@njit(cache=True, nogil=True)
def M2L_kernel(Ln, interMn, wnm, maxExpansionOrder, expansionOrder, onmCache):
    for n in range(0, expansionOrder + 1):
        for m in range(-n, n + 1):
            ctmp = 0 + 0j
            for n1 in range(0, expansionOrder + 1):
                for m1 in range(-n1, n1 + 1):
                    pn1 = (-1) ** ((m1 + m) % 2)
                    # for l in range(abs(n - n1), n + n1 + 1):
                    #     if (((n1 + n - l) % 2) == 0) and (l >= abs(m + m1)):
                    #          ctmp += ...
                    # the condition if (((n1 + n - l) % 2) == 0) and (l >= abs(m + m1))
                    # can be directly done in the loop range
                    # the start is changed from abs(n-n1) to max(abs(m+m1), abs(n-n1))
                    # to ensure l >= abs(m + m1) is fulfilled
                    # the step is changed to 2 to satisfy ((n1 + n - l) % 2) == 0
                    # finally, an offset of 1 must be added
                    # in case the start does not already satisfy ((n1 + n - l) % 2) == 0
                    kStart = max(abs(m + m1), abs(n - n1))
                    offset = (n1 + n - kStart) % 2
                    factor = (2 * n1 + 1) * pn1 * interMn[m1 + n1 * (n1 + 1)]
                    for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                        ctmp += wnm[n1][n][m1 + maxExpansionOrder][
                                    m + maxExpansionOrder][k] * onmCache[k, maxExpansionOrder * 2 + m + m1, 0] * factor

            Ln[m + n * (n + 1)] += ctmp


@njit(cache=True, nogil=True)
def M2L_Lossy_kernel(Ln, interMn, Ln2, interMn2, wnm, maxExpansionOrder, expansionOrder, onmCache):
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
                        add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[k, maxExpansionOrder * 2 + m + m1, 0] * factor

                        ctmp += interMn[m1 + n1 * (n1 + 1)] * add
                        ctmp2 += interMn2[m1 + n1 * (n1 + 1)] * add

            Ln[m + n * (n + 1)] += ctmp
            Ln2[m + n * (n + 1)] += ctmp2


class OctreeParams:
    def __init__(self, maxElementsPerCell=64, minLevel=2, maxLevel=4, expansionOrder=None, c0=5.0, maxK=1 + 1j):
        """
        Creates an OctreeParams object that can be used to define optional parameters for the octree generation.
        :param maxElementsPerCell: If an octree cell contains more elements, it will be split into eight children.
        :param minLevel: Lower bound for leaf level. At least level 2 is required to have far field interactions.
        :param maxLevel: Upper bound for leaf level.
        :param expansionOrder: Manually define expansion order. Can be a scalar int, a sequence of ints or a function that takes the level and returns the expansionOrder
        :param c0: Parameter used to adaptively determine the expansion order. Higher values mean higher expansion orders. (6.73 in Liu2009)
        :param maxK: Maximum wave number for which the octree is used. This is required to adaptively determine the maximum required expansion order. (6.73 in Liu2009)
        """
        self.maxElementsPerCell = maxElementsPerCell
        self.minLevel = minLevel
        self.maxLevel = maxLevel
        self.expansionOrder = expansionOrder
        self.maxK = maxK
        self.c0 = c0


class Octree(scipy.sparse.linalg.LinearOperator):
    MAXIMUM_NUM_LEVELS = 21  # 64 bit can contain 21 3-tuples
    TOLERANCE = 1e-16  # ensures no nodes are at the domain of the unit cube
    GP = getAllGaussPoints()

    def __init__(self, conf, contMesh, discMesh, veloIdx, admIdx, lossy: bool = False, params: OctreeParams = None):
        self.A = None
        if params is None:
            params = OctreeParams()

        self.lossy = lossy
        self.mode = MultiplicationMode.LOSSY if lossy else MultiplicationMode.REGULAR

        self.maxElementsPerCell = params.maxElementsPerCell
        self.minLevel = params.minLevel
        self.maxLevel = params.maxLevel
        self.cache = None

        self.conf: Conf = Conf(conf)
        self.contMesh = ContMesh(contMesh)
        self.discMesh = DiscMesh(discMesh)

        size = self.discMesh.numElements * self.discMesh.numNodPerEl
        super().__init__(complex, (size, size))

        self.minBound: np.ndarray = np.zeros(3)
        self.maxBound: np.ndarray = np.zeros(3)
        self.rootDiameter = 0
        self.meshCenter: np.ndarray = np.zeros(3)

        self.interleaved = self.createBitInterleaved()
        self.indexArray = np.argsort(self.interleaved)
        self.interleaved = self.interleaved[self.indexArray]
        self.veloIdx = veloIdx
        self.admIdx = admIdx

        self.b = np.zeros(self.discMesh.numNodes, dtype=complex)
        self.x = np.zeros(self.discMesh.numNodes, dtype=complex)
        self.y = np.zeros(self.discMesh.numNodes, dtype=complex)
        self.wigner: Wigner = Wigner(0)

        self.flux = np.zeros(self.discMesh.numNodes, dtype=float)
        self.admittance = np.zeros(self.discMesh.numNodes, dtype=complex)

        # initialise hierarchy before creating the nodes
        self.hierarchy = [{} for _ in range(self.maxLevel + 1)]
        self.clusters = [[] for _ in range(self.maxLevel + 1)]
        self.expansionOrders = np.ones(self.maxLevel + 1, dtype=int)
        self.numLevelNodes = [0 for _ in range(self.maxLevel + 1)]
        if params.expansionOrder is None:
            for i in range(self.maxLevel + 1):
                # (6.73 in Liu2009)
                D = self.rootDiameter / (2 ** i)
                self.expansionOrders[i] = int(params.maxK * D + params.c0 * np.log(params.maxK * D + np.pi))
        else:
            # constant expansion order
            if isinstance(params.expansionOrder, int):
                self.expansionOrders *= params.expansionOrder
            # function as expansion order
            elif callable(params.expansionOrder):
                for i in range(self.maxLevel + 1):
                    self.expansionOrders[i] = params.expansionOrder(i)
            # iterable as expansion order
            else:
                i = 0
                for o in iter(params.expansionOrder):
                    self.expansionOrders[i] = o
                    i += 1
                    # if too many valuse are specified, stop
                    if i == len(self.expansionOrders):
                        break
                # if too few values are specified, fill the remaining levels with the last specified value
                while i < self.maxLevel + 1:
                    self.expansionOrders[i] = self.expansionOrders[i - 1]
                    i += 1

        # the first two levels do not have far field interactions
        self.expansionOrders[0:2] = 0

        self.root = OctreeNode(self, 0, 0, self.minLevel, self.maxLevel)
        self.numLevelNodes[0] = 1  # root node
        self.nearField = {}
        self.clusters[0] = [self.root]

        tmpMaxLevel = 0
        self.solverIterations = 0
        for i in range(1, self.maxLevel + 1):
            for cluster in self.clusters[i - 1]:
                for child in cluster.getChildren():
                    self.clusters[i].append(child)
                    tmpMaxLevel = max(tmpMaxLevel, i)

        # resize to max level
        self.maxLevel = tmpMaxLevel
        self.hierarchy = [self.hierarchy[i] for i in range(self.maxLevel + 1)]
        self.clusters = [self.clusters[i] for i in range(self.maxLevel + 1)]
        self.numLevelNodes = [self.numLevelNodes[i] for i in range(self.maxLevel + 1)]
        self.expansionOrders = self.expansionOrders[0:self.maxLevel + 1]
        self.maxExpansionOrder = np.max(self.expansionOrders)
        print("The following expansion orders will be used:")
        for i in range(2, len(self.expansionOrders)):
            print("Level " + str(i) + ": " + str(self.expansionOrders[i]))

        self.wigner = Wigner(self.maxExpansionOrder)

        self.lhsFactor = None
        self.rhsFactor = None
        self.phi_a = None

        self.interactionIndices = []
        self.interactionLengths = []
        self.interactionCacheIndices = []
        self.onmCache: np.ndarray = np.zeros(1)
        self.neighborIndices = []
        self.neighborLengths = []
        self.childIndices = []
        self.childLengths = []
        self.parentIndices = []
        self.skipM2L: [np.ndarray] = [np.zeros(1) for _ in range(self.maxLevel + 1)]
        self.Mn: [np.ndarray] = [np.zeros(1) for _ in range(self.maxLevel + 1)]
        self.Ln: [np.ndarray] = [np.zeros(1) for _ in range(self.maxLevel + 1)]
        self.Mn2: [np.ndarray] = [np.zeros(1) for _ in range(self.maxLevel + 1)]
        self.Ln2: [np.ndarray] = [np.zeros(1) for _ in range(self.maxLevel + 1)]
        for i in range(0, self.maxLevel + 1):
            nodesOnLevel = self.numLevelNodes[i]
            self.interactionIndices.append(np.zeros((nodesOnLevel, 189), dtype=int))
            self.interactionCacheIndices.append(np.zeros((nodesOnLevel, 189), dtype=int))
            self.interactionLengths.append(np.zeros(nodesOnLevel, dtype=int))

            self.neighborIndices.append(np.zeros((nodesOnLevel, 27), dtype=int))
            self.neighborLengths.append(np.zeros(nodesOnLevel, dtype=int))

            self.childIndices.append(np.zeros((nodesOnLevel, 8), dtype=int))
            self.childLengths.append(np.zeros(nodesOnLevel, dtype=int))

            self.parentIndices.append(np.zeros(nodesOnLevel, dtype=int))

        self.resetCoefficientMatrices()

        def initDataArrays(node: OctreeNode):
            level = node.level
            levelIndex = node.levelIndex
            other: OctreeNode
            j = 0
            for other in node.getInteractionList():
                self.interactionIndices[level][levelIndex, j] = other.levelIndex
                j += 1
            self.interactionLengths[level][levelIndex] = j

            j = 0
            for other in node.getNeighbourList():
                self.neighborIndices[level][levelIndex, j] = other.levelIndex
                j += 1
            self.neighborLengths[level][levelIndex] = j

            j = 0
            for other in node.getChildren():
                self.childIndices[level][levelIndex, j] = other.levelIndex
                j += 1
            self.childLengths[level][levelIndex] = j

            self.parentIndices[level][levelIndex] = node.parent.levelIndex if node.parent is not None else -1

        self.iterate(initDataArrays)

    def resetCoefficientMatrices(self):
        i: int
        for i in range(0, self.maxLevel + 1):
            if i >= 2:
                coeffMatrixSize = (self.numLevelNodes[i], (self.expansionOrders[i] + 1) ** 2)
                self.Mn[i] = np.zeros(coeffMatrixSize, dtype=complex)
                self.Ln[i] = np.zeros(coeffMatrixSize, dtype=complex)
                if self.lossy:
                    self.Mn2[i] = np.zeros(coeffMatrixSize, dtype=complex)
                    self.Ln2[i] = np.zeros(coeffMatrixSize, dtype=complex)

                self.skipM2L[i] = np.zeros(self.numLevelNodes[i])

    def resetAllNodes(self):
        self.resetCoefficientMatrices()

        def func_resetNodes(node: OctreeNode):
            node.reset()

        self.iterate(func_resetNodes, downward=False)

    def initCaches(self):
        self.cache = {
            "tree": {},
            "M2L": {
                "ONM": [],
                "N": 0
            },
        }

        self.resetAllNodes()

        # there are only 8 different parent child relations per octree level
        # for their spherical distance vectors, rho only depends on the octree level
        # the angles theta and phi only depend on the child index
        rho = []
        # sign of theta angle
        theta = [-1, 1, -1, 1, -1, 1, -1, 1]
        # phi angles in degrees
        phi = [-135, -135, 135, 135, -45, -45, 45, 45]

        for i in range(0, self.maxLevel + 1):
            # the spherical distance is the diagonal of one quarter of the parent box length
            rho.append(((self.rootDiameter / 4.0) ** 2 * 3) ** 0.5 / (2 ** i))

        # calculate theta angles
        # theta = arccos(z/r)
        # all box lengths are equal, so x=y=z
        # r = sqrt(z^2*3)
        # z/r = sqrt(3)/3
        theta = list(np.arccos(np.asarray(theta) * 3.0 ** 0.5 / 3.0))
        phi = list(np.asarray(phi) * np.pi / 180)

        self.cache["tree"]["rho"] = rho
        self.cache["tree"]["theta"] = theta
        self.cache["tree"]["phi"] = phi

        # cache Inm for the spherical distance vectors
        # this results in 8 Inm caches per level and removes the need to calculate Inm in M2M and L2L
        m2mCache = []
        for i in range(0, self.maxLevel + 1):
            levelCache = []
            for j in range(8):
                rvecSph = np.asarray((rho[i], theta[j], phi[j]))
                levelCache.append(FastInm(2 * self.maxExpansionOrder, self.conf.k, rvecSph))
            m2mCache.append(levelCache)
        self.cache["tree"]["Inm"] = m2mCache

    def iterate(self, func, minLevel=0, downward=True, parallel=False):
        if parallel:
            def iterateNode(node: OctreeNode):
                func(node)

            def iterateLevel(level):
                joblib.Parallel(n_jobs=8, prefer="threads")(joblib.delayed(iterateNode)(node) for node in self.clusters[level])
        else:
            def iterateLevel(level):
                node: OctreeNode
                for node in self.clusters[level]:
                    func(node)

        if downward:
            for i in range(minLevel, len(self.hierarchy)):
                iterateLevel(i)

        else:
            for i in range(len(self.hierarchy) - 1, minLevel - 1, -1):
                iterateLevel(i)

    def createBitInterleaved(self) -> np.ndarray:
        def partitionBits(x: int) -> int:
            return Morton.encode(x)

        def interleaveSingle(vec3: np.ndarray) -> int:
            return (partitionBits(vec3[0])) << 2 | (partitionBits(vec3[1]) << 1) | (partitionBits(vec3[2]))

        meshMin = np.min(self.contMesh.elcenterpoint, axis=0)
        meshMax = np.max(self.contMesh.elcenterpoint, axis=0)
        meshDimensions = meshMax - meshMin
        self.meshCenter = meshMin + meshDimensions / 2
        self.rootDiameter = np.max(meshDimensions, axis=0)

        self.minBound = self.meshCenter - self.rootDiameter * 0.5
        self.maxBound = self.meshCenter + self.rootDiameter * 0.5

        size = self.rootDiameter + Octree.TOLERANCE
        normalized = (self.contMesh.elcenterpoint - self.minBound) / size + Octree.TOLERANCE / 2
        integer = (normalized * ((2 ** Octree.MAXIMUM_NUM_LEVELS) - 1)).astype(np.longlong)
        interleaved = np.apply_along_axis(interleaveSingle, axis=1, arr=integer)
        return interleaved

    def setupLossy(self, lhsFactor, rhsFactor, phi_a):
        self.lhsFactor = lhsFactor
        self.rhsFactor = rhsFactor
        self.phi_a = phi_a
        self.setup()

    def setup(self):
        # update Conf wrapper
        # the conf dictionary inside the Conf wrapper is changed,
        # but the Conf wrapper must be updated to contain these changes
        self.conf = Conf(self.conf.conf)

        self.initCaches()
        self.iterate(OctreeNode.M2L_BuildCache)

        self.flux = np.zeros(self.discMesh.numNodes, dtype=float)
        self.admittance = np.zeros(self.discMesh.numNodes, dtype=complex)
        self.flux[self.veloIdx] = self.conf.vBC
        self.admittance[self.admIdx] = self.conf.YBC

        # init b and x
        self.b = np.zeros(self.discMesh.numNodes, dtype=complex)
        self.x = np.zeros(self.discMesh.numNodes, dtype=complex)

        self.buildOperators()

        # get rhs
        def func_getRhs(node: OctreeNode):
            if node.leaf:
                localPNodeId = 0
                for element in node.tree.discMesh.elements[node.elementIds]:
                    for pNodeId in element:
                        self.b[pNodeId] = node.rhs[localPNodeId]
                        localPNodeId += 1

        if not self.lossy:
            self.iterate(func_getRhs)
        else:
            self.b = self.mulG(self.rhsFactor)

    def buildOperators(self):
        self.resetAllNodes()
        # With self.lossy == True, the right hand side is directly computed in Octree.setup() with a matrix vector multiplication using the FMM.
        if not self.lossy:
            self.buildNearField()
            self.upwardRhs()
            self.sideward()
            self.downward()
            self.saveIntoRhs()

    def buildNearField(self):
        singNumGP_1D = 36
        shapeInt_dict = getAllShapeIntFunctions(self.conf.conf, self.contMesh.elementType, Octree.GP)

        data, i, j = [], [], []
        rhs = np.zeros(self.discMesh.numNodes, dtype=complex)

        def func_buildNearField(node: OctreeNode):
            neighbor: OctreeNode
            for neighbor in node.getNeighbourList():
                if not node.leaf and not neighbor.leaf:
                    # No near-field interaction
                    continue
                for cElId in node.elementIds:
                    m = 0
                    for cPNodeId in self.discMesh.elements[cElId]:
                        cPNode = self.discMesh.nodes[cPNodeId]
                        nel: np.ndarray
                        for nElId in neighbor.elementIds:
                            isSingular, DOF = singularityCheck(self.discMesh.elements[nElId], cPNodeId)
                            if isSingular:
                                g_el, h_el, c_el = singularIntegration(self.contMesh.contMesh, self.conf.conf, cPNode,
                                                                       nElId, DOF,
                                                                       Octree.GP[singNumGP_1D])

                                h_el[m] += 0.5
                            else:
                                g_el, h_el, c_el = regularIntegration(self.contMesh.contMesh, self.conf.conf, cPNode,
                                                                      nElId,
                                                                      Octree.GP,
                                                                      shapeInt_dict)

                            k = 0
                            for nPNodeId in self.discMesh.elements[nElId]:
                                i.append(cPNodeId)
                                j.append(nPNodeId)
                                if self.mode == MultiplicationMode.G_ONLY:
                                    data.append(-g_el[k])
                                    rhs[cPNodeId] -= g_el[k] * self.flux[nPNodeId]
                                elif self.mode == MultiplicationMode.H_ONLY:
                                    data.append(h_el[k])
                                elif self.mode == MultiplicationMode.REGULAR:
                                    data.append(h_el[k] - self.conf.sk * g_el[k] * self.admittance[nPNodeId])
                                    rhs[cPNodeId] -= self.conf.sk * g_el[k] * self.flux[nPNodeId]
                                k += 1
                        m += 1

        self.iterate(func_buildNearField, downward=True)
        # TODO: sparse matrix type (compressed)
        self.nearField[self.mode] = sparse.coo_matrix((data, (i, j)), shape=(self.discMesh.numNodes, self.discMesh.numNodes),
                                                      dtype=complex)

        def saveRhsInLeaves(leaf: OctreeNode):
            if leaf.leaf:
                leaf.rhs = leaf.rhs + rhs[leaf.tree.discMesh.elements[leaf.elementIds].flatten()]

        if not self.lossy:
            self.iterate(saveRhsInLeaves, downward=True)

    def upwardRhs(self):
        def func_upwardRhs(node: OctreeNode):
            if node.leaf:
                node.P2Mrhs()
            else:
                node.M2M()

        self.iterate(func_upwardRhs, minLevel=2, downward=False)

    def upward(self):
        def func_upward(node: OctreeNode):
            if node.leaf:
                node.P2M()
            else:
                node.M2M()

        self.iterate(func_upward, minLevel=2, downward=False)

    def sideward(self):
        def func_sideward(node: OctreeNode):
            if node.level >= 2:
                node.M2L()

        self.iterate(func_sideward, minLevel=2, downward=True, parallel=True)

    def downward(self):
        def func_downward(node: OctreeNode):
            if node.level >= 2:
                if node.leaf:
                    node.L2P()
                else:
                    node.L2L()

        self.iterate(func_downward, minLevel=2, downward=True)

    def saveIntoRhs(self):
        def func_saveIntoRhs(node: OctreeNode):
            if node.leaf:
                node.rhs += node.yVec
                node.yVec = np.zeros_like(node.yVec, dtype=complex)

        self.iterate(func_saveIntoRhs, minLevel=2, downward=True)

    def mulVector(self, x):
        """
        Uses the FMM to perform a matrix vector multiplication.
        The matrix depends on self.mode.
        :param x: vector
        :return: resulting vector
        """

        def func_copyX(node: OctreeNode):
            if node.leaf:
                node.xVec = x[self.discMesh.elements[node.elementIds].flatten()]

        def func_combineY(node: OctreeNode):
            if node.leaf:
                y[self.discMesh.elements[node.elementIds].flatten()] += node.yVec

        self.resetAllNodes()
        self.iterate(func_copyX, minLevel=2)
        self.upward()
        self.sideward()
        self.downward()
        if self.mode not in self.nearField:
            self.buildNearField()
        y = self.nearField[self.mode] @ x

        self.iterate(func_combineY, minLevel=2)
        return y

    def mulH(self, x):
        """
        Uses the FMM to calculate H @ x.
        :param x: vector
        :return: resulting vector
        """
        self.mode = MultiplicationMode.H_ONLY
        return self.mulVector(x)

    def mulG(self, x):
        """
        Uses the FMM to calculate G @ x.
        :param x: vector
        :return: resulting vector
        """
        self.mode = MultiplicationMode.G_ONLY
        return -self.mulVector(x)

    def mulRegular(self, x):
        """
        Uses the FMM to calculate H - (G @ Y) @ x.
        This multiplication is used by the iterative solver to calculate p.
        :param x: vector
        :return: resulting vector
        """
        self.mode = MultiplicationMode.REGULAR
        return self.mulVector(x)

    def mulLossy(self, x):
        """
        Uses the FMM to calculate (phi_a * H_a + G_a @ lhsFactor) @ x.
        This multiplication is used by the iterative solver to calculate p_a.
        :param x: vector
        :return: resulting vector
        """
        x2 = self.lhsFactor @ x

        def func_copyX(node: OctreeNode):
            if node.leaf:
                idx = self.discMesh.elements[node.elementIds].flatten()
                node.xVec = x[idx]
                node.xVec2 = x2[idx]

        def func_combineY(node: OctreeNode):
            if node.leaf:
                idx = self.discMesh.elements[node.elementIds].flatten()
                y[idx] += node.yVec
                y2[idx] += node.yVec2

        self.mode = MultiplicationMode.LOSSY
        self.resetAllNodes()
        self.iterate(func_copyX, minLevel=2)
        self.upward()
        self.sideward()
        self.downward()

        self.mode = MultiplicationMode.H_ONLY
        if self.mode not in self.nearField:
            self.buildNearField()
        y = self.nearField[self.mode] @ x

        self.mode = MultiplicationMode.G_ONLY
        if self.mode not in self.nearField:
            self.buildNearField()
        y2 = self.nearField[self.mode] @ x2

        self.iterate(func_combineY, minLevel=2)
        return self.phi_a * y - y2

    def _matvec(self, x):
        """
        This function overrides the matrix vector multiplication (from LinearOperator).
        This function will be used by the iterative solver to calculate p.
        :param x: vector
        :return: resulting vector
        """
        self.solverIterations += 1
        print("solverIterations = " + str(self.solverIterations))

        if self.lossy:
            return self.mulLossy(x)
        else:
            return self.mulRegular(x)

    def solve(self):
        self.solverIterations = 0
        self.x = np.zeros(self.discMesh.numNodes, dtype=complex)
        solved = scipy.sparse.linalg.gmres(self, self.b, maxiter=500, restart=500, tol=10 ** -8, atol=10 ** -8)
        self.x = solved[0]
