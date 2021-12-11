from __future__ import annotations
from typing import Optional
from kernel import getAllGaussianPoints, getAllShapeIntFunctions, singularIntegration, regularIntegration, \
    singularityCheck
from shapeIntFunc import calcNvecJdet
import numpy as np
from py3nj import wigner3j
from scipy import sparse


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


class OctreeNode:
    def __init__(self, tree: Octree, nodeKey: int, level: int, maxLevel: int):
        """
        :param tree: Octree the node belongs to
        :param nodeKey: Integer representing the bit-interleaved binary string of the cell
        :param level: Level of the cell in the octree (level 0 is the root)
        :param maxLevel: Maximum level in the octree
        """
        self.tree: Octree = tree
        self.leaf: bool = level == maxLevel
        self.parent: Optional[OctreeNode] = None
        self.children: [OctreeNode] = []
        self.nodeKey: int = nodeKey
        self.elementIds: np.ndarray = np.array([])
        self.level = level
        # de-interleave bits to get cell coordinates
        self.x = Morton.decode(nodeKey >> 2)
        self.y = Morton.decode(nodeKey >> 1)
        self.z = Morton.decode(nodeKey)
        self.center: np.ndarray = (np.asarray([self.x, self.y, self.z]) * 2.0 + 1) / (2 * (2 ** level)) * (
            self.tree.rootDiameter) + self.tree.minBound
        print(self.center)

        # neighbours are only initialised once the entire octree is built
        self.neighbours: Optional[OctreeNode] = None
        self.interactions: Optional[OctreeNode] = None

        self.Mn: np.ndarray = np.zeros((Octree.EXPANSION_ORDER + 1, Octree.EXPANSION_ORDER + 1), dtype=complex)
        self.Ln: np.ndarray = np.zeros((Octree.EXPANSION_ORDER + 1, Octree.EXPANSION_ORDER + 1), dtype=complex)

        if self.leaf:
            # calculate nodes within the leaf cell
            # all nodes between left and right are in the cell
            # left and right are the nodeKey shifted according to the octree level
            left = nodeKey << (3 * (Octree.MAX_LEVELS - level))
            right = (nodeKey + 1) << (3 * (Octree.MAX_LEVELS - level))
            # find start and end indices in the sorted node array
            start = np.searchsorted(tree.interleaved, left, 'left')
            end = np.searchsorted(tree.interleaved, right, 'right')
            # select matching nodes and store inside the octree node
            self.elementIds = tree.indexArray[start:end]

            self.npnodes = len(self.elementIds) * tree.discMesh['numNodPerEl']
            self.rhs = np.zeros(self.npnodes)
            self.xVec = np.zeros(self.npnodes)
            self.yVec = np.zeros(self.npnodes)
        else:
            self.npnodes = 0
            for i in range(8):
                self.children.append(OctreeNode(tree, (nodeKey << 3) + i, level + 1, maxLevel))
                self.children[i].parent = self
        self.tree.hierarchy[level][(self.x, self.y, self.z)] = self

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

    def iterate(self, func, downward=True):
        if downward:
            func(self)
            for c in self.getChildren():
                c.iterate(func, downward)
        else:
            for c in self.getChildren():
                c.iterate(func, downward)
            func(self)

    def P2Mrhs(self):
        pass

    def M2Mrhs(self):
        pass

    def M2L(self):
        pass

    def L2L(self):
        pass

    def L2P(self):
        pass


class Octree:
    MAX_LEVELS = 21  # 64 bit can contain 21 3-tuples
    TOLERANCE = 1e-16  # ensures no nodes are at the domain of the unit cube
    EXPANSION_ORDER = 4
    GP = getAllGaussianPoints()

    def __init__(self, conf, contMesh, discMesh, veloIdx, admIdx):
        self.conf = conf
        self.contMesh = contMesh
        self.discMesh = discMesh
        self.meshMin: np.ndarray = np.zeros(3)
        self.meshMax: np.ndarray = np.zeros(3)
        self.minBound: np.ndarray = np.zeros(3)
        self.maxBound: np.ndarray = np.zeros(3)
        self.rootDiameter = 0
        self.meshCenter: np.ndarray = np.zeros(3)
        self.nodes: np.ndarray = contMesh['nodes']
        self.elements = contMesh['elements']
        self.elCoords = self.nodes[self.elements.astype(int)]
        self.elCenters = np.average(self.elCoords, axis=1)
        self.interleaved = self.createBitInterleaved()
        self.indexArray = np.argsort(self.interleaved)
        self.interleaved = self.interleaved[self.indexArray]
        self.veloIdx = veloIdx
        self.admIdx = admIdx
        self.numPNodes = len(self.discMesh['nodes'])
        self.numNodes = len(self.contMesh['nodes'])

        self.flux = np.zeros(self.discMesh['numNodes'], dtype=float)
        self.addmittance = np.zeros(self.discMesh['numNodes'], dtype=float)

        # TODO: determine maxLevel
        maxLevel = 2
        # initialise hierarchy before creating the nodes
        self.hierarchy = [{} for _ in range(maxLevel + 1)]
        self.root = OctreeNode(self, 0, 0, maxLevel)

        # debug output to check if lists are correct

        def listNeighbours(node: OctreeNode):
            print("Node=" + str(node))
            neighbours = str(len(node.getNeighbourList())) + ":"
            for n in node.getNeighbourList():
                neighbours += " " + str(n)
            print("Neighbours=" + neighbours)

        def listInteractions(node: OctreeNode):
            print("Node=" + str(node))
            interactions = str(len(node.getInteractionList())) + ":"
            for n in node.getInteractionList():
                interactions += " " + str(n)
            print("Interactions=" + interactions)

        self.iterate(listNeighbours)
        self.iterate(listInteractions)

    def iterate(self, func, downward=True):
        self.root.iterate(func, downward)

    def createBitInterleaved(self) -> np.ndarray:
        def partitionBits(x: int) -> int:
            return Morton.encode(x)

        def interleaveSingle(vec3: np.ndarray) -> int:
            return (partitionBits(vec3[0])) << 2 | (partitionBits(vec3[1]) << 1) | (partitionBits(vec3[2]))

        self.meshMin = np.min(self.elCenters, axis=0)
        self.meshMax = np.max(self.elCenters, axis=0)
        meshDimensions = self.meshMax - self.meshMin
        self.meshCenter = meshDimensions / 2
        self.rootDiameter = np.max(meshDimensions, axis=0)
        self.minBound = self.meshCenter - self.rootDiameter * 0.5
        self.maxBound = self.meshCenter + self.rootDiameter * 0.5
        size = self.rootDiameter + Octree.TOLERANCE
        normalized = (self.elCenters - self.minBound) / size + Octree.TOLERANCE / 2
        integer = (normalized * ((2 ** Octree.MAX_LEVELS) - 1)).astype(np.longlong)
        interleaved = np.apply_along_axis(interleaveSingle, axis=1, arr=integer)
        return interleaved

    def setup(self):
        self.flux = np.zeros(self.discMesh['numNodes'], dtype=float)
        self.addmittance = np.zeros(self.discMesh['numNodes'], dtype=float)
        self.flux[self.veloIdx] = self.conf['vBC']  # column vector for velocity
        self.addmittance[self.admIdx] = self.conf['YBC']
        numP = Octree.EXPANSION_ORDER

        # init b and x
        self.b = np.zeros(len(self.nodes))
        self.x = np.zeros(len(self.nodes))

        # update irhock
        self.irhock = self.conf['sk']

        # updateBC

        # self.factorialSequence(2 * OnumP)
        self.factorial = [1]
        for i in range(1, 2 * numP):
            self.factorial.append((i + 1) * self.factorial[i - 1])

        # self.initWnm(numP)
        def computeW(n1, n2, m1, m2, l):
            wigner1 = wigner3j(2 * n1, 2 * n2, 2 * l, 0, 0, 0)
            wigner2 = wigner3j(2 * n1, 2 * n2, 2 * l, 2 * m1, 2 * m2, 2 * (-m1 - m2))
            ctemp = 0j + 0
            if (n2 - n1 + l) % 4 == 0:
                ctemp = 1
            elif (n2 - n1 + l) % 4 == 1:
                ctemp = 1j

            elif (n2 - n1 + l) % 4 == 2:
                ctemp = -1
            else:
                ctemp = -1j
            return ctemp * wigner1 * wigner2 * (2.0 * l + 1.0)

        self.wnm = np.zeros((numP + 1, numP + 1, 2 * numP + 1, 2 * numP + 1, 2 * numP + 1), dtype=complex)
        for n in range(numP + 1):
            for n1 in range(numP + 1):
                for m in range(-n, n + 1):
                    for m1 in range(-n1, n1 + 1):
                        for l in range(abs(n - n1), n + n1 + 1):
                            if (((n1 + n - l) % 2) == 0) and (l >= abs(m + m1)):
                                self.wnm[n][n1][m + numP][m1 + numP][l] = computeW(n, n1, m, m1, l)
                                # print(str(n) + "," + str(n1) + "," + str(m) + "," + str(m1) + "," + str(l) + "=" + str(
                                # self.wnm[n][n1][m + numP][m1 + numP][l]))

        # self.matToVec(numP)
        self.po = np.zeros((numP + 1, numP + 1))
        for n in range(numP + 1):
            self.po[n][n] = (n + 1) * (n + 1) - 1
            if n + 1 <= numP:
                self.po[n + 1][n] = (n + 2) * (n + 2) - 1 - 1

        for m in range(numP - 2 + 1):
            for n in range(m + 2, numP + 1):
                self.po[n][m] = n * n + n + 1 + m - 1

        for m in range(1, numP + 1):
            for n in range(1, m + 1):
                self.po[n - 1][m] = m * m + n - 1

        self.buildOperators(numP)

        # getRhs

        # solve
        # x = 0
        # solve System

    def buildOperators(self, numP):
        def func(node: OctreeNode):
            node.Mn = np.zeros((numP + 1, numP + 1), dtype=complex)
            node.Ln = np.zeros((numP + 1, numP + 1), dtype=complex)
            if node.leaf:
                node.rhs = np.zeros(node.npnodes)
                node.xVec = np.zeros(node.npnodes)
                node.yVec = np.zeros(node.npnodes)

        self.root.iterate(func, downward=False)
        self.buildNearField()
        self.upwardRhs()
        self.sideward()
        self.downward()
        self.saveIntoRhs()

    def buildNearField(self):
        singNumGP_1D = 36
        shapeInt_dict = getAllShapeIntFunctions(self.conf, self.contMesh['elementType'], Octree.GP)

        nearField = np.zeros((self.numPNodes, self.numPNodes), dtype=complex)
        rhs = np.zeros(self.numPNodes, dtype=complex)

        def func(node: OctreeNode):
            neighbor: OctreeNode
            for neighbor in node.getNeighbourList():
                if not node.leaf and not neighbor.leaf:
                    continue
                for elId in node.elementIds:
                    for pnodeIndex in self.discMesh['elements'][elId].astype(int):
                        pnode = self.discMesh['nodes'][pnodeIndex]
                        nel: np.ndarray
                        for nelId in neighbor.elementIds:
                            isSingular, DOF = singularityCheck(self.discMesh['elements'][nelId].astype(int), pnodeIndex)
                            if isSingular:
                                g_el, h_el, c_el = singularIntegration(self.contMesh, self.conf, pnode, nelId, DOF,
                                                                       Octree.GP[singNumGP_1D])
                                asd = 0
                                h_el += 0.5
                                print("sing:" + str(elId) + "," + str(pnodeIndex) + "," + str(nelId) + "," + str(
                                    (g_el, h_el, c_el)))
                            else:
                                g_el, h_el, c_el = regularIntegration(self.contMesh, self.conf, pnode, nelId, Octree.GP,
                                                                      shapeInt_dict)
                                asd = 0
                                print("reg:" + str(elId) + "," + str(pnodeIndex) + "," + str(nelId) + "," + str(
                                    (g_el, h_el, c_el)))


                            for nPnodeIndex in self.discMesh['elements'][nelId].astype(int):
                                if self.addmittance[nPnodeIndex] != 0:
                                    nearField[pnodeIndex,
                                    self.discMesh['numNodPerEl'] * nelId:self.discMesh['numNodPerEl'] * (nelId + 1)] = h_el - self.conf['sk'] * g_el * self.addmittance[nPnodeIndex]
                                else:
                                    nearField[pnodeIndex,
                                    self.discMesh['numNodPerEl'] * nelId:self.discMesh['numNodPerEl'] * (
                                                nelId + 1)] = h_el
                                    rhs[pnodeIndex] -= self.conf['sk'] * g_el * self.flux[nPnodeIndex]

        self.root.iterate(func, downward=True)
        print(nearField.sum(), np.linalg.norm(nearField))
        print(rhs.sum(), np.linalg.norm(rhs))
        asd = 0

    def upwardRhs(self):
        def func(node: OctreeNode):
            if node.leaf:
                node.P2Mrhs()
            else:
                node.M2Mrhs()

        self.root.iterate(func, downward=False)

    def sideward(self):
        def func(node: OctreeNode):
            if node.level >= 2:
                node.M2L()

        self.root.iterate(func, downward=True)

    def downward(self):
        def func(node: OctreeNode):
            if node.level >= 2:
                if node.leaf:
                    node.L2P()
                else:
                    node.L2L()

        self.root.iterate(func, downward=True)

    def saveIntoRhs(self):
        def func(node: OctreeNode):
            if node.level >= 2:
                if node.leaf:
                    node.rhs += node.yVec
                    node.yVec = np.zeros_like(node.yVec)

        self.root.iterate(func, downward=True)
