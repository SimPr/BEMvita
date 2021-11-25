from __future__ import annotations
from typing import Optional
import numpy as np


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
        self.nodes: np.ndarray = np.array([])
        self.level = level
        # de-interleave bits to get cell coordinates
        self.x = Morton.decode(nodeKey >> 2)
        self.y = Morton.decode(nodeKey >> 1)
        self.z = Morton.decode(nodeKey)
        # neighbours are only initialised once the entire octree is built
        self.neighbours: Optional[OctreeNode] = None
        self.interactions: Optional[OctreeNode] = None
        if self.leaf:
            # calculate nodes within the leaf cell
            # all nodes between left and right are in the cell
            # left and right are the nodeKey shifted according to the octree level
            left = nodeKey << 3 * (Octree.MAX_LEVELS - level)
            right = (nodeKey + 1) << 3 * (Octree.MAX_LEVELS - level)
            # find start and end indices in the sorted node array
            start = np.searchsorted(tree.interleaved, left, 'left')
            end = np.searchsorted(tree.interleaved, right, 'right')
            # select matching nodes and store inside the octree node
            self.nodes = tree.nodes[start:end]
        else:
            for i in range(8):
                self.children.append(OctreeNode(tree, (nodeKey << 3) + i, level + 1, maxLevel))
                self.children[i].parent = self
        self.tree.hierarchy[level][(self.x, self.y, self.z)] = self

    def __str__(self):
        return "[" + str(self.level) + "][" + str(self.x) + "," + str(self.y) + "," + str(self.z) + "]"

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


class Octree:
    MAX_LEVELS = 21  # 64 bit can contain 21 3-tuples
    TOLERANCE = 0.001  # ensures no nodes are at the domain of the unit cube

    def __init__(self, discMesh):
        self.nodes: np.ndarray = discMesh['nodes']
        self.interleaved = Octree.createBitInterleaved(self.nodes)
        indexArray = np.argsort(self.interleaved)
        self.nodes = self.nodes[indexArray]
        self.interleaved = self.interleaved[indexArray]
        # TODO: determine maxLevel
        maxLevel = 3
        # initialise hierarchy before creating the nodes
        self.hierarchy = [{} for _ in range(maxLevel + 1)]
        self.root = OctreeNode(self, 0, 0, maxLevel)

        # debug output to check if lists are correct

        def listNeighbours(node:OctreeNode):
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

    @staticmethod
    def createBitInterleaved(nodes: np.ndarray) -> np.ndarray:
        def partitionBits(x: int) -> int:
            return Morton.encode(x)

        def interleaveSingle(vec3: np.ndarray) -> int:
            return (partitionBits(vec3[0])) << 2 | (partitionBits(vec3[1]) << 1) | (partitionBits(vec3[2]))

        minCoord = np.min(nodes, axis=0)
        maxCoord = np.max(nodes, axis=0)
        size = (maxCoord - minCoord) + Octree.TOLERANCE
        normalized = (nodes - minCoord) / size + Octree.TOLERANCE / 2
        integer = (normalized * ((2 ** Octree.MAX_LEVELS) - 1)).astype(np.longlong)
        interleaved = np.apply_along_axis(interleaveSingle, axis=1, arr=integer)
        return interleaved
