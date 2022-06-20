# MultiplicationMode is an enum like variable that indicates which matrix multiplication is currently done by the FMM.
MultiplicationMode_REGULAR = 1
MultiplicationMode_G_ONLY = 2
MultiplicationMode_H_ONLY = 3
MultiplicationMode_LOSSY = 4
MultiplicationMode_RHS = 5


# NodeData is a 2d numpy int array, that stores information for every OctreeNode.
# The first index refers to the global index of the OctreeNode.
# The second index is used to refer to a specific data.
# The following variables are the starting indices to refer to a specific data.
# Some data contains more elements, for instance NodeData_CHILD_INDICES contains 8 elements for 8 possible children.
# Because of that, NodeData_CHILD_DIRECTIONS is 8 indices after NodeData_CHILD_INDICES.

# The starting index (inclusive) in the indexArray.
NodeData_ELEMENT_START = 0
# The ending index (exclusive) in the indexArray
NodeData_ELEMENT_END = 1
# The indexArray is contiguous in the OctreeNodes, such that:
# indexArray[range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END])]
# yields all the element indices of a given OctreeNode.
# This kind of indexing is necessary, because NodeData is a numpy array and cannot have variable length for different OctreeNodes.
# So instead only the start and end points into the sorted indexArray are given.

# The number of children.
NodeData_CHILD_LENGTH = 2
# The global indices of the children. (at most 8)
NodeData_CHILD_INDICES = 3
# The directions to the children. (at most 8)
# Since OctreeNodes are the same size within each level, there are exactly 8 translation vectors between a parent and its children.
# These ChildDirections are used to refer to these 8 translation vectors and are used to access translation caches between parents and children.
# ChildDirections and the globalIndex are both sorted chronologically in the sense that a OctreeNode gets a smaller value if it was created earlier.
# On a node with 8 children, the ChildDirections are always 0,1,2,3,4,5,6,7 in that order and the OctreeNode with ChildDirection 0 will also have the lowest
# global index.
# Note that if there are children missing, ChildDirections might also be missing, because any of the 8 child nodes could be missing.
NodeData_CHILD_DIRECTIONS = 11

# The global index of the parent. -1 for the root.
NodeData_PARENT_INDEX = 19

# The number of neighbors.
NodeData_NEIGHBOR_LENGTH = 20
# The global indices of the neighbors. (at most 27)
NodeData_NEIGHBOR_INDICES = 21

# The number of interaction nodes.
NodeData_INTERACTION_LENGTH = 48
# The global indices of the interaction nodes. (at most 189)
NodeData_INTERACTION_INDICES = 49
# Similar to child directions, there are also a limited number of translation vectors between interaction nodes. The InteractionCacheIndices are used to look
# up these translation vectors in a cache.
NodeData_INTERACTION_CACHE_INDICES = 238

# Whether the node is skipped during M2K. This can be set to 1, if all coefficients are 0.
NodeData_SKIP_M2L = 427

# This is not an index, but used to generate the array with the correct size.
NodeData_TOTAL_LENGTH = 428


CoeffData_MN = 0
CoeffData_LN = 1
CoeffData_MN_LOSSY = 2
CoeffData_LN_LOSSY = 3
CoeffData_TOTAL_LENGTH = 2
CoeffData_TOTAL_LENGTH_LOSSY = 4

VectorData_X = 0
VectorData_Y = 1
VectorData_X_LOSSY = 2
VectorData_Y_LOSSY = 3
VectorData_FLUX = 2
VectorData_ADM = 3
VectorData_TOTAL_LENGTH = 4
VectorData_TOTAL_LENGTH_LOSSY = 4
