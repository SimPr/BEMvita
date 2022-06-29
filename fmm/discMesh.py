import numpy as np


class DiscMesh:
    def __init__(self, discMesh):
        self.discMesh = discMesh
        self.nodes = np.ascontiguousarray(discMesh['nodes'])
        self.nodeTags = discMesh['nodeTags']
        self.groupTags = discMesh['groupTags']
        self.elements = discMesh['elements'].astype(np.int32)
        self.numNodes = discMesh['numNodes']
        self.numElements = discMesh['numElements']
        self.numNodPerEl = discMesh['numNodPerEl']
        self.nodalnvec = discMesh['nodalnvec']
