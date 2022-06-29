import numpy as np


class ContMesh:
    def __init__(self, contMesh):
        self.contMesh = contMesh
        self.nodes = np.ascontiguousarray(contMesh['nodes'])
        self.elements = contMesh['elements'].astype(np.int32)
        self.elementTags = contMesh['elementTags']
        self.numNodes = contMesh['numNodes']
        self.numElements = contMesh['numElements']
        self.numNodPerEl = contMesh['numNodPerEl']
        self.elementType = contMesh['elementType']
        self.elcenterpoint = contMesh['elcenterpoint']
        self.elnodalnvec = contMesh['elnodalnvec']
