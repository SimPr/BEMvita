#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 23 11:55:24 2020

@author: simonep
"""

import meshio #install: conda install -c conda-forge meshio
import numpy as np

file = 'sphereTriMeshLin.msh'

mesh = meshio.read(file,)   
elTypesName = [*mesh.cells_dict.keys()] # element types in mesh file | alt: [key for key in mesh.cells_dict.keys()]
#if len(elTypesName) > 1: print("Warning: More than one element type in mesh file. Mesh properties are not unique and cannot be handeled!")
#assert elTypesName[0] == 'quad', 'Element type yet not supported'

nodes = mesh.points # node coordinates
elements = np.array(*mesh.cells_dict.values()) # node IDs on elements
numElements = elements.shape[0] # total number of elements
numNodPerEl = elements.shape[1] # number of nodes per element
numNodes = mesh.points.shape[0] # total number of nodes   