#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
import os
import meshio #install: conda install -c conda-forge meshio
from localCoordinates import evalContLocCoord, evalDiscLocCoord
from shapeIntFunc import Ni, dNi

def readMesh(file,intExt):
    """
    Read physical mesh from GMSH
    characterize mesh properties
    transfer to isoparametric space
    calculate Jacobian and normalized normals
    """
    
    # read mesh file, extract necessary information
    file_path = os.path.join("meshes", file)
    mesh = meshio.read(file_path,)   
    elTypes = [*mesh.cells_dict.keys()] # element types in mesh file | alt: [key for key in mesh.cells_dict.keys()]
    assert len(elTypes) == 1, "Warning: More than one element type in mesh file. Mesh properties are not unique and cannot be handeled!"
    
    nodes = mesh.points # node coordinates
    elements = np.array(*mesh.cells_dict.values()) # node IDs on elements
    numElements = elements.shape[0] # total number of elements
    numNodPerEl = elements.shape[1] # number of nodes per element
    numNodes = mesh.points.shape[0] # total number of nodes   
    
    try:
        elementTags = [*mesh.cell_data['gmsh:geometrical'][0]] # tags to identify physical groups of elements
    except KeyError: # if no element tag is assigned (e.g. in .nas files)
        elementTags = [1 for el in range(numElements)]
        
    try:
        groupTags = mesh.field_data   
    except AttributeError: # if no physical groups are assigned
        groupTags = {'allSurfs':1}
    
    ## CENTERPOINTS AND ELEMENT NORMAL VECTORS

    elcenterpoint = np.zeros((numElements,3),dtype=float)
    for el in range(numElements):
        # Find the position of the center of the element
        elcenterpoint[el,:] = np.mean(nodes[elements[el,:],:], axis=0)   

    ## NODAL NORMAL VECTORS ##
    
    # initalize normal vec matrizes
    elnodalnormals = np.zeros((numNodPerEl, 3, numElements),dtype=float) # elementwise nodal normals

    for el in range(numElements): # element loop
        
        # extract nodal coordinates
        elindices = elements[el,:] # node ids of the current element
        elCoord = nodes[elindices, :] # nodal coordinates of the current element

        # parameter space coordinates
        eta = evalContLocCoord(elTypes[0])

        for nd in range(numNodPerEl): # for each node
            shapeFuncDeriv = dNi(elTypes[0], eta[nd, :])
            J = np.matmul(shapeFuncDeriv,elCoord)
            # Wu - Boundary Element Acoustics, p. 53-54
            tvec1 = J[0, :] # tangential vector in cont nodes
            tvec2 = J[1, :]
            nvec = np.cross(tvec1,tvec2) # normal vector in cont nodes
            Jdet = np.linalg.norm(nvec)
            nvec = nvec/Jdet * intExt # unit normal vector

            # assemble
            elnodalnormals[nd, :, el] = nvec
        
    contMesh = {'nodes':nodes,
            'elements':elements,
            'elementTags':elementTags,
            'groupTags':groupTags,
            'numNodes':numNodes,
            'numElements':numElements,
            'numNodPerEl':numNodPerEl,
            'elTypes':elTypes,
            'elcenterpoint':elcenterpoint, # only required for mesh plotting
            'elnodalnvec':elnodalnormals       
           }
    
    return contMesh

def discMeshConversion(contMesh,alpha):
    """
    map in isoparametric space
    transfer continous Lagrangian elements into discontinous elements of same order (no shared nodes)
    """

    # initialize
    eta = evalDiscLocCoord(contMesh['elTypes'][0],alpha) # isoparametric space coord
    numNodes = contMesh['numElements']*contMesh['numNodPerEl'] # number discontinous nodes
    numElements = contMesh['numElements'] # number elements (doesn't change for disc mesh)
    numNodPerEl = contMesh['numNodPerEl'] # number nodes per elements (doesn't change for disc mesh)
    nodes = np.zeros((numNodes, 3),dtype=float) 
    nodeTags = np.zeros(numNodes, dtype=int)
    elements = np.zeros((numElements, numNodPerEl),dtype=float)
    nodalnvec = np.zeros((numNodes,3),dtype=float)

    counter = 0
    counter2 = 0

    for el in range(contMesh['numElements']): # element loop

        # extract nodal information on physical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        nvecCont = contMesh['elnodalnvec'][:,:,el] # nodal normal vectors
        elements[el,:] = range(counter,counter + contMesh['numNodPerEl']) # new sortet node ids for disc mesh
        nodeTags[elements[el,:].astype(int)] = contMesh['elementTags'][el] # tag according to physical group element belongs to
        counter += contMesh['numNodPerEl']

        for DOF in range(contMesh['numNodPerEl']): # node loop on every element

            shapeFunc = Ni(contMesh['elTypes'][0], eta[DOF,:]) # linear lagrangian polynomial 
            discCoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element

            # Get mapped local coordinate system in discontinous nodes        
            nvec = np.matmul(shapeFunc,nvecCont) # discontinous nodal normal vectors of the mapped element

            # fill matrices
            nodes[counter2,:] = discCoord
            nodalnvec[counter2,:] = nvec

            counter2 += 1
                                                                   
    discMesh = {'nodes':nodes,
        'nodeTags':nodeTags,
        'groupTags':contMesh['groupTags'], # tag for physical groups do not change
        'elements':elements,
        'numNodes':numNodes,
        'numElements':numElements,
        'numNodPerEl':numNodPerEl,
        'nodalnvec':nodalnvec        
       }
                                                                    
    return discMesh