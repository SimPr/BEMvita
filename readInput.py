#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
import meshio #install: conda install -c conda-forge meshio
from shapeIntFunc import NiX, NigradX

def getLocalCoordinates(eltype):
    """
    get loca coordinates of continous mesh

    """
    # http://gmsh.info/doc/texinfo/gmsh.html
    eltypes ={
        # 1D
        1:np.array([[-1,0,0],[1,0,0]]), # 2-node line
        8:np.array([[-1,0,0],[1,0,0],[0,0,0]]), # 3-node second order line (2 nodes associated with the vertices and 1 with the edge)
        # 2D
        2:np.array([[0,0,0],[1,0,0],[0,1,0]]), # 3-node triangle
        3:np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]) # 4-node quadrangle
        #remaining tbd
    }
    return eltypes.get(eltype, 'Not supported type')

def evalLocCoord(alpha,elementOrder):
    """
    Evaluate the local coordinates of the current collocation point
    """
    assert elementOrder in (0,1,2), "Not supported order"
    if elementOrder == 2:
        localCoord = [-1+alpha,0,1-alpha]
        eta = [localCoord[0],localCoord[0]],[localCoord[2],localCoord[0]],[localCoord[2],localCoord[2]],[localCoord[0],localCoord[2]],[localCoord[1],localCoord[0]],[localCoord[2],localCoord[1]],[localCoord[1],localCoord[2]],[localCoord[0],localCoord[1]],[localCoord[1],localCoord[1]],
    elif elementOrder == 1:
        localCoord = [-1+alpha, 1-alpha]
        eta = [localCoord[0],localCoord[0]],[localCoord[1],localCoord[0]],[localCoord[1],localCoord[1]],[localCoord[0],localCoord[1]],
    elif elementOrder == 0:
        eta = [0.0,0.0]
        
    return np.array(eta)

def readMesh(file,intExt):
    """
    Read physical mesh from GMSH
    characterize mesh properties
    transfer to isoparametric space
    calculate Jacobian and normalized normals
    """
    
    # read mesh file, extract necessary information
    mesh = meshio.read(file,)   
    elTypesName = [*mesh.cells_dict.keys()] # element types in mesh file | alt: [key for key in mesh.cells_dict.keys()]
    if len(elTypesName) > 1: "Warning: More than one element type in mesh file. Mesh properties are not unique and cannot be handeled!"
    assert elTypesName[0] == 'quad', 'Element type yet not supported'
    
    nodes = mesh.points # node coordinates
    elements = np.array(*mesh.cells_dict.values()) # node IDs on elements
    numElements = elements.shape[0] # total number of elements
    numNodPerEl = elements.shape[1] # number of nodes per element
    numNodes = mesh.points.shape[0] # total number of nodes   

    ## CENTERPOINTS AND ELEMENT NORMAL VECTORS

    elnormalvector = np.zeros((numElements,3),dtype=float)
    elcenterpoint = np.zeros((numElements,3),dtype=float)

    for el in range(numElements):
        # Find the position and the normal vector at the center of the element        
        elcenterpoint[el,:] = np.mean(nodes[elements[el,:],:], axis=0)
        tmpVectora = nodes[elements[el,0],:] - nodes[elements[el,1],:] #Diff coord nodes 1-2
        tmpVectorb = nodes[elements[el,2],:] - nodes[elements[el,1],:] #Diff coord nodes 3-2
        normalvector = np.cross(tmpVectorb, tmpVectora) # normal vec by cross product
        elnormalvector[el,:] = intExt * normalvector # vec direction given by interior/exterior problem

    # Normalize normal vectors
    tmp = np.sqrt(np.sum(elnormalvector**2,axis=1))
    elnormalvector = elnormalvector/[np.ones((1,3))*each for each in tmp]

    ## NODAL NORMAL AND TANGENTIAL VECTORS ##
    
    # initalize normal and tangetial vec matrizes
    elnodalnormals = np.zeros((numNodPerEl, 3, numElements),dtype=float) # elementwise nodal normals
    elnodaltang1 = np.zeros((numNodPerEl, 3, numElements),dtype=float) # elementwise nodal tangentials
    elnodaltang2 = np.zeros((numNodPerEl, 3, numElements),dtype=float) 

    for el in range(numElements): # element loop
        
        # extract nodal coordinates
        elindices = elements[el,:] # node ids of the current element
        elCoord = nodes[elindices, :] # nodal coordinates of the current element

        # parameter space coordinates
        if elTypesName[0] == 'quad':elTypesNum = [3] # tbd: extract type number from mesh file
        elxietazeta = getLocalCoordinates(elTypesNum[0])

        # calc Jacobian
        J = np.zeros((2, 3, numNodPerEl),dtype=float)
        for nd in range(numNodPerEl): # for each node
            J[:, :, nd] = np.matmul(NigradX(elTypesNum[0], elxietazeta[nd, :]).T,elCoord)
            # Wu - Boundary Element Acoustics, p. 53-54
            tvec1 = J[0, :, nd] # tangential vector in cont nodes
            tvec2 = J[1, :, nd]
            nvec = np.cross(tvec1,tvec2) # normal vector in cont nodes
            Jdet = np.linalg.norm(nvec)
            nvec = nvec/Jdet # unit normal vector
            tvec1 = tvec1/np.linalg.norm(tvec1) # unit tangential vector
            tvec2 = tvec2/np.linalg.norm(tvec2)
            # assemble
            elnodalnormals[nd, :, el] = intExt * nvec
            elnodaltang1[nd, :, el] = tvec1
            elnodaltang2[nd, :, el] = tvec2
        
    geoA = {'nodes':nodes,
            'elements':elements,
            'numNodes':numNodes,
            'numElements':numElements,
            'numNodPerEl':numNodPerEl,
            'elTypesName':elTypesName,
            'elTypesNum':elTypesNum,
            'elcenterpoint':elcenterpoint, #necessary? 
            'elnormalvector':elnormalvector, #necessary? 
            'elnodalnvec':elnodalnormals,
            'elnodaltvec1':elnodaltang1,
            'elnodaltvec2':elnodaltang2         
           }
    
    return geoA

def discMesh(A,eta):
    """
    map in isoparametric space
    transfer continous Lagrangian elements into discontinous elements of same order (no shared nodes)
    """

    # initialize
    numNodes = A['numElements']*A['numNodPerEl'] # number discontinous nodes
    numElements = A['numElements'] # number elements (doesn't change for disc mesh)
    numNodPerEl = A['numNodPerEl'] # number nodes per elements (doesn't change for disc mesh)
    nodes = np.zeros((numNodes, 3),dtype=float) 
    elements = np.zeros((numElements, numNodPerEl),dtype=float)
    nodalnvec = np.zeros((numNodes,3),dtype=float)
    nodaltvec1 = np.zeros((numNodes,3),dtype=float)
    nodaltvec2 = np.zeros((numNodes,3),dtype=float)

    counter = 0
    counter2 = 0

    for el in range(A['numElements']): # element loop

        # extract nodal information on physical continous mesh
        elindices = A['elements'][el,:] # cont node ids of the current element
        elCoord = A['nodes'][elindices, :] # cont nodal coordinates of the current element
        nvecCont = A['elnodalnvec'][:,:,el] # nodal normal vectors
        tvec1Cont = A['elnodaltvec1'][:,:,el] # nodal tangential vectors
        tvec2Cont = A['elnodaltvec2'][:,:,el]
        elements[el,:] = range(counter,counter + A['numNodPerEl']) # new sortet node ids for disc mesh

        counter += A['numNodPerEl']

        for DOF in range(A['numNodPerEl']): # node loop on every element

            shapeFunc = NiX(A['elTypesNum'][0], eta[DOF,:]) # linear lagrangian polynomial 
            discCoord = np.matmul(shapeFunc.T,elCoord) # discontinous nodal coordinates of the mapped element

            # Get mapped local coordinate system in discontinous nodes        
            nvec = np.matmul(shapeFunc.T,nvecCont) # discontinous nodal normal vectors of the mapped element
            tvec1 = np.matmul(shapeFunc.T,tvec1Cont) # discontinous nodal tangential vectors of the mapped element
            tvec2 = np.matmul(shapeFunc.T,tvec2Cont)

            # fill matrices
            nodes[counter2,:] = discCoord
            nodalnvec[counter2,:] = nvec
            nodaltvec1[counter2,:]= tvec1
            nodaltvec2[counter2,:]= tvec2

            counter2 += 1
                                                                   
    geoB = {'nodes':nodes,
        'elements':elements,
        'numNodes':numNodes,
        'numElements':numElements,
        'numNodPerEl':numNodPerEl,
        'nodalnvec':nodalnvec,
        'nodaltvec1':nodaltvec1,
        'nodaltvec2':nodaltvec2         
       }
                                                                    
    return geoB