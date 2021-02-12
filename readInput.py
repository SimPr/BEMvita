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
    eleTags = [*mesh.cell_data['gmsh:geometrical'][0]]

    assert len(elTypes) == 1, "Warning: More than one element type in mesh file. Mesh properties are not unique and cannot be handeled!"
    
    nodes = mesh.points # node coordinates
    elements = np.array(*mesh.cells_dict.values()) # node IDs on elements
    numElements = elements.shape[0] # total number of elements
    numNodPerEl = elements.shape[1] # number of nodes per element
    numNodes = mesh.points.shape[0] # total number of nodes   

    ## CENTERPOINTS AND ELEMENT NORMAL VECTORS

    elnormalvector = np.zeros((numElements,3),dtype=float)
    elcenterpoint = np.zeros((numElements,3),dtype=float)

    for el in range(numElements):
        # Find the position of the center of the element and its normal vector    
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
            tvec1 = tvec1/np.linalg.norm(tvec1) # unit tangential vector
            tvec2 = tvec2/np.linalg.norm(tvec2)
            
            # assemble
            elnodalnormals[nd, :, el] = nvec
            elnodaltang1[nd, :, el] = tvec1
            elnodaltang2[nd, :, el] = tvec2
        
    contMesh = {'nodes':nodes,
            'elements':elements,
            'numNodes':numNodes,
            'numElements':numElements,
            'numNodPerEl':numNodPerEl,
            'elTypes':elTypes,
            'elcenterpoint':elcenterpoint, # not necessary 
            'elnormalvector':elnormalvector, # not necessary 
            'elnodalnvec':elnodalnormals,
            'elnodaltvec1':elnodaltang1,
            'elnodaltvec2':elnodaltang2,
            'elementTags': eleTags,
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
    elements = np.zeros((numElements, numNodPerEl),dtype=float)
    nodalnvec = np.zeros((numNodes,3),dtype=float)
    nodaltvec1 = np.zeros((numNodes,3),dtype=float)
    nodaltvec2 = np.zeros((numNodes,3),dtype=float)

    nodesTags = np.zeros((numNodes,1), dtype=int)

    counter = 0
    counter2 = 0

    for el in range(contMesh['numElements']): # element loop

        # extract nodal information on physical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        nvecCont = contMesh['elnodalnvec'][:,:,el] # nodal normal vectors
        tvec1Cont = contMesh['elnodaltvec1'][:,:,el] # nodal tangential vectors
        tvec2Cont = contMesh['elnodaltvec2'][:,:,el]
        elements[el,:] = range(counter,counter + contMesh['numNodPerEl']) # new sortet node ids for disc mesh

        nodesTags[elements[el,:].astype(int)] = contMesh['elementTags'][el]

        counter += contMesh['numNodPerEl']

        for DOF in range(contMesh['numNodPerEl']): # node loop on every element

            shapeFunc = Ni(contMesh['elTypes'][0], eta[DOF,:]) # linear lagrangian polynomial 
            discCoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element

            # Get mapped local coordinate system in discontinous nodes        
            nvec = np.matmul(shapeFunc,nvecCont) # discontinous nodal normal vectors of the mapped element
            tvec1 = np.matmul(shapeFunc,tvec1Cont) # discontinous nodal tangential vectors of the mapped element
            tvec2 = np.matmul(shapeFunc,tvec2Cont)

            # fill matrices
            nodes[counter2,:] = discCoord
            nodalnvec[counter2,:] = nvec
            nodaltvec1[counter2,:]= tvec1
            nodaltvec2[counter2,:]= tvec2

            counter2 += 1
                                                                   
    discMesh = {'nodes':nodes,
        'elements':elements,
        'numNodes':numNodes,
        'numElements':numElements,
        'numNodPerEl':numNodPerEl,
        'nodalnvec':nodalnvec,
        'nodaltvec1':nodaltvec1,
        'nodaltvec2':nodaltvec2,
        'nodesTags': nodesTags,
       }
                                                                    
    return discMesh