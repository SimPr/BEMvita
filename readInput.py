#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
import os
import meshio
from localCoordinates import evalContLocCoord, evalDiscLocCoord
from shapeIntFunc import get_N, get_dN, calcNvecJdet, JacobianMatrix, calcTvec, calcTvec_disc

def readMesh(conf):
    """
    Imports the continous geometrical mesh from "./meshes" directory, reads and 
    stores its relevant properties (like number of nodes and elements, nodal indices 
    and coordinates, element types and number of nodes per element, mesh tags etc.) 
    and finally calculates the normalized nodal normal vectors by transforming into 
    the isoparametric space. Furthermore the element center points are evaluated 
    for plotting purposes.
    
    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
    """
    
    # get the useful information from the conf
    file = conf['testcase'] # name of the continuous geometry mesh
    intExt = conf['intExt'] # type of the problem: needed for the computation of the normal vectors
    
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
    
    if conf['rotation_model'] == True:
        # get the matrix that represents the transformation (i.e. the rotation)
        transformation_matrix = conf['transformation_matrix']
        
        # computation of the transformed continuous nodes
        for i in range(numNodes):
            nodes_temp = nodes[i]
            nodes_temp_trans = np.matmul(transformation_matrix,nodes_temp)
            nodes[i] = nodes_temp_trans[0:3]
    
    try:
        elementTags = [*mesh.cell_data['gmsh:geometrical'][0]] # tags to identify physical groups of elements
    except KeyError: # if no element tag is assigned (e.g. in .nas files)
        elementTags = [1 for el in range(numElements)]
        
    try:
        groupTags = mesh.field_data   
    except AttributeError: # if no physical groups are assigned
        groupTags = {'allSurfs':1}
    
    ## CENTERPOINTS AND NODAL NORMAL VECTORS ##
    
    # initalize tangential vectors, normal vectors and centerpoint matrices
    elcenterpoint = np.zeros((numElements,3),dtype=float)
    elnodalnormals = np.zeros((numNodPerEl, 3, numElements),dtype=float) # elementwise nodal normals
    elnodalt1 = np.zeros((numNodPerEl, 3, numElements),dtype=float) # elementwise nodal tangential vectors in etaX direction
    elnodalt2 = np.zeros((numNodPerEl, 3, numElements),dtype=float) # elementwise nodal tangential vectors in etaY direction
    
    # parameter space coordinates
    etaCont = evalContLocCoord(elTypes[0])
    
    shapeFuncDeriv = get_dN(elTypes[0], etaCont) # derivatives of the shape functions evaluated at continuous nodes

    for el in range(numElements): # element loop
    
        # Find the position of the center of the element
        elcenterpoint[el,:] = np.mean(nodes[elements[el,:],:], axis=0) 
        
        # extract nodal coordinates
        elindices = elements[el,:] # node ids of the current element
        elCoord = nodes[elindices, :] # nodal coordinates of the current element
        
        # tangential and normal vectors
        J = JacobianMatrix(shapeFuncDeriv,elCoord)
        
        nVecCont_unit, __ = calcNvecJdet(J,intExt)
        
        tVec1Cont_unit, tVec2Cont_unit = calcTvec(J)

        # assemble
        elnodalnormals[:,:,el] = nVecCont_unit
        elnodalt1[:,:,el] = tVec1Cont_unit
        elnodalt2[:,:,el] = tVec2Cont_unit
        
    contMesh = {'nodes':nodes,
            'elements':elements,
            'elementTags':elementTags,
            'groupTags':groupTags,
            'numNodes':numNodes,
            'numElements':numElements,
            'numNodPerEl':numNodPerEl,
            'elementType':elTypes[0],
            'elcenterpoint':elcenterpoint, # only required for mesh plotting
            'elnodalnvec':elnodalnormals,
            'elnodaltvec1':elnodalt1,
            'elnodaltvec2':elnodalt2
           }
    
    return contMesh

def discMeshConversion(contMesh,conf):
    """
    Transfers continous Lagrangian elements into discontinous elements by first mapping 
    each geometrical element into the isoparametric space
    and later evaluating the discontinous nodal positions for the physical approximation by collocation.
    Furthermore the normalized normal vectors in the discontinous positions are calculated.
    All relevant properties of the discontinous mesh (normal vectors, number of nodes and elements,
    nodal indices and coordinates, number of physical nodes per element, mesh tags etc.) 
    will be stored in a new dictionary.
    Note: While the order for the geometrical and physical mesh can differ, the element shape
    (triangular/quadrilateral) needs to be the same.
    
    [in]   contMesh     Dictionary containing the continous geometrical mesh properties
    [in]   conf         Dictionary including all model configuration parameters
    """

    # initialize
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha']) # isoparametric space coord
    numNodPerEl = conf['numPhysNodes']
    numElements = contMesh['numElements'] # number elements (doesn't change for disc mesh)
    numNodes = numNodPerEl*numElements # number discontinous nodes
    
    nodes = np.zeros((numNodes, 3),dtype=float) 
    nodeTags = np.zeros(numNodes, dtype=np.int32)
    elements = np.zeros((numElements, numNodPerEl),dtype=float)
    nodalnvec = np.zeros((numNodes,3),dtype=float)
    nodalt1vec = np.zeros((numNodes,3),dtype=float)
    nodalt2vec = np.zeros((numNodes,3),dtype=float)
    
    shapeFunc = get_N(contMesh['elementType'], etaDisc) # linear lagrangian polynomial 
    shapeFuncDeriv = get_dN(contMesh['elementType'], etaDisc)

    for el in range(contMesh['numElements']): # element loop

        # extract nodal information on physical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        
        
        elements[el,:] = range(numNodPerEl*el,numNodPerEl*(el+1)) # new sortet node ids for disc mesh
        nodeTags[elements[el,:].astype(int)] = contMesh['elementTags'][el] # tag according to physical group element belongs to
        
        # Get mapped local coordinate system in discontinous nodes
        discCoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element 4x1x9 x 9x3 = 4x1x3
            
        # tangential and normal vectors
        J = JacobianMatrix(shapeFuncDeriv,elCoord)
        
        nVecDisc_unit, __ = calcNvecJdet(J,conf['intExt'])
        
        tVec1Disc_unit,tVec2Disc_unit = calcTvec_disc(J,nVecDisc_unit)
        

        # fill matrices
        nodes[numNodPerEl*el:numNodPerEl*(el+1),:] = discCoord[:,0,:]
        nodalnvec[numNodPerEl*el:numNodPerEl*(el+1),:] = nVecDisc_unit
        nodalt1vec[numNodPerEl*el:numNodPerEl*(el+1),:] = tVec1Disc_unit
        nodalt2vec[numNodPerEl*el:numNodPerEl*(el+1),:] = tVec2Disc_unit
                                                                   
    discMesh = {'nodes':nodes,
        'nodeTags':nodeTags,
        'groupTags':contMesh['groupTags'], # tags for physical groups do not change
        'elements':elements,
        'numNodes':numNodes,
        'numElements':numElements,
        'numNodPerEl':numNodPerEl,
        'nodalnvec':nodalnvec,
        'nodaltvec1':nodalt1vec,
        'nodaltvec2':nodalt2vec        
       }
                                                                    
    return discMesh