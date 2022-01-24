#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
import os
import meshio
from localCoordinates import evalContLocCoord, evalDiscLocCoord, calcJacobian, calcNvecJdet
from shapeIntFunc import get_N, get_dN

def readMesh(file,intExt):
    """
    Imports the continuous geometrical mesh from "./meshes" directory, reads and 
    stores its relevant properties (like number of nodes and elements, nodal indices 
    and coordinates, element types and number of nodes per element, mesh tags etc.) 
    and finally calculates the normalized nodal normal vectors by transforming into 
    the isoparametric space. Furthermore the element center points are evaluated 
    for plotting purposes.
    
    [in]   file     filename of continuous geometry mesh
    [in]   intExt   direction of normal vector depending on analysis type (interior/exterior)
    [out]  contMesh Dictionary containing the continuous geometrical mesh properties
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
    
    ## CENTERPOINTS AND NODAL NORMAL VECTORS ##
    
    # initalize normal vec and centerpoint matrices
    elcenterpoint = np.zeros((numElements,3),dtype=float)
    elnodalnormals = np.zeros((numNodPerEl,3, numElements),dtype=float) # elementwise nodal normals
    #elnodaltangentials1 = np.zeros((numNodPerEl,3,numElements),dtype=float) # elementwise nodal normals
    #elnodaltangentials2 = np.zeros((numNodPerEl,3,numElements),dtype=float) # elementwise nodal normals
  
    # parameter space coordinates
    etaCont = evalContLocCoord(elTypes[0])
    
    shapeFuncDeriv = get_dN(elTypes[0], etaCont)

    for el in range(numElements): # element loop
    
        # Find the theoretical center of the element as mean of the nodal positions
        elcenterpoint[el,:] = np.mean(nodes[elements[el,:],:], axis=0) # for p>1 order elements this is not accurate
        
        # extract nodal coordinates
        elindices = elements[el,:] # node ids of the current element
        elCoord = nodes[elindices, :] # nodal coordinates of the current element
        
        J = calcJacobian(shapeFuncDeriv,elCoord)
        nVecCont_unit, __ = calcNvecJdet(J,intExt)
        #tVec1Cont_unit,tVec2Cont_unit = calcTvec(J,nVecCont_unit)

        # assemble
        elnodalnormals[:, :, el] = nVecCont_unit
        #elnodaltangentials1[:, :, el] = tVec1Cont_unit
        #elnodaltangentials2[:, :, el] = tVec2Cont_unit
        
        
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
            #'elnodaltvec1':elnodaltangentials1, 
            #'elnodaltvec2':elnodaltangentials2
           }
    
    return contMesh

def discMeshConversion(contMesh,conf):
    """
    Transfers continuous Lagrangian elements into discontinuous elements by first mapping 
    each geometrical element into the isoparametric space and later evaluating the 
    discontinuous nodal positions for the physical approximation by collocation.
    Furthermore the normalized normal and tangential vectors in the discontinuous positions are calculated.
    All relevant properties of the discontinuous mesh (normal/tangential vectors, number of nodes and elements,
    nodal indices and coordinates, number of physical nodes per element, mesh tags etc.) 
    will be stored in a new dictionary.
    Note: While the order for the geometrical and physical mesh can differ, the element shape
    (triangular/quadrilateral) needs to be the same.
    
    [in]   contMesh     Dictionary containing the continuous geometrical mesh properties
    [in]   conf         Dictionary including all model configuration parameters
    [out]  discMesh     Dictionary containing the discontinuous physical mesh properties 
    """

    # initialize
    numNodPerEl = conf['numPhysNodes']
    numElements = contMesh['numElements'] # number elements (doesn't change for disc mesh)
    numNodes = numNodPerEl*numElements # number discontinuous nodes
    
    nodes = np.zeros((numNodes,3),dtype=float) 
    nodeTags = np.zeros(numNodes,dtype=int)
    elements = np.zeros((numElements,numNodPerEl),dtype=float)
    nodalnvec = np.zeros((numNodes,3),dtype=float)
    nodaltvec1 = np.zeros((numNodes,3),dtype=float)
    nodaltvec2 = np.zeros((numNodes,3),dtype=float)
    
    # evaluate the continuous Lagrangian polynomials at the discontinuous nodes
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],numNodPerEl,conf['discAlpha']) # isoparametric space coord
    shapeFunc = get_N(contMesh['elementType'], etaDisc)
    shapeFuncDeriv = get_dN(contMesh['elementType'], etaDisc)

    for el in range(numElements): # element loop

        # extract nodal information of geometrical continuous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        
        elements[el,:] = range(numNodPerEl*el,numNodPerEl*(el+1)) # new sortet node ids for disc mesh
        nodeTags[elements[el,:].astype(int)] = contMesh['elementTags'][el] # tag according to physical group element belongs to
        
        # Get mapped local coordinate system in discontinuous nodes
        discCoord = np.matmul(shapeFunc,elCoord) # discontinuous nodal coordinates of the mapped element 4x1x9 x 9x3 = 4x1x3
        
        J = calcJacobian(shapeFuncDeriv,elCoord)
        nVecDisc_unit, __ = calcNvecJdet(J,conf['intExt'])
        tVec1Disc_unit,tVec2Disc_unit = calcTvec(J,nVecDisc_unit)

        # fill matrices
        idx = slice(numNodPerEl*el,numNodPerEl*(el+1))
        nodes[idx,:] = discCoord[:,0,:]
        nodalnvec[idx,:] = nVecDisc_unit
        nodaltvec1[idx,:] = tVec1Disc_unit
        nodaltvec2[idx,:] = tVec2Disc_unit
                                                                   
    discMesh = {'nodes':nodes,
        'nodeTags':nodeTags,
        'groupTags':contMesh['groupTags'], # tags for physical groups do not change
        'elements':elements,
        'numNodes':numNodes,
        'numElements':numElements,
        'numNodPerEl':numNodPerEl,
        'nodalnvec':nodalnvec,
        'nodaltvec1':nodaltvec1, 
        'nodaltvec2':nodaltvec2         
       }
                                                                    
    return discMesh

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

from localCoordinates import calcTvec

def addTangentialsToDiscMesh(conf,contMesh,discMesh):
    """
    Calculates the normalized tangential vectors t1 and t2 in the 
    discontinuous node positions and adds them to the discMesh dictionary.
    
    [in]   contMesh     Dictionary containing the continuous geometrical mesh properties
    [in]   conf         Dictionary including all model configuration parameters
    [in]   discMesh     Dictionary containing the discontinuous physical mesh properties (incl. the unit normal vectors)
    """

    # initialize
    numNodPerEl = conf['numPhysNodes']
    
    nodaltvec1 = np.zeros_like(discMesh['nodalnvec'])
    nodaltvec2 = np.zeros_like(discMesh['nodalnvec'])    

    # evaluate the continuous Lagrangian polynomials at the discontinuous nodes
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],numNodPerEl,conf['discAlpha']) # isoparametric space coord
    shapeFuncDeriv = get_dN(contMesh['elementType'], etaDisc)

    for el in range(discMesh['numElements']): # element loop

        # extract nodal information of geometrical continuous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element

        # calculate tangentials out of the Jacobian and the unit normal vector
        idx = slice(numNodPerEl*el,numNodPerEl*(el+1))
        nVecDisc_unit = discMesh['nodalnvec'][idx,:]
        J = calcJacobian(shapeFuncDeriv,elCoord)
        tVec1Disc_unit,tVec2Disc_unit = calcTvec(J,nVecDisc_unit)

        # fill matrices
        nodaltvec1[idx,:] = tVec1Disc_unit
        nodaltvec2[idx,:] = tVec2Disc_unit
                                                                   
    discMesh = {
        'nodaltvec1':nodaltvec1, 
        'nodaltvec2':nodaltvec2         
       }
                                                                    
    return discMesh

