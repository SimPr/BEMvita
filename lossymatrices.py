#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 16 17:14:30 2021

@author: Alexis Blanc <alexis1.blanc@tum.de>
"""

import numpy as np
from shapeIntFunc import get_dN, get_dNdisc, get_dNdisc_globCoord, get_dNdisc_tang
from localCoordinates import evalDiscLocCoord

def DT1_DT2_matrices(conf,contMesh,discMesh):
    """
    get the global tangential matrices
    
    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
    [in]    contMesh           Continuous mesh    
    [in]    discMesh           Discontinuous mesh
    
    [out]   DT1_matrix         Global tangential matrix in t1 direction
    [out]   DT2_matrix         Global tangential matrix in t2 direction
    """
    
    DT1_matrix = np.zeros((discMesh['numNodes'],discMesh['numNodes']), dtype=float)
    DT2_matrix = np.zeros((discMesh['numNodes'],discMesh['numNodes']), dtype=float)
    
    numPhysNodes = conf['numPhysNodes'] # Necessary because of dNdisc_tangential that uses @njit
    
   
    # get the discontinuous coordinates and derivatives of shape and interpolation functions
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha']) # isoparametric space coord
    shapeFuncDeriv = get_dN(contMesh['elementType'], etaDisc)        
    intFuncDeriv = get_dNdisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaDisc)    

    for el in range(contMesh['numElements']): # element loop
    
        # extract nodal information on physical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        
        # get tangential vectors for the considered element
        intFuncDeriv_glob,J3D = get_dNdisc_globCoord(conf,shapeFuncDeriv,elCoord,etaDisc,intFuncDeriv)
        intFuncDeriv_tang = get_dNdisc_tang(intFuncDeriv_glob,J3D,etaDisc,numPhysNodes)
        
        # store them in the global matrices
        DT1_matrix[numPhysNodes*el:numPhysNodes*(el+1),numPhysNodes*el:numPhysNodes*(el+1)] = intFuncDeriv_tang [:,0,:]
        DT2_matrix[numPhysNodes*el:numPhysNodes*(el+1),numPhysNodes*el:numPhysNodes*(el+1)] = intFuncDeriv_tang [:,1,:]
    
    return DT1_matrix,DT2_matrix


