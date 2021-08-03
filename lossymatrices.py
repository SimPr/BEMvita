#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 16 17:14:30 2021

@author: Alexis Blanc <alexis1.blanc@tum.de>
"""

import numpy as np
from shapeIntFunc import get_dN, get_dNdisc, get_dNdisc_globCoord, get_dNdisc_tang
from localCoordinates import evalDiscLocCoord
from numba import njit
from scipy import sparse
from scipy.sparse import dok_matrix, diags

def DT1_DT2_matrices(conf,contMesh,discMesh):
    """
    get the global tangential matrices
    
    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
    [in]    contMesh           Dictionary containing the continuous geometrical mesh properties    
    [in]    discMesh           Dictionary containing the discontinuous mesh properties
    
    [out]   DT1_matrix         Global tangential matrix in t1 direction
    [out]   DT2_matrix         Global tangential matrix in t2 direction
    """
    # sparse matrices as DT1 and DT2 are not fully populated
    DT1_matrix = dok_matrix((discMesh['numNodes'],discMesh['numNodes']), dtype=np.float32)
    DT2_matrix = dok_matrix((discMesh['numNodes'],discMesh['numNodes']), dtype=np.float32)
    
    # useful parameter    
    numPhysNodes = conf['numPhysNodes'] # necessary because of get_dNdisc_tang that uses @njit
    
    # get the discontinuous coordinates and derivatives of shape and interpolation functions at the discontinuous nodes
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha']) # isoparametric space coord
    shapeFuncDeriv = get_dN(contMesh['elementType'], etaDisc)   
    intFuncDeriv = get_dNdisc(conf,conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaDisc)    

    for el in range(contMesh['numElements']): # element loop    
        # extract nodal information on physical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        
        # get the global derivatives of the interpolation functions (i.e. w.r.t. x/y/z) for the considered element
        intFuncDeriv_glob,J = get_dNdisc_globCoord(conf,shapeFuncDeriv,elCoord,intFuncDeriv)
        
        # get the tangential derivatives (i.e. tangential vectors) for the considered element
        intFuncDeriv_tang = get_dNdisc_tang(conf,intFuncDeriv_glob,J,numPhysNodes)
        
        # store them in the DT1 and DT2 global matrices
        DT1_matrix[numPhysNodes*el:numPhysNodes*(el+1),numPhysNodes*el:numPhysNodes*(el+1)] = intFuncDeriv_tang[:,0,:]
        DT2_matrix[numPhysNodes*el:numPhysNodes*(el+1),numPhysNodes*el:numPhysNodes*(el+1)] = intFuncDeriv_tang[:,1,:]
    
    # for better and faster arithmetic operations csr_matrix is more adapted
    DT1_matrix = sparse.csr_matrix(DT1_matrix)
    DT2_matrix = sparse.csr_matrix(DT2_matrix)
    
    return DT1_matrix,DT2_matrix

def get_globalvectors(discMesh):
    """
    Collect the coordinates of each nodal vector in vectors related to one global coordinate.
    
    [in]   discMesh     Discontinuous Mesh

    [out]  nx           Vector containing the x coordinates of each nodal normal vector
    [out]  ny           Vector containing the y coordinates of each nodal normal vector
    [out]  nz           Vector containing the z coordinates of each nodal normal vector
    [out]  t1x          Vector containing the x coordinates of each nodal tangential vector in etaX direction
    [out]  t1y          Vector containing the y coordinates of each nodal tangential vector in etaX direction
    [out]  t1z          Vector containing the z coordinates of each nodal tangential vector in etaX direction
    [out]  t2x          Vector containing the x coordinates of each nodal tangential vector in etaY direction
    [out]  t2y          Vector containing the y coordinates of each nodal tangential vector in etaY direction
    [out]  t2z          Vector containing the z coordinates of each nodal tangential vector in etaY direction
    """
    
    nx = discMesh['nodalnvec'][:,0]
    ny = discMesh['nodalnvec'][:,1]
    nz = discMesh['nodalnvec'][:,2]
    
    t1x = discMesh['nodaltvec1'][:,0]
    t1y = discMesh['nodaltvec1'][:,1]
    t1z = discMesh['nodaltvec1'][:,2]
    
    t2x = discMesh['nodaltvec2'][:,0]
    t2y = discMesh['nodaltvec2'][:,1]
    t2z = discMesh['nodaltvec2'][:,2]
    
    return nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z

def corresponding_matrix(vec):
    """
    Create the sparse diagonal matrix corresponding to the given vector
    
    [in]   n            vector

    [out]  D_vec        sparse diagonal matrix
    """

    D_vec = sparse.csr_matrix(diags(vec,0))
    
    return D_vec

@njit
def transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,vecx,vecy,vecz):
    """
    Transform a vector from the global to the local coordinate systems

    [in]  nx            Vector containing the x coordinates of each nodal normal vector
    [in]  ny            Vector containing the y coordinates of each nodal normal vector
    [in]  nz            Vector containing the z coordinates of each nodal normal vector
    [in]  t1x           Vector containing the x coordinates of each nodal tangential vector in etaX direction
    [in]  t1y           Vector containing the y coordinates of each nodal tangential vector in etaX direction
    [in]  t1z           Vector containing the z coordinates of each nodal tangential vector in etaX direction
    [in]  t2x           Vector containing the x coordinates of each nodal tangential vector in etaY direction
    [in]  t2y           Vector containing the y coordinates of each nodal tangential vector in etaY direction
    [in]  t2z           Vector containing the z coordinates of each nodal tangential vector in etaY direction
    [in]  vecx          Vector containing the x coordinates of the vector to write in the local coordinate system
    [in]  vecy          Vector containing the y coordinates of the vector to write in the local coordinate system
    [in]  vecz          Vector containing the z coordinates of the vector to write in the local coordinate system
    
    [out] vecn          Normal local coordinates of the considered vector
    [out] vect1         Tangential local coordinates in the t1 direction of the considered vector
    [out] vect2         Tangential local coordinates in the t2 direction of the considered vector
    """
    
    vecn = nx*vecx + ny*vecy + nz*vecz
    vect1 = t1x*vecx + t1y*vecy + t1z*vecz
    vect2 = t2x*vecx + t2y*vecy + t2z*vecz
    
    return vecn,vect1,vect2

@njit
def transLoctoGlob(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,vecn,vect1,vect2):
    """
    Transform a vector from the local to the global coordinate systems

    [in]  nx            Vector containing the x coordinates of each nodal normal vector
    [in]  ny            Vector containing the y coordinates of each nodal normal vector
    [in]  nz            Vector containing the z coordinates of each nodal normal vector
    [in]  t1x           Vector containing the x coordinates of each nodal tangential vector in etaX direction
    [in]  t1y           Vector containing the y coordinates of each nodal tangential vector in etaX direction
    [in]  t1z           Vector containing the z coordinates of each nodal tangential vector in etaX direction
    [in]  t2x           Vector containing the x coordinates of each nodal tangential vector in etaY direction
    [in]  t2y           Vector containing the y coordinates of each nodal tangential vector in etaY direction
    [in]  t2z           Vector containing the z coordinates of each nodal tangential vector in etaY direction
    [in]  vecn          Normal local coordinates of the considered vector
    [in]  vect1         Tangential local coordinates in the t1 direction of the considered vector
    [in]  vect2         Tangential local coordinates in the t2 direction of the considered vector

    [out] vecx          Vector containing the x coordinates of the vector to write in the local coordinate system
    [out] vecy          Vector containing the y coordinates of the vector to write in the local coordinate system
    [out] vecz          Vector containing the z coordinates of the vector to write in the local coordinate system
    
    """
    
    vecx = nx*vecn + t1x*vect1 + t2x*vect2
    vecy = ny*vecn + t1y*vect1 + t2y*vect2
    vecz = nz*vecn + t1z*vect1 + t2z*vect2
    
    return vecx,vecy,vecz