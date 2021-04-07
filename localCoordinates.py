#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
from numba import njit

@njit    
def evalContLocCoord(eltype):
    """
    Evaluates the continous nodal coordinates in the local, isoparametric space
    according to the meshio element classification 
    (https://github.com/nschloe/meshio/blob/master/meshio/_common.py).
    
    [in]   eltype   Element type of continous geometry
    [out]  etaCont  Continous local node coordinates
    """
    
    # 2D
    if eltype =="triangle": etaCont = np.array([[0.,0.],[1.,0.],[0.,1.]]) # 3-node triangle
    elif eltype =="quad": etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]]) # 4-node quadrangle
    elif eltype =="triangle6": etaCont = np.array([[0.,0.],[1.,0.],[0.,1.],[0.5,0.],[0.5,0.5],[0.,0.5]]) # 6-node second order triangle
    elif eltype =="quad8": etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.]])  # 8-node second order quadrangle
    elif eltype =="quad9": etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.],[0.,0.]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
    
    return etaCont

#@njit
def evalDiscLocCoord(elementShape,polynomialOrder,numPhysNodes,alpha):
    """
    Evaluates the discontinous nodal coordinates in the local, isoparametric space.
    
    [in]   elementShape         Element shape of continous geometry
    [in]   polynomialOrder      Order of Lagrangian polynomials for physics approximation
    [in]   numPhysNodes         Number of discontinous nodes, i.e. collocation points per element
    [in]   alpha                Discontinous mesh parameter
    [out]  etaDisc              Discontinous local node coordinates
    """
    
    etaDiscBasis =[-1.+alpha,0.,1.-alpha]
    etaDiscBasisTri = [alpha,1./2-alpha/2,1.-2*alpha]

    # 2D
    if elementShape == "triangular" and polynomialOrder == 0:
       etaDisc = np.array([[etaDiscBasisTri[0],etaDiscBasisTri[0]]])
    elif elementShape == "quadrilateral" and polynomialOrder == 0:
       etaDisc = np.array([[etaDiscBasis[0],etaDiscBasis[0]]]) 
    elif elementShape == "triangular" and polynomialOrder == 1:
        etaDisc = np.array([[etaDiscBasisTri[0],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[2],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[0],etaDiscBasisTri[2]]]) # 3-node triangle
    elif elementShape == "quadrilateral" and polynomialOrder == 1: 
        etaDisc = np.array([[etaDiscBasis[0],etaDiscBasis[0]],
                          [etaDiscBasis[2],etaDiscBasis[0]],
                          [etaDiscBasis[2],etaDiscBasis[2]],
                          [etaDiscBasis[0],etaDiscBasis[2]]]) # 4-node quadrangle
    elif elementShape == "triangular" and polynomialOrder == 2: 
        etaDisc = np.array([[etaDiscBasisTri[0],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[2],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[0],etaDiscBasisTri[2]],
                          [etaDiscBasisTri[1],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[1],etaDiscBasisTri[1]],
                          [etaDiscBasisTri[0],etaDiscBasisTri[1]]]) # 6-node second order triangle
    elif elementShape == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 8: #check
        etaDisc = np.array([[etaDiscBasis[0],etaDiscBasis[0]],
                           [etaDiscBasis[2],etaDiscBasis[0]],
                           [etaDiscBasis[2],etaDiscBasis[2]],
                           [etaDiscBasis[0],etaDiscBasis[2]],
                           [etaDiscBasis[1],etaDiscBasis[0]],
                           [etaDiscBasis[2],etaDiscBasis[1]],
                           [etaDiscBasis[1],etaDiscBasis[2]],
                           [etaDiscBasis[0],etaDiscBasis[1]]])   # 8-node second order quadrangle
    elif elementShape == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9: 
        etaDisc = np.array([[etaDiscBasis[0],etaDiscBasis[0]],
                           [etaDiscBasis[2],etaDiscBasis[0]],
                           [etaDiscBasis[2],etaDiscBasis[2]],
                           [etaDiscBasis[0],etaDiscBasis[2]],
                           [etaDiscBasis[1],etaDiscBasis[0]],
                           [etaDiscBasis[2],etaDiscBasis[1]],
                           [etaDiscBasis[1],etaDiscBasis[2]],
                           [etaDiscBasis[0],etaDiscBasis[1]],
                           [etaDiscBasis[1],etaDiscBasis[1]]]) # 9-node second order quadrangle
    else:   raise ValueError('Not supported element type!')

    return etaDisc