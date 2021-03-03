#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
from numba import njit

# element types following gmsh convention 
# http://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format
# and resulting meshio classification
# https://github.com/nschloe/meshio/blob/master/meshio/_common.py

@njit    
def evalContLocCoord(eltype):
    """
    Evaluate continous local coordinates of isoparametric element
    """    
    # 2D
    if eltype =="triangle": contLocCoord =np.array([[0.,0.],[1.,0.],[0.,1.]]) # 3-node triangle
    elif eltype =="quad": contLocCoord =np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]]) # 4-node quadrangle
    elif eltype =="triangle6": contLocCoord =np.array([[0.,0.],[1.,0.],[0.,1.],[0.5,0.],[0.5,0.5],[0.,0.5]]) # 6-node second order triangle
    elif eltype =="quad8": contLocCoord =np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.]])  # 8-node second order quadrangle
    elif eltype =="quad9": contLocCoord =np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.],[0.,0.]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
    
    return contLocCoord

#@njit
def evalDiscLocCoord(elementType,polynomialOrder,numPhysNodes,alpha):
    
    """
    Evaluate discontinous local coordinates of current collocation point on isoparametric element
    """
    
    etaBasis =[-1.+alpha,0.,1.-alpha]
    etaBasisTri = [alpha,1./2-alpha/2,1.-2*alpha]

    # 2D
    if elementType == "triangular" and polynomialOrder == 0:
       eta =np.array([[etaBasisTri[0],etaBasisTri[0]]])
    elif elementType == "quadrilateral" and polynomialOrder == 0:
       eta =np.array([[etaBasis[0],etaBasis[0]]]) 
    elif elementType == "triangular" and polynomialOrder == 1:
        eta =np.array([[etaBasisTri[0],etaBasisTri[0]],
                          [etaBasisTri[2],etaBasisTri[0]],
                          [etaBasisTri[0],etaBasisTri[2]]]) # 3-node triangle
    elif elementType == "quadrilateral" and polynomialOrder == 1: 
        eta =np.array([[etaBasis[0],etaBasis[0]],
                          [etaBasis[2],etaBasis[0]],
                          [etaBasis[2],etaBasis[2]],
                          [etaBasis[0],etaBasis[2]]]) # 4-node quadrangle
    elif elementType == "triangular" and polynomialOrder == 2: 
        eta =np.array([[etaBasisTri[0],etaBasisTri[0]],
                          [etaBasisTri[2],etaBasisTri[0]],
                          [etaBasisTri[0],etaBasisTri[2]],
                          [etaBasisTri[1],etaBasisTri[0]],
                          [etaBasisTri[1],etaBasisTri[1]],
                          [etaBasisTri[0],etaBasisTri[1]]]) # 6-node second order triangle
    elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 8: #check
        eta =np.array([[etaBasis[0],etaBasis[0]],
                           [etaBasis[2],etaBasis[0]],
                           [etaBasis[2],etaBasis[2]],
                           [etaBasis[0],etaBasis[2]],
                           [etaBasis[1],etaBasis[0]],
                           [etaBasis[2],etaBasis[1]],
                           [etaBasis[1],etaBasis[2]],
                           [etaBasis[0],etaBasis[1]]])   # 8-node second order quadrangle
    elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9: 
        eta =np.array([[etaBasis[0],etaBasis[0]],
                           [etaBasis[2],etaBasis[0]],
                           [etaBasis[2],etaBasis[2]],
                           [etaBasis[0],etaBasis[2]],
                           [etaBasis[1],etaBasis[0]],
                           [etaBasis[2],etaBasis[1]],
                           [etaBasis[1],etaBasis[2]],
                           [etaBasis[0],etaBasis[1]],
                           [etaBasis[1],etaBasis[1]]]) # 9-node second order quadrangle
    else:   raise ValueError('Not supported element type!')


    return eta