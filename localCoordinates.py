#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np

# element types following gmsh convention 
# http://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format
# and resulting meshio classification
# https://github.com/nschloe/meshio/blob/master/meshio/_common.py
    
def evalContLocCoord(eltype):
    """
    Evaluate continous local coordinates of isoparametric element

    """    
    contLocCoord ={
    
        # 1D
        "line": np.array([[-1,0],[1,0]]), # 2-node line
        "line3": np.array([[-1,0],[1,0],[0,0]]), # 3-node second order line
        # 2D
        "triangle": np.array([[0,0],[1,0],[0,1]]), # 3-node triangle
        "quad": np.array([[-1,-1],[1,-1],[1,1],[-1,1]]), # 4-node quadrangle
        "triangle6": np.array([[0,0],[1,0],[0,1],[0.5,0],[0.5,0.5],[0,0.5]]), # 6-node second order triangle
        "quad8": np.array([[-1,-1],[1,-1],[1,1],[-1,1],[0,-1],[1,0],[0,1],[-1,0]]),  # 8-node second order quadrangle
        "quad9": np.array([[-1,-1],[1,-1],[1,1],[-1,1],[0,-1],[1,0],[0,1],[-1,0],[0,0]]) # 9-node second order quadrangle
    }
    return contLocCoord.get(eltype, 'Not supported type')

def evalDiscLocCoord(eltype,alpha):
    """
    Evaluate discontinous local coordinates of current collocation point on isoparametric element
    """
    
    etaBasis =[-1+alpha,0,1-alpha]
    etaBasisTri = [alpha,1/2-alpha/2,1-2*alpha]

    eta  ={ 
        # 1D
        "line": np.array([etaBasis[0],etaBasis[2]]), # 2-node line
        "line3": np.array(etaBasis) , # 3-node second order line
        # 2D
        "triangle": np.array([[etaBasisTri[0],etaBasisTri[0]],
                          [etaBasisTri[2],etaBasisTri[0]],
                          [etaBasisTri[0],etaBasisTri[2]]]), # 3-node triangle
        "quad": np.array([[etaBasis[0],etaBasis[0]],
                          [etaBasis[2],etaBasis[0]],
                          [etaBasis[2],etaBasis[2]],
                          [etaBasis[0],etaBasis[2]]]), # 4-node quadrangle
        "triangle6": np.array([[etaBasisTri[0],etaBasisTri[0]],
                          [etaBasisTri[2],etaBasisTri[0]],
                          [etaBasisTri[0],etaBasisTri[2]],
                          [etaBasisTri[1],etaBasisTri[0]],
                          [etaBasisTri[1],etaBasisTri[1]],
                          [etaBasisTri[0],etaBasisTri[1]]]), # 6-node second order triangle
        "quad8": np.array([[etaBasis[0],etaBasis[0]],
                           [etaBasis[2],etaBasis[0]],
                           [etaBasis[2],etaBasis[2]],
                           [etaBasis[0],etaBasis[2]],
                           [etaBasis[1],etaBasis[0]],
                           [etaBasis[2],etaBasis[1]],
                           [etaBasis[1],etaBasis[2]],
                           [etaBasis[0],etaBasis[1]]]),   # 8-node second order quadrangle
        "quad9": np.array([[etaBasis[0],etaBasis[0]],
                           [etaBasis[2],etaBasis[0]],
                           [etaBasis[2],etaBasis[2]],
                           [etaBasis[0],etaBasis[2]],
                           [etaBasis[1],etaBasis[0]],
                           [etaBasis[2],etaBasis[1]],
                           [etaBasis[1],etaBasis[2]],
                           [etaBasis[0],etaBasis[1]],
                           [etaBasis[1],etaBasis[1]]]) # 9-node second order quadrangle
    }
        
    return eta.get(eltype, 'Not supported type')