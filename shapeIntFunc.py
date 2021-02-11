#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 14:43:44 2020

@author: simonep
"""
import numpy as np
from numba import njit

#@njit
def Ni(eltype, eta):
    """
    Evaluate shape function for continous nodes at current point in isoparametric space
    """

    try:
        etaX = eta[:,0]
        etaY = eta[:,1]
    except IndexError: # for readmesh routine eta consists of only one DOF
        etaX = eta[0]
        etaY = eta[1]
        
    lengthEqualizer = np.ones_like(etaX)

    # 1D
    if eltype == "line": shapeFunc = np.array([[1/2 - etaX/2],[etaX/2 + 1/2]]) # 2-node line
    elif eltype == "line3": shapeFunc =np.array([[etaX*(etaX/2 - 1/2)],[-(etaX - 1)*(etaX + 1)],[etaX*(etaX/2 + 1/2)]]) # 3-node second order line
    # 2D
    elif eltype == "triangle":shapeFunc =np.array([[1 - etaX - etaY],[etaX],[etaY]]) # 3-node triangle
    elif eltype == "quad": shapeFunc =np.array([[(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                    [-(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                    [(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                    [-(etaY/2 + 1/2)*(etaX/2 - 1/2)]]) # 4-node quadrangle
    elif eltype == "triangle6": shapeFunc =np.array([[(1 - etaX - etaY) * (1 - 2*etaX - 2*etaY)],
                    [etaX * (2*etaX - 1)],
                    [etaY * (2*etaY - 1)],
                    [4 * etaX * (1 - etaX - etaY)],
                    [4 * etaX * etaY],
                    [4 * etaY * (1 - etaX - etaY)]]) # 6-node second order triangle
    elif eltype == "quad8": shapeFunc =np.array([[etaY*etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                         [etaY*etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2)],
                         [-etaY*(etaY/2 - 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 + 1/2)*(etaY - 1)*(etaY + 1)],
                         [-etaY*(etaY/2 + 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 - 1/2)*(etaY - 1)*(etaY + 1)]])  # 8-node second order quadrangle
    elif eltype == "quad9": shapeFunc =np.array([[etaY*etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                         [etaY*etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2)],
                         [-etaY*(etaY/2 - 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 + 1/2)*(etaY - 1)*(etaY + 1)],
                         [-etaY*(etaY/2 + 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 - 1/2)*(etaY - 1)*(etaY + 1)],
                         [(etaY - 1)*(etaY + 1)*(etaX - 1)*(etaX + 1)]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')

    return shapeFunc.T

#@njit
def dNi(eltype, eta):
    """
    Evaluate jacobian (shape function derivative) for continous nodes at current point in isoparametric space
    """

    try:
        etaX = eta[:,0]
        etaY = eta[:,1]
    except IndexError: # for readmesh routine eta consists of only one DOF
        etaX = eta[0]
        etaY = eta[1]
     
    lengthEqualizer = np.ones_like(etaX)
    
    # 1D
    if eltype == "line": shapeFuncDer =np.array([[-1/2*lengthEqualizer],[1/2*lengthEqualizer]]) # 2-node line
    elif eltype == "line3": shapeFuncDer =np.array([[etaX - 1/2],[-2*etaX],[etaX + 1/2]]) # 3-node second order line
    # 2D
    elif eltype == "triangle": shapeFuncDer =np.array([[-lengthEqualizer, -lengthEqualizer],
                               [lengthEqualizer, 0*lengthEqualizer],[0*lengthEqualizer, lengthEqualizer]]) # 3-node triangle
    elif eltype == "quad": shapeFuncDer =np.array([[etaY/4 - 1/4,   etaX/4 - 1/4],
                    [1/4 - etaY/4, - etaX/4 - 1/4],
                    [etaY/4 + 1/4,   etaX/4 + 1/4],
                    [- etaY/4 - 1/4, 1/4 - etaX/4]]) # 4-node quadrangle
    elif eltype == "triangle6": shapeFuncDer =np.array([[4*etaY + 4*etaX - 3, 4*etaY + 4*etaX - 3],
                          [4*etaX - 1, 0*lengthEqualizer],
                          [0*lengthEqualizer, 4*etaY - 1],
                          [4 - 8*etaX - 4*etaY, -4*etaX],
                          [4*etaY, 4*etaX],
                          [-4*etaY, 4 - 4*etaX - 8*etaY]]) # 6-node second order triangle
    elif eltype == "quad8": shapeFuncDer =np.array([[etaY*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [etaY*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [- etaY*(etaY/2 - 1/2)*(etaX - 1) - etaY*(etaY/2 - 1/2)*(etaX + 1), - (etaY/2 - 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 + 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 + 1/2)*(etaY - 1) - etaX*(etaX/2 + 1/2)*(etaY + 1)],
                          [- etaY*(etaY/2 + 1/2)*(etaX - 1) - etaY*(etaY/2 + 1/2)*(etaX + 1), - (etaY/2 + 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 - 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 - 1/2)*(etaY - 1) - etaX*(etaX/2 - 1/2)*(etaY + 1)]])  # 8-node second order quadrangle
    elif eltype == "quad9": shapeFuncDer =np.array([[etaY*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [etaY*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [- etaY*(etaY/2 - 1/2)*(etaX - 1) - etaY*(etaY/2 - 1/2)*(etaX + 1), - (etaY/2 - 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 + 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 + 1/2)*(etaY - 1) - etaX*(etaX/2 + 1/2)*(etaY + 1)],
                          [- etaY*(etaY/2 + 1/2)*(etaX - 1) - etaY*(etaY/2 + 1/2)*(etaX + 1), - (etaY/2 + 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 - 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 - 1/2)*(etaY - 1) - etaX*(etaX/2 - 1/2)*(etaY + 1)],
                          [(etaY - 1)*(etaY + 1)*(etaX - 1) + (etaY - 1)*(etaY + 1)*(etaX + 1), (etaY - 1)*(etaX - 1)*(etaX + 1) + (etaY + 1)*(etaX - 1)*(etaX + 1)]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
    
    return shapeFuncDer.T
    

#@njit
def NiDisc(eltype,alpha,eta):
    """
    Evaluate interpolation function (shape function for discontinous nodes) at current collocation point in isoparametric space
    """

    try:
        etaX = eta[:,0]
        etaY = eta[:,1]
    except IndexError: # for readmesh routine eta consists of only one DOF
        etaX = eta[0]
        etaY = eta[1]
    
    etaZ = 1 - alpha
    
    # 1D
    #if eltype =="line": intFunc =np.array(), # 2-node line
    #elif eltype =="line3": intFunc =np.array(), # 3-node second order line
    # 2D
    if eltype =="triangle": intFunc = np.array([[(1-etaX-etaY-alpha)/(1-3*alpha)],
                             [(etaX-alpha)/(1-3*alpha)],
                             [(etaY-alpha)/(1-3*alpha)]]) # 3-node triangle

    elif eltype == 'tri3': intFunc = np.array([[(2 -4*alpha-2*etaX)/(4-12*alpha)],
                                               [(1-4*alpha+etaX-etaY-etaX*etaY)/(4-12*alpha)],
                                               [(1-4*alpha+etaX+etaY+etaX*etaY)/(4-12*alpha)]
                                               ])

    elif eltype =="quad": intFunc =np.array([[(1/2 - etaX/(2*etaZ))*(1/2 - etaY/(2*etaZ))],
                          [(1/2 + etaX/(2*etaZ))*(1/2 - etaY/(2*etaZ))],
                          [(1/2 + etaX/(2*etaZ))*(1/2 + etaY/(2*etaZ))],
                          [(1/2 - etaX/(2*etaZ))*(1/2 + etaY/(2*etaZ))]]) # 4-node quadrangle
    elif eltype =="triangle6": intFunc = np.array([[(1-etaX-etaY-alpha)/(1-3*alpha)*(2*(1-etaX-etaY-alpha)/(1-3*alpha)-1)],
                               [(etaX-alpha)/(1-3*alpha)*(2*(etaX-alpha)/(1-3*alpha)-1)],
                               [(etaY-alpha)/(1-3*alpha)*(2*(etaY-alpha)/(1-3*alpha)-1)],
                               [4*(etaX-alpha)/(1-3*alpha)*(1-etaX-etaY-alpha)/(1-3*alpha)],
                               [4*(etaX-alpha)/(1-3*alpha)*(etaY-alpha)/(1-3*alpha)],
                               [4*(etaY-alpha)/(1-3*alpha)*(1-etaX-etaY-alpha)/(1-3*alpha)]]) # 6-node second order triangle
    elif eltype =="quad8": intFunc =np.array([[(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))]])  # 8-node second order quadrangle
    elif eltype =="quad9": intFunc =np.array([[(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(1-(etaY**2/etaZ**2))]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
        
    return intFunc.T

#@njit
def dNi_MappedTri(eltype, eta):
    """
    Evaluate jacobian (shape function derivative) for continous nodes at current point in isoparametric space.
    The nodes were mapped from triangle coordinates into iso quad elements, by projecting corner 
    gamma1 = gamma2 = 0 onto side etaX = -1 (do Rego Silva p. 23), which results in a different derivation.
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
        
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if eltype =="triangle": mappedShapeFuncDer=np.array([[-0.5*lengthEqualizer, 0*lengthEqualizer],[0.25*(1-etaY), 0.25*(-1-etaX)],[0.25*(1+etaY), 0.25*(1+etaX)]]) # 3-node triangle
    #elif eltype =="triangle6": np.array() # 6-node second order triangle
    else: raise ValueError('Not supported element type!')
        
    return mappedShapeFuncDer.T



