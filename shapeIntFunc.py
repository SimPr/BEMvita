#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 14:22:11 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def NiX(eltype, eta):
    """
    get shape function
    """
    etaX,etaY = [*eta[:]]
    eltypes ={
        # 2D
        3:np.array([[(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                    [-(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                    [(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                    [-(etaY/2 + 1/2)*(etaX/2 - 1/2)]]) # 4-node quadrangle
       }
    return eltypes.get(eltype, 'Not supported type') 

def NigradX(eltype, eta):
    """
    get shape function derivative
    """
    try: etaX,etaY,etaZ = [*eta[:]]
    except ValueError: etaX,etaY = [*eta[:]]
    eltypes ={
        # 2D
        3:np.array([[etaY/4 - 1./4,   etaX/4 - 1./4],
                    [1./4 - etaY/4, - etaX/4 - 1./4],
                    [etaY/4 + 1./4,   etaX/4 + 1./4],
                    [- etaY/4 - 1./4, 1./4 - etaX/4]]) # 4-node quadrangle
       }
    return eltypes.get(eltype, 'Not supported type') 

def NiXDiscSurf(nodesPerEl,alpha,order,eta):
    """
    Get local coordinates of the discontinous element
    """
    etaX,etaY = [*eta[:]]
    etaZ = 1 - alpha
    if nodesPerEl == 3: #for triangular elements (nodes per element)
        if order == 0:
            Ni = [1.0]
        elif order == 1: #tbd define b
            Ni = [[(2-4*b-2.*etaX)/(4-12*b)],[(1-4*b+etaX-etaY-etaX*etaY)/(4-12*b)],[(1-4*b+etaX+etaY+etaX*etaY)/(4-12*b)]] 
    else:
        if order == 0:# constant polynomials, 1-node quadrailateral element
            Ni = [1.0]
        elif order == 1: # linear polynomials, 4-node quadrilateral element
            Ni = [[(1/2 - etaX/(2*etaZ))*(1/2 - etaY/(2*etaZ))],
                          [(1/2 + etaX/(2*etaZ))*(1/2 - etaY/(2*etaZ))],
                          [(1/2 + etaX/(2*etaZ))*(1/2 + etaY/(2*etaZ))],
                          [(1/2 - etaX/(2*etaZ))*(1/2 + etaY/(2*etaZ))]]
        elif order == 2: # quadratic polynomials, 9-node quadrilateral element
            Ni = [[(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(1-(etaY**2/etaZ**2))]]
    return np.array(Ni)