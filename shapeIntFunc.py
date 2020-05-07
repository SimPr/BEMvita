#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 14:22:11 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def NiX(eltype, xiEtaZeta):
    """
    get shape function
    """
    xi,eta = [*xiEtaZeta[:]]
    eltypes ={
        # 2D
        3:np.array([[(eta/2 - 1/2)*(xi/2 - 1/2)],
                    [-(eta/2 - 1/2)*(xi/2 + 1/2)],
                    [(eta/2 + 1/2)*(xi/2 + 1/2)],
                    [-(eta/2 + 1/2)*(xi/2 - 1/2)]]) # 4-node quadrangle
       }
    return eltypes.get(eltype, 'Not supported type') 

def NigradX(eltype, xiEtaZeta):
    """
    get shape function derivative
    """
    try: xi,eta,zeta = [*xiEtaZeta[:]]
    except ValueError: xi,eta = [*xiEtaZeta[:]]
    eltypes ={
        # 2D
        3:np.array([[eta/4 - 1./4,   xi/4 - 1./4],
                    [1./4 - eta/4, - xi/4 - 1./4],
                    [eta/4 + 1./4,   xi/4 + 1./4],
                    [- eta/4 - 1./4, 1./4 - xi/4]]) # 4-node quadrangle
       }
    return eltypes.get(eltype, 'Not supported type') 

def NiXDiscSurf(nodesPerEl,alpha,order,xiEtaZeta):
    """
    Get local coordinates of the discontinous element
    """
    xi,eta = [*xiEtaZeta[:]]
    zeta = 1 - alpha
    if nodesPerEl == 3: #for triangular elements (nodes per element)
        if order == 0:
            Ni = [1.0]
        elif order == 1: #tbd define b
            Ni = [[(2-4*b-2.*xi)/(4-12*b)],[(1-4*b+xi-eta-xi*eta)/(4-12*b)],[(1-4*b+xi+eta+xi*eta)/(4-12*b)]] 
    else:
        if order == 0:# constant polynomials, 1-node quadrailateral element
            Ni = [1.0]
        elif order == 1: # linear polynomials, 4-node quadrilateral element
            Ni = [[(1/2 - xi/(2*zeta))*(1/2 - eta/(2*zeta))],
                          [(1/2 + xi/(2*zeta))*(1/2 - eta/(2*zeta))],
                          [(1/2 + xi/(2*zeta))*(1/2 + eta/(2*zeta))],
                          [(1/2 - xi/(2*zeta))*(1/2 + eta/(2*zeta))]]
        elif order == 2: # quadratic polynomials, 9-node quadrilateral element
            Ni = [[(xi**2/(2*zeta**2) - xi/(2*zeta))*(eta**2/(2*zeta**2) - eta/(2*zeta))],
                          [(xi**2/(2*zeta**2) + xi/(2*zeta))*(eta**2/(2*zeta**2) - eta/(2*zeta))],
                          [(xi**2/(2*zeta**2) + xi/(2*zeta))*(eta**2/(2*zeta**2) + eta/(2*zeta))],
                          [(xi**2/(2*zeta**2) - xi/(2*zeta))*(eta**2/(2*zeta**2) + eta/(2*zeta))],
                          [(1-(xi**2/zeta**2))*(eta**2/(2*zeta**2) - eta/(2*zeta))],
                          [(xi**2/(2*zeta**2) + xi/(2*zeta))*(1-(eta**2/zeta**2))],
                          [(1-(xi**2/zeta**2))*(eta**2/(2*zeta**2) + eta/(2*zeta))],
                          [(xi**2/(2*zeta**2) - xi/(2*zeta))*(1-(eta**2/zeta**2))],
                          [(1-(xi**2/zeta**2))*(1-(eta**2/zeta**2))]]
    return np.array(Ni)