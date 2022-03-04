#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 14:43:44 2020

@author: simonep
"""
from localCoordinates import mappingQuadToTri

import numpy as np
#from numba import njit
#@njit doesn't work due to conversion of lists in numpy arrays inside the functions

def get_N(elementType,eta):
    """
    Evaluates the continuous Lagrange shape functions at the current points
    based on their local coordinates and the element type. The evaluation is done 
    in isoparametric space on the domain [-1,1] x [-1,1] for quadrangular and 
    on [0,1] x [0,1] for triangular elements. Taken from []. 
    
    [in]    elementType        Element type of continuous geometry
    [in]    eta                Local quadr./triang. Gauss point/physical node coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   N.T                Evaluated continuous shape functions
                               Structure: points x polynomials, acc. to number definition nodes 
    """

    etaX = eta[:,0]
    etaY = eta[:,1]

    if elementType == "triangle": # 3-node triangle
        N = np.array([[1-etaX-etaY],
                      [etaX],
                      [etaY]]) 
    elif elementType == "quad": # 4-node quadrangle
        N = np.array([[(etaY/2-1/2)*(etaX/2-1/2)],
                      [-(etaY/2-1/2)*(etaX/2+1/2)],
                      [(etaY/2+1/2)*(etaX/2+1/2)],
                      [-(etaY/2+1/2)*(etaX/2-1/2)]]) 
    elif elementType == "triangle6": # 6-node second order triangle
        N = np.array([[(1-etaX-etaY)*(1-2*etaX-2*etaY)],
                      [etaX*(2*etaX-1)],
                      [etaY*(2*etaY-1)],
                      [4*etaX*(1-etaX-etaY)],
                      [4*etaX*etaY],
                      [4*etaY*(1-etaX-etaY)]]) 
    elif elementType == "quad9": # 9-node second order quadrangle
        N = np.array([[etaY*etaX*(etaY/2-1/2)*(etaX/2-1/2)],
                      [etaY*etaX*(etaY/2-1/2)*(etaX/2+1/2)],
                      [etaY*etaX*(etaY/2+1/2)*(etaX/2+1/2)],
                      [etaY*etaX*(etaY/2+1/2)*(etaX/2-1/2)],
                      [-etaY*(etaY/2-1/2)*(etaX-1)*(etaX+1)],
                      [-etaX*(etaX/2+1/2)*(etaY-1)*(etaY+1)],
                      [-etaY*(etaY/2+1/2)*(etaX-1)*(etaX+1)],
                      [-etaX*(etaX/2-1/2)*(etaY-1)*(etaY+1)],
                      [(etaY-1)*(etaY+1)*(etaX-1)*(etaX+1)]]) 
    else: raise ValueError('Not supported element type!')

    return N[:,0,:].T

def get_dN(elementType,eta):
    """
    Evaluates the first derivarives of the continuous Lagrange shape functions, 
    which represents the jacobian matrix for the isoparametric mapping,
    at the current points based on their local coordinates and the element type. 
    The evaluation is done in isoparametric space on the domain [-1,1] x [-1,1] 
    for quadrangular and on [0,1] x [0,1] for triangular elements.

    [in]    elementType        Element type of continuous geometry
    [in]    eta                Local quadr./triang. Gauss point/geometrical/physical node coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   dN.T               Evaluated first derivatives of the continuous shape functions
                               Structure: points x detaX,detaY x polynomials, acc. to number definition nodes 
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
     
    lengthEqualizer = np.ones_like(etaX)
    
    if elementType == "triangle": # 3-node triangle
        dN = np.array([[-lengthEqualizer,   -lengthEqualizer],
                       [lengthEqualizer,    0*lengthEqualizer],
                       [0*lengthEqualizer,  lengthEqualizer]]) 
    elif elementType == "quad": # 4-node quadrangle
        dN = np.array([[etaY/4-1/4,         etaX/4-1/4],
                       [1/4-etaY/4,         -etaX/4-1/4],
                       [etaY/4+1/4,         etaX/4+1/4],
                       [-etaY/4-1/4,        1/4-etaX/4]]) 
    elif elementType == "triangle6": # 6-node second order triangle
        dN = np.array([[4*etaY+4*etaX-3,    4*etaY+4*etaX-3],
                       [4*etaX-1,           0*lengthEqualizer],
                       [0*lengthEqualizer,  4*etaY-1],
                       [4-8*etaX-4*etaY,    -4*etaX],
                       [4*etaY,             4*etaX],
                       [-4*etaY,            4-4*etaX-8*etaY]]) 
    elif elementType == "quad9": # 9-node second order quadrangle
        dN = np.array([[etaY*(etaY/2-1/2)*(etaX/2-1/2)+(etaY*etaX*(etaY/2-1/2))/2,      etaX*(etaY/2-1/2)*(etaX/2-1/2)+(etaY*etaX*(etaX/2-1/2))/2],
                       [etaY*(etaY/2-1/2)*(etaX/2+1/2)+(etaY*etaX*(etaY/2-1/2))/2,      etaX*(etaY/2-1/2)*(etaX/2+1/2)+(etaY*etaX*(etaX/2+1/2))/2],
                       [etaY*(etaY/2+1/2)*(etaX/2+1/2)+(etaY*etaX*(etaY/2+1/2))/2,      etaX*(etaY/2+1/2)*(etaX/2+1/2)+(etaY*etaX*(etaX/2+1/2))/2],
                       [etaY*(etaY/2+1/2)*(etaX/2-1/2)+(etaY*etaX*(etaY/2+1/2))/2,      etaX*(etaY/2+1/2)*(etaX/2-1/2)+(etaY*etaX*(etaX/2-1/2))/2],
                       [-etaY*(etaY/2-1/2)*(etaX-1)-etaY*(etaY/2-1/2)*(etaX+1),         -(etaY/2-1/2)*(etaX-1)*(etaX+1)-(etaY*(etaX-1)*(etaX+1))/2],
                       [-(etaX/2+1/2)*(etaY-1)*(etaY+1)-(etaX*(etaY-1)*(etaY+1))/2,     -etaX*(etaX/2+1/2)*(etaY-1)-etaX*(etaX/2+1/2)*(etaY+1)],
                       [-etaY*(etaY/2+1/2)*(etaX-1)-etaY*(etaY/2+1/2)*(etaX+1),         -(etaY/2+1/2)*(etaX-1)*(etaX+1)-(etaY*(etaX-1)*(etaX+1))/2],
                       [-(etaX/2-1/2)*(etaY-1)*(etaY+1)-(etaX*(etaY-1)*(etaY+1))/2,     -etaX*(etaX/2-1/2)*(etaY-1)-etaX*(etaX/2-1/2)*(etaY+1)],
                       [(etaY-1)*(etaY+1)*(etaX-1)+(etaY-1)*(etaY+1)*(etaX+1),          (etaY-1)*(etaX-1)*(etaX+1)+(etaY+1)*(etaX-1)*(etaX+1)]]) 
    else: raise ValueError('Not supported element type!')
    
    return dN.T

def get_dN_mappedTriToQuad(elementType,eta):
    """
    Evaluates the first derivarives of the continuous Lagrange shape functions
    at the current points based on their local coordinates and the 
    triangular element type. The function was mapped from isoparametric trianglular
    to quadrilaterial coordinates (s. mapping functions in localCoordinates.py), 
    by projecting corner gamma1 = gamma2 = 0 onto side etaX = -1. 
    This results in a different derivation and an additional determinant. 

    [in]    elementType        Element type of continuous geometry
    [in]    eta                Local quadr. Gauss point coordinates
    [out]   dN_mapped.T        Evaluated first derivatives of the continuous shape functions with mapped coordinates
                               Structure: points x detaX,detaY x polynomials, acc. to number definition nodes 
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
        
    lengthEqualizer = np.ones_like(etaX)
    
    if elementType =="triangle": # 3-node triangle
        dN_mapped = np.array([[-0.5*lengthEqualizer,    0*lengthEqualizer],
                              [0.25*(1-etaY),           -0.25*(1+etaX)],
                              [0.25*(1+etaY),           0.25*(1+etaX)]]) 
    elif elementType =="triangle6": # 6-node second order triangle
        dN_mapped = np.array([[etaX-0.5,                                0*lengthEqualizer],
                              [0.25*(etaX*(1-etaY)**2+etaY**2-etaY),    0.25*(etaX**2*(etaY-1)+etaX*(2*etaY-1)+etaY)],
                              [0.25*(etaX*(1+etaY)**2+etaY**2+etaY),    0.25*(etaX**2*(etaY+1)+etaX*(2*etaY+1)+etaY)],
                              [etaX*(etaY-1),                           0.5*(etaX**2-1)],
                              [-0.5*(etaX+1)*(etaY-1)*(etaY+1),         -0.5*(etaX+1)**2*etaY],
                              [etaX*(-1-etaY),                          0.5*(1-etaX**2)]])
    
    else: raise ValueError('Not supported element type!')
        
    return dN_mapped.T
    
def get_Ndisc(elementShape,polynomialOrder,numPhysNodes,alpha,eta):
    """
    Evaluates the discontinuous Lagrange shape functions, which represents the 
    interpolation functions to approximate the physical quantities, 
    at the current points based on their local coordinates and the 
    element type. The evaluation is done in isoparametric space on the domain 
    [-1,1] x [-1,1] for quadrangular and on [0,1] x [0,1] for triangular elements.     
    
    [in]    elementShape       Element shape of continuous geometry
    [in]    polynomialOrder    Order or Lagrange polynomials for physics approximation
    [in]    numPhysNodes       Number of discontinuous nodes, i.e. collocation points per element
    [in]    alpha              Value specifiying the distance between the discontinuous nodes and the edge of the continuous element
    [in]    eta                Local quadr./triang. Gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   Ndisc.T            Evaluated discontinuous shape functions
                               Structure: points x polynomials, acc. to number definition nodes 
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
              
    alphaFac1 = 1-alpha
    alphaFac2 = 1-3*alpha
    
    lengthEqualizer = np.ones_like(etaX)  

    if polynomialOrder == 0: # 1-node triangle or quadrangle
        Ndisc = np.array([[1*lengthEqualizer]]) 
    elif elementShape == "triangular" and polynomialOrder == 1: # 3-node triangle
        Ndisc = np.array([[(1-etaX-etaY-alpha)/alphaFac2],
                          [(etaX-alpha)/alphaFac2],
                          [(etaY-alpha)/alphaFac2]]) 
    elif elementShape == "quadrilateral" and polynomialOrder == 1: # 4-node quadrangle
        Ndisc = np.array([[(1/2-etaX/(2*alphaFac1))*(1/2-etaY/(2*alphaFac1))],
                          [(1/2+etaX/(2*alphaFac1))*(1/2-etaY/(2*alphaFac1))],
                          [(1/2+etaX/(2*alphaFac1))*(1/2+etaY/(2*alphaFac1))],
                          [(1/2-etaX/(2*alphaFac1))*(1/2+etaY/(2*alphaFac1))]]) 
    elif elementShape == "triangular" and polynomialOrder == 2: # 6-node second order triangle
        Ndisc = np.array([[(1-etaX-etaY-alpha)/alphaFac2*(2*(1-etaX-etaY-alpha)/alphaFac2-1)],
                          [(etaX-alpha)/alphaFac2*(2*(etaX-alpha)/alphaFac2-1)],
                          [(etaY-alpha)/alphaFac2*(2*(etaY-alpha)/alphaFac2-1)],
                          [4*(etaX-alpha)/alphaFac2*(1-etaX-etaY-alpha)/alphaFac2],
                          [4*(etaX-alpha)/alphaFac2*(etaY-alpha)/alphaFac2],
                          [4*(etaY-alpha)/alphaFac2*(1-etaX-etaY-alpha)/alphaFac2]]) 
    elif elementShape == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9: # 9-node second order quadrangle
        Ndisc = np.array([[(etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1))],
                          [(1-(etaX**2/alphaFac1**2))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(1-(etaY**2/alphaFac1**2))],
                          [(1-(etaX**2/alphaFac1**2))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(1-(etaY**2/alphaFac1**2))],
                          [(1-(etaX**2/alphaFac1**2))*(1-(etaY**2/alphaFac1**2))]]) 
    else: raise ValueError('Not supported element type!')
        
    return Ndisc[:,0,:].T

def getAllShapeIntFunctions(conf,elementType,GP_dict):
    """
    Evaluates the continuous Lagrange shape functions, 
    their first derivatives (jacobian matrix) and the discontinuous Lagrange shape functions
    (interpolation functions) for all possible Gauss integration orders, which 
    can be used for regular integration.
    
    [in]    elementType        Element type of continuous geometry
    [in]    conf               Configuration dictionary including properties for discontinuous physics approximation
    [in]    GPdict             Dictionary including the local 2D quadrilateral coordinates for all Gauss integration orders
    [out]   shapeInt_ dict     Dictionary including the shape, interpolation and shape function derivates for all Gauss integration order
    """
    
    shapeInt_dict = {}
    valList = list(GP_dict.values())
    numGP_keys = list(GP_dict.keys())
    etaGPs = [valList[idx]['etaGP'] for idx in range(len(valList))]
     
    for etaGP,numGP_key in zip(etaGPs,numGP_keys):
    
        # shape function derivative
        if conf['elementShape'] == 'triangular':
            # mapping of Gauss quad coordinates from singular/regularIntegration() 
            # onto triangle (according to geometry nodes) for further integration
            # shape function derivate (dNi()) and jacobian change due to coordinate transformation
            dN = get_dN_mappedTriToQuad(elementType, etaGP) # shape function derivative for jacobian        
            etaGP = mappingQuadToTri(etaGP) # overwrite eta with local quad Gauss point coordinates mapped onto triangle element
        else:              
            dN = get_dN(elementType, etaGP)
            
        # shape function
        N = get_N(elementType, etaGP)
        
        # interpolation function 
        Ndisc = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaGP) 
        
        shapeInt_dict[numGP_key]={'shapeFunc':N,'intFunc':Ndisc,'shapeFuncDer':dN}
        
    return shapeInt_dict 

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

def get_dNdisc(elementShape,polynomialOrder,numPhysNodes,alpha,eta):
    """
    Evaluates the first derivarives of the discontinuous Lagrange shape functions, 
    which represents the jacobian matrix for the isoparametric mapping,
    at the current points based on their local coordinates and the element type.
    The evaluation is done in isoparametric space on the domain [-1,1] x [-1,1] 
    for quadrangular and on [0,1] x [0,1] for triangular elements.

    [in]    elementShape       Element shape of continuous geometry
    [in]    polynomialOrder    Order of Lagrange polynomials for physics approximation
    [in]    numPhysNodes       Number of discontinuous nodes, i.e. collocation points per element
    [in]    alpha              Value specifiying the distance between the discontinuous nodes and the edge of the continuous element
    [in]    eta                Local quadr./triang. Gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"                               
    [out]   dNdisc.T           Evaluated first derivatives of the discontinuous shape functions
                               Structure: points x detaX,detaY x polynomials, acc. to number definition nodes 
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
    
    alphaFac1 = 1-alpha
    alphaFac2 = 1-3*alpha
     
    lengthEqualizer = np.ones_like(etaX)
    
    if polynomialOrder == 0: # 1-node triangle or quadrangle
        dNdisc = np.array([[0*lengthEqualizer,                                  0*lengthEqualizer,                                           0*lengthEqualizer]]) 
    elif elementShape == "triangular" and polynomialOrder == 1: # 3-node triangle
        dNdisc = np.array([[-lengthEqualizer/alphaFac2,                         -lengthEqualizer/alphaFac2,                                  0*lengthEqualizer],
                           [lengthEqualizer/alphaFac2,                          0*lengthEqualizer,                                           0*lengthEqualizer],
                           [0*lengthEqualizer,                                  lengthEqualizer/alphaFac2,                                   0*lengthEqualizer]])
    elif elementShape == "quadrilateral" and polynomialOrder == 1: # 4-node quadrangle
        dNdisc = np.array([[-1/(2*alphaFac1)*(1/2-etaY/(2*alphaFac1)),          -1/(2*alphaFac1)*(1/2-etaX/(2*alphaFac1)),                   0*lengthEqualizer],
                           [1/(2*alphaFac1)*(1/2-etaY/(2*alphaFac1)),            -1/(2*alphaFac1)*(1/2+etaX/(2*alphaFac1)),                  0*lengthEqualizer],
                           [1/(2*alphaFac1)*(1/2+etaY/(2*alphaFac1)),            1/(2*alphaFac1)*(1/2+etaX/(2*alphaFac1)),                   0*lengthEqualizer],
                           [-1/(2*alphaFac1)*(1/2+etaY/(2*alphaFac1)),           1/(2*alphaFac1)*(1/2-etaX/(2*alphaFac1)),                   0*lengthEqualizer]])
    elif elementShape == "triangular" and polynomialOrder == 2: # 6-node second order triangle
        dNdisc = np.array([[-4*(1-etaX-etaY-alpha)/alphaFac2**2+1/alphaFac2,    -4*(1-etaX-etaY-alpha)/alphaFac2**2+1/alphaFac2,             0*lengthEqualizer],
                           [(4/alphaFac2**2)*(etaX-alpha)-1/alphaFac2,           0*lengthEqualizer,                                          0*lengthEqualizer],
                           [0*lengthEqualizer,                                   (4/alphaFac2**2)*(etaY-alpha)-1/alphaFac2*lengthEqualizer,  0*lengthEqualizer],
                           [4/alphaFac2**2*(1-2*etaX-etaY),                      (-4/alphaFac2**2)*(etaX-alpha),                             0*lengthEqualizer],
                           [(4/alphaFac2**2)*(etaY-alpha),                       (4/alphaFac2**2)*(etaX-alpha),                              0*lengthEqualizer],
                           [(-4/alphaFac2**2)*(etaY-alpha),                      (4/alphaFac2**2)*(1-etaX-2*etaY),                           0*lengthEqualizer]])
    elif elementShape == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9: # 9-node second order quadrangle
        dNdisc = np.array([[(etaX/alphaFac1**2-1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),      (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY/alphaFac1**2-1/(2*alphaFac1)),      0*lengthEqualizer],
                           [(etaX/alphaFac1**2+1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),      (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY/alphaFac1**2-1/(2*alphaFac1)),      0*lengthEqualizer],
                           [(etaX/alphaFac1**2+1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),      (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY/alphaFac1**2+1/(2*alphaFac1)),      0*lengthEqualizer],
                           [(etaX/alphaFac1**2-1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),      (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY/alphaFac1**2+1/(2*alphaFac1)),      0*lengthEqualizer],
                           [-2*etaX/alphaFac1**2*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),                     (1-etaX**2/alphaFac1**2)*(etaY/alphaFac1**2-1/(2*alphaFac1)),                           0*lengthEqualizer],
                           [(etaX/alphaFac1**2+1/(2*alphaFac1))*(1-etaY**2/alphaFac1**2),                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(-2*etaY/alphaFac1**2),                   0*lengthEqualizer],
                           [-2*etaX/alphaFac1**2*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),                     (1-etaX**2/alphaFac1**2)*(etaY/alphaFac1**2+1/(2*alphaFac1)),                           0*lengthEqualizer],
                           [(etaX/alphaFac1**2-1/(2*alphaFac1))*(1-etaY**2/alphaFac1**2),                           (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(-2*etaY/alphaFac1**2),                   0*lengthEqualizer],
                           [-2*etaX/alphaFac1**2*(1-etaY**2/alphaFac1**2),                                          (1-etaX**2/alphaFac1**2)*(-2*etaY/alphaFac1**2),                                        0*lengthEqualizer]])
    else: raise ValueError('Not supported element type!')
    
    return dNdisc.T