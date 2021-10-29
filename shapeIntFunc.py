#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 14:43:44 2020

@author: simonep
"""
from localCoordinates import mappingQuadToTri

import numpy as np
#from numba import njit

#@njit doesn't work due to changing input/output sizes or functions calls

def get_N(elementType, eta):
    """
    Evaluates the continuous Lagrange shape functions at the current gauss points
    based on the element type and the local coordinates. The evaluation is done 
    in isoparametric space on the domain [-1,1] x [-1,1] for quadrangular and 
    on [0,1] x [0,1] for triangular elements. Taken from []. 
    
    [in]    elementType        Element type of continuous geometry
    [in]    eta                Local quadr./triang. gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   N                  Evaluated continuous shape functions
    """

    etaX = eta[:,0]
    etaY = eta[:,1]

    if elementType == "triangle":N = np.array([[1-etaX-etaY],
                                          [etaX],
                                          [etaY]]) # 3-node triangle
    elif elementType == "quad": N = np.array([[(etaY/2-1/2)*(etaX/2-1/2)],
                                         [-(etaY/2-1/2)*(etaX/2+1/2)],
                                         [(etaY/2+1/2)*(etaX/2+1/2)],
                                         [-(etaY/2+1/2)*(etaX/2-1/2)]]) # 4-node quadrangle
    elif elementType == "triangle6": N = np.array([[(1-etaX-etaY)*(1-2*etaX-2*etaY)],
                                              [etaX*(2*etaX-1)],
                                              [etaY*(2*etaY-1)],
                                              [4*etaX*(1-etaX-etaY)],
                                              [4*etaX*etaY],
                                              [4*etaY*(1-etaX-etaY)]]) # 6-node second order triangle
    # elif elementType == "quad8": N = np.array([[]])  # 8-node second order quadrangle
    elif elementType == "quad9": N = np.array([[etaY*etaX*(etaY/2-1/2)*(etaX/2-1/2)],
                                          [etaY*etaX*(etaY/2-1/2)*(etaX/2+1/2)],
                                          [etaY*etaX*(etaY/2+1/2)*(etaX/2+1/2)],
                                          [etaY*etaX*(etaY/2+1/2)*(etaX/2-1/2)],
                                          [-etaY*(etaY/2-1/2)*(etaX-1)*(etaX+1)],
                                          [-etaX*(etaX/2+1/2)*(etaY-1)*(etaY+1)],
                                          [-etaY*(etaY/2+1/2)*(etaX-1)*(etaX+1)],
                                          [-etaX*(etaX/2-1/2)*(etaY-1)*(etaY+1)],
                                          [(etaY-1)*(etaY+1)*(etaX-1)*(etaX+1)]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')

    return N.T

def get_dN(elementType, eta):
    """
    Evaluates the first derivarives of the continuous Lagrange shape functions, 
    which represents the jacobian matrix for the isoparametric mapping,
    at the current gauss points based on the element type and the local coordinates. 
    The evaluation is done in isoparametric space on the domain [-1,1] x [-1,1] 
    for quadrangular and on [0,1] x [0,1] for triangular elements. Taken from [].

    [in]    elementType        Element type of continuous geometry
    [in]    eta                Local quadr./triang. gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   dN                 Evaluated first derivatives of the continuous shape functions
                               1st column: dNdEta1, 2nd column: dNdEta2
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
     
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if elementType == "triangle": dN = np.array([[-lengthEqualizer,-lengthEqualizer],
                                            [lengthEqualizer,0*lengthEqualizer],
                                            [0*lengthEqualizer,lengthEqualizer]]) # 3-node triangle
    elif elementType == "quad": dN = np.array([[etaY/4-1/4,etaX/4-1/4],
                                          [1/4-etaY/4,-etaX/4-1/4],
                                          [etaY/4+1/4,etaX/4+1/4],
                                          [-etaY/4-1/4,1/4-etaX/4]]) # 4-node quadrangle
    elif elementType == "triangle6": dN = np.array([[4*etaY+4*etaX-3,4*etaY+4*etaX-3],
                                               [4*etaX-1,0*lengthEqualizer],
                                               [0*lengthEqualizer,4*etaY-1],
                                               [4-8*etaX-4*etaY,-4*etaX],
                                               [4*etaY,4*etaX],
                                               [-4*etaY,4-4*etaX-8*etaY]]) # 6-node second order triangle
    # elif elementType == "quad8": dN = np.array([[]])  # 8-node second order quadrangle
    elif elementType == "quad9": dN = np.array([[etaY*(etaY/2-1/2)*(etaX/2-1/2)+(etaY*etaX*(etaY/2-1/2))/2,etaX*(etaY/2-1/2)*(etaX/2-1/2)+(etaY*etaX*(etaX/2-1/2))/2],
                                           [etaY*(etaY/2-1/2)*(etaX/2+1/2)+(etaY*etaX*(etaY/2-1/2))/2,etaX*(etaY/2-1/2)*(etaX/2+1/2)+(etaY*etaX*(etaX/2+1/2))/2],
                                           [etaY*(etaY/2+1/2)*(etaX/2+1/2)+(etaY*etaX*(etaY/2+1/2))/2,etaX*(etaY/2+1/2)*(etaX/2+1/2)+(etaY*etaX*(etaX/2+1/2))/2],
                                           [etaY*(etaY/2+1/2)*(etaX/2-1/2)+(etaY*etaX*(etaY/2+1/2))/2,etaX*(etaY/2+1/2)*(etaX/2-1/2)+(etaY*etaX*(etaX/2-1/2))/2],
                                           [-etaY*(etaY/2-1/2)*(etaX-1)-etaY*(etaY/2-1/2)*(etaX+1),-(etaY/2-1/2)*(etaX-1)*(etaX+1)-(etaY*(etaX-1)*(etaX+1))/2],
                                           [-(etaX/2+1/2)*(etaY-1)*(etaY+1)-(etaX*(etaY-1)*(etaY+1))/2,-etaX*(etaX/2+1/2)*(etaY-1)-etaX*(etaX/2+1/2)*(etaY+1)],
                                           [-etaY*(etaY/2+1/2)*(etaX-1)-etaY*(etaY/2+1/2)*(etaX+1),-(etaY/2+1/2)*(etaX-1)*(etaX+1)-(etaY*(etaX-1)*(etaX+1))/2],
                                           [-(etaX/2-1/2)*(etaY-1)*(etaY+1)-(etaX*(etaY-1)*(etaY+1))/2,-etaX*(etaX/2-1/2)*(etaY-1)-etaX*(etaX/2-1/2)*(etaY+1)],
                                           [(etaY-1)*(etaY+1)*(etaX-1)+(etaY-1)*(etaY+1)*(etaX+1),(etaY-1)*(etaX-1)*(etaX+1)+(etaY+1)*(etaX-1)*(etaX+1)]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
    
    return dN.T

def get_dN_mappedTriToQuad(elementType, eta):
    """
    Evaluates the first derivarives of the continuous Lagrange shape functions
    at the current gauss points based on the triangular element type and 
    the local coordinates. The function was mapped from isoparametric trianglular
    to quadrilaterial coordinates (s. mapping functions in localCoordinates.py), 
    by projecting corner gamma1 = gamma2 = 0 onto side etaX = -1. 
    This results in a different derivation and an additional determinant. 
    Taken from [].

    [in]    elementType        Element type of continuous geometry
    [in]    eta                Local quadr. gauss point coordinates
    [out]   dN_mapped          Evaluated first derivatives of the continuous shape functions with mapped coordinates
                               1st column: dN_mapped_dEta1, 2nd column: dN_mapped_dEta2
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
        
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if elementType =="triangle": dN_mapped = np.array([[-0.5*lengthEqualizer,0*lengthEqualizer],
                                                  [0.25*(1-etaY),-0.25*(1+etaX)],
                                                  [0.25*(1+etaY),0.25*(1+etaX)]]) # 3-node triangle
    # elif elementType =="triangle6": dN_mapped = np.array([[etaX-0.5,0*lengthEqualizer],
    #                                                  [0.25*(1-etaY)*(etaX-etaY-etaX*etaY),-0.25*(1+etaX)*(etaX-etaY-etaX*etaY)],
    #                                                  [0.25*(1+etaY)*(etaX+etaY+etaX*etaY),0.25*(1+etaX)*(etaX+etaY+etaX*etaY)],
    #                                                  [-etaX*(1-etaY),-0.5*(1-etaX*etaX)],
    #                                                  [0.25*(1+etaY)*(1-etaY)*(2*etaX+2),-0.5*(1+etaX)*(1+etaX)*etaY],
    #                                                  [-etaX*(1+etaY),0.5*(1-etaX*etaX)]]) # 6-node second order triangle
    elif elementType =="triangle6": dN_mapped = np.array([[etaX-0.5,0*lengthEqualizer],
                                                     [0.25*(etaX*(1-etaY)**2+etaY**2-etaY),0.25*(etaX**2*(etaY-1)+etaX*(2*etaY-1)+etaY)],
                                                     [0.25*(etaX*(1+etaY)**2+etaY**2+etaY),0.25*(etaX**2*(etaY+1)+etaX*(2*etaY+1)+etaY)],
                                                     [etaX*(etaY-1),0.5*(etaX**2-1)],
                                                     [-0.5*(etaX+1)*(etaY-1)*(etaY+1),-0.5*(etaX+1)**2*etaY],
                                                     [etaX*(-1-etaY),0.5*(1-etaX**2)]]) # 6-node second order triangle
    
    else: raise ValueError('Not supported element type!')
        
    return dN_mapped.T
    
def get_Ndisc(elementType,polynomialOrder,numPhysNodes,alpha,eta):
    """
    Evaluates the discontinuous Lagrange shape functions, which represents the 
    interpolation functions to approetaXmate the physical quantities, 
    at the current gauss points. The evaluation is done in isoparametric space on the domain 
    [-1,1] x [-1,1] for quadrangular and on [0,1] x [0,1] for triangular elements.     
    Taken from [].
    
    [in]    elementType        Element type of continuous geometry
    [in]    polynomialOrder    Order or Lagrange polynomials for physics approximation
    [in]    numPhysNodes       Number of discontinuous nodes, i.e. collocation points per element
    [in]    alpha              Value specifiying the distance between the discontinuous nodes and the edge of the continuous element
    [in]    eta                Local quadr./triang. gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   Ndisc              Evaluated discontinuous shape functions
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
              
    alphaFac1 = 1-alpha
    alphaFac2 = 1-3*alpha
    
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if polynomialOrder == 0:
        Ndisc = np.array([[1*lengthEqualizer]]) # 1-node triangle or quadrangle
    elif elementType == "triangular" and polynomialOrder == 1:
        Ndisc = np.array([[(1-etaX-etaY-alpha)/alphaFac2],
                             [(etaX-alpha)/alphaFac2],
                             [(etaY-alpha)/alphaFac2]]) # 3-node triangle
    elif elementType == "quadrilateral" and polynomialOrder == 1:
        Ndisc = np.array([[(1/2-etaX/(2*alphaFac1))*(1/2-etaY/(2*alphaFac1))],
                          [(1/2+etaX/(2*alphaFac1))*(1/2-etaY/(2*alphaFac1))],
                          [(1/2+etaX/(2*alphaFac1))*(1/2+etaY/(2*alphaFac1))],
                          [(1/2-etaX/(2*alphaFac1))*(1/2+etaY/(2*alphaFac1))]]) # 4-node quadrangle
    elif elementType == "triangular" and polynomialOrder == 2:
        Ndisc = np.array([[(1-etaX-etaY-alpha)/alphaFac2*(2*(1-etaX-etaY-alpha)/alphaFac2-1)],
                          [(etaX-alpha)/alphaFac2*(2*(etaX-alpha)/alphaFac2-1)],
                          [(etaY-alpha)/alphaFac2*(2*(etaY-alpha)/alphaFac2-1)],
                          [4*(etaX-alpha)/alphaFac2*(1-etaX-etaY-alpha)/alphaFac2],
                          [4*(etaX-alpha)/alphaFac2*(etaY-alpha)/alphaFac2],
                          [4*(etaY-alpha)/alphaFac2*(1-etaX-etaY-alpha)/alphaFac2]]) # 6-node second order triangle
    # elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 8:
    #     Ndisc = np.array([[]])  # 8-node second order quadrangle
    elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9:
        Ndisc = np.array([[(etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1))],
                          [(1-(etaX**2/alphaFac1**2))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(1-(etaY**2/alphaFac1**2))],
                          [(1-(etaX**2/alphaFac1**2))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1))],
                          [(etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(1-(etaY**2/alphaFac1**2))],
                          [(1-(etaX**2/alphaFac1**2))*(1-(etaY**2/alphaFac1**2))]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
        
    return Ndisc.T

def getAllShapeIntFunctions(conf,elementType,GP_dict):
    """
    Evaluates the continuous Lagrange shape functions, 
    their first derivatives (jacobian matrix) and the discontinuous Lagrange shape functions
    (interpolation functions) for all possible gauss integration orders, which 
    can be used for regular integration.
    
    [in]    elementType        Element type of continuous geometry
    [in]    conf               Configuration dictionary including properties for discontinuous physics approximation
    [in]    GPdict             Dictionary including the local 2D quadrilateral coordinates for all gauss integration orders
    [out]   shapeInt_ dict     Dictionary including the shape, interpolation and shape function derivates for all gauss integration order
    """
    
    shapeInt_dict = {}
    valList = list(GP_dict.values())
    numGP_keys = list(GP_dict.keys())
    etaGPs = [valList[idx]['etaGP'] for idx in range(len(valList))]
     
    for etaGP,numGP_key in zip(etaGPs,numGP_keys):
    
        # shape function derivative
        if conf['elementShape'] == 'triangular':
            # mapping of gaussian quad coordinates from singular/regularIntegration() 
            # onto triangle (according to geometry nodes) for further integration
            # shape function derivate (dNi()) and jacobian change due to coordinate transformation
            dN = get_dN_mappedTriToQuad(elementType, etaGP) # shape function derivative for jacobian        
            etaGP = mappingQuadToTri(etaGP) # overwrite eta with local quad gauss point coordinates mapped onto triangle element
        else:              
            dN = get_dN(elementType, etaGP)
            
        # shape function
        N = get_N(elementType, etaGP)
        
        # interpolation function 
        Ndisc = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaGP) 
        
        shapeInt_dict[numGP_key]={'shapeFunc':N,'intFunc':Ndisc,'shapeFuncDer':dN}
        
    return shapeInt_dict 


def calcJacobian (shapeFuncDeriv,elCoord):
    """
    Calculate the Jacobian matrix for mapping
    the 3D x,y,z coordinates to 2D isoparametric coordinates.
    Taken from [Wu2000 p. 53].
    
    [in]     shapeFuncDeriv   First derivarive of the continuous shape functions evaluated at either the gaussian points x or the collocation points y 
    [in]     elCoord          Real space coordinates of the continuous nodes on the current element
    [out]    J                Rectangular Jacobian matrix
    """
       
    J = np.matmul(shapeFuncDeriv,elCoord)

    return J
    

def calcNvecJdet(J,intExt):
    """
    Calculate the unit normal vector and the Jacobian 
    determinant for the isoparametric mapping.
    Taken from [Wu2000 p. 53].
    
    [in]     J          Rectangular Jacobian matrix 
    [in]     intExt     Direction of normal vector, depending on interior/exterior analysis type
    [out]    nVec_unit  Unit normal vector in geometrical nodes or gaussian/collocation points
    [out]    Jdet       Determinant for mapping and gauss integration in isoparametric space
    """
    
    nVec = np.cross(J[:,0,:],J[:,1,:]) # normal vector
    Jdet = np.linalg.norm(nVec,axis=1) # jacobian determinante
    nVec_unit = nVec/Jdet[:,None]*intExt # unit normal vector
    
    return nVec_unit,Jdet

def calcTvec(J,nVec_unit):
    """
    Calculate the unit tangential vectors at the discontinuous nodes
    
    [in]     J                Rectangular Jacobian matrix
    [in]     nVec_unit        Unit normal vector (already orientated according to interior/exterior problem)    
    [out]    tVec1_unit       Unit tangential vector in geometrical nodes or collocation points in etaX direction
    [out]    tVec2_unit       Unit tangential vector in geometrical nodes or collocation points in etaY direction
    """
    
    # Vectors t1
    tVec1 = J[:,0,:] # tangential vectors in etaX direction
    tVec1_norm = np.linalg.norm(tVec1,axis=1)
    tVec1_unit = tVec1/tVec1_norm[:,None]
    
    # Vectors t2
    tVec2 = np.cross(nVec_unit,tVec1_unit) # creation of vectors t2 which respect the orientation of the (t1,t2,n) coordinate system
    tVec2_norm = np.linalg.norm(tVec2,axis=1)
    tVec2_unit = tVec2/tVec2_norm[:,None]
    
    return tVec1_unit,tVec2_unit


