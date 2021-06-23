#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 14:43:44 2020

@author: simonep
"""
from localCoordinates import mappingQuadToTri, evalDiscLocCoord

import numpy as np
from numba import njit

#@njit doesn't work due to changing input/output sizes or functions calls

def get_N(elementType, eta):
    """
    Evaluates the continuous Lagrange shape functions at the current gauss points
    based on the element type and the local coordinates. The evaluation is done 
    in isoparametric space on the domain [-1,1] x [-1,1] for quadrangular and 
    on [0,1] x [0,1] for triangular elements. Taken from []. 
    
    [in]    elementType        Element type of continous geometry
    [in]    eta                Local quadr./triang. gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   N                  Evaluated continuous shape functions
    """

    etaX = eta[:,0]
    etaY = eta[:,1]

    if elementType == "triangle":
        N = np.array([[1-etaX-etaY],
                      [etaX],
                      [etaY]]) # 3-node triangle
        
    elif elementType == "quad":
        N = np.array([[(etaY/2-1/2)*(etaX/2-1/2)],
                      [-(etaY/2-1/2)*(etaX/2+1/2)],
                      [(etaY/2+1/2)*(etaX/2+1/2)],
                      [-(etaY/2+1/2)*(etaX/2-1/2)]]) # 4-node quadrangle
        
    elif elementType == "triangle6": 
        N = np.array([[(1-etaX-etaY)*(1-2*etaX-2*etaY)],
                      [etaX*(2*etaX-1)],
                      [etaY*(2*etaY-1)],
                      [4*etaX*(1-etaX-etaY)],
                      [4*etaX*etaY],
                      [4*etaY*(1-etaX-etaY)]]) # 6-node second order triangle
        
    # elif elementType == "quad8": N = np.array([[]])  # 8-node second order quadrangle
    elif elementType == "quad9":
        N = np.array([[etaY*etaX*(etaY/2-1/2)*(etaX/2-1/2)],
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

    [in]    elementType        Element type of continous geometry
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

    [in]    elementType        Element type of continous geometry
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

def computeCoefficentTriangularInterFunction(conf,polynomialOrder):
    """
    Evaluates the coefficients of the interpolation functions for the
    triangular mesh

    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
    [in]    polynomialOrder    Order or Lagrange polynomials for physics approetaXmation
    
    [out]   sol                Coefficients of the functions

    """
    # get the discontinuous coordinates of triangular element
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])
   
    # computation of the coefficients for the discontinuous interpolation functions for the 3-nodes triangle
    if polynomialOrder == 1:
        A = np.array([[1,etaDisc[0][0],etaDisc[0][1]],[1,etaDisc[1][0],etaDisc[1][1]],[1,etaDisc[2][0],etaDisc[2][1]]])
        b = np.array([[1,0,0],[0,1,0],[0,0,1]])
        
        sol = np.linalg.solve(A,b).T
        
    # computation of the coefficients for the discontinuous interpolation functions for the 6-nodes triangle
    else:
        A = np.array([[1,etaDisc[0][0],etaDisc[0][1],etaDisc[0][0]*etaDisc[0][1],etaDisc[0][0]**2,etaDisc[0][1]**2],
                      [1,etaDisc[1][0],etaDisc[1][1],etaDisc[1][0]*etaDisc[1][1],etaDisc[1][0]**2,etaDisc[1][1]**2],
                      [1,etaDisc[2][0],etaDisc[2][1],etaDisc[2][0]*etaDisc[2][1],etaDisc[2][0]**2,etaDisc[2][1]**2],
                      [1,etaDisc[3][0],etaDisc[3][1],etaDisc[3][0]*etaDisc[3][1],etaDisc[3][0]**2,etaDisc[3][1]**2],
                      [1,etaDisc[4][0],etaDisc[4][1],etaDisc[4][0]*etaDisc[4][1],etaDisc[4][0]**2,etaDisc[4][1]**2],
                      [1,etaDisc[5][0],etaDisc[5][1],etaDisc[5][0]*etaDisc[5][1],etaDisc[5][0]**2,etaDisc[5][1]**2]])
        b = np.array([[1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,1,0,0,0],[0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1]])
        
        sol = np.linalg.solve(A,b).T
    
    return sol
    
def get_Ndisc(conf,elementType,polynomialOrder,numPhysNodes,alpha,eta):
    """
    Evaluates the discontinuous Lagrange shape functions, which represents the 
    interpolation functions to approetaXmate the physical quantities, 
    at the current gauss points. The evaluation is done in isoparametric space on the domain 
    [-1,1] x [-1,1] for quadrangular and on [0,1] x [0,1] for triangular elements.     
    Taken from [].
    
    [in]    elementType        Element type of continous geometry
    [in]    polynomialOrder    Order or Lagrange polynomials for physics approetaXmation
    [in]    numPhysNodes       Number of discontinous nodes, i.e. collocation points per element
    [in]    alpha              Value specifiying the distance between the discontinous nodes and the edge of the continous element
    [in]    eta                Local quadr./triang. gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   Ndisc              Evaluated discontinuous shape functions
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
    
    # parameter for the coefficients of the interpolation function    
    if elementType == "quadrilateral":
        alphaFac1 = 1-alpha
    else:
        sol = computeCoefficentTriangularInterFunction(conf,polynomialOrder)
    
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if polynomialOrder == 0:
        Ndisc = np.array([[1*lengthEqualizer]]) # 1-node triangle or quadrangle
        
    elif elementType == "triangular" and polynomialOrder == 1:
        Ndisc = np.array([[sol[0][0]+sol[0][1]*etaX+sol[0][2]*etaY],
                             [sol[1][0]+sol[1][1]*etaX+sol[1][2]*etaY],
                             [sol[2][0]+sol[2][1]*etaX+sol[2][2]*etaY]]) # 3-node triangle
        
    elif elementType == "quadrilateral" and polynomialOrder == 1:
        Ndisc = np.array([[(1/2-etaX/(2*alphaFac1))*(1/2-etaY/(2*alphaFac1))],
                          [(1/2+etaX/(2*alphaFac1))*(1/2-etaY/(2*alphaFac1))],
                          [(1/2+etaX/(2*alphaFac1))*(1/2+etaY/(2*alphaFac1))],
                          [(1/2-etaX/(2*alphaFac1))*(1/2+etaY/(2*alphaFac1))]]) # 4-node quadrangle
        
    elif elementType == "triangular" and polynomialOrder == 2:
        Ndisc = np.array([[sol[0][0]+sol[0][1]*etaX+sol[0][2]*etaY+sol[0][3]*etaX*etaY+sol[0][4]*etaX**2+sol[0][5]*etaY**2],
                          [sol[1][0]+sol[1][1]*etaX+sol[1][2]*etaY+sol[1][3]*etaX*etaY+sol[1][4]*etaX**2+sol[1][5]*etaY**2],
                          [sol[2][0]+sol[2][1]*etaX+sol[2][2]*etaY+sol[2][3]*etaX*etaY+sol[2][4]*etaX**2+sol[2][5]*etaY**2],
                          [sol[3][0]+sol[3][1]*etaX+sol[3][2]*etaY+sol[3][3]*etaX*etaY+sol[3][4]*etaX**2+sol[3][5]*etaY**2],
                          [sol[4][0]+sol[4][1]*etaX+sol[4][2]*etaY+sol[4][3]*etaX*etaY+sol[4][4]*etaX**2+sol[4][5]*etaY**2],
                          [sol[5][0]+sol[5][1]*etaX+sol[5][2]*etaY+sol[5][3]*etaX*etaY+sol[5][4]*etaX**2+sol[5][5]*etaY**2]]) # 3-node triangle  
    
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
    
    else: 
        raise ValueError('Not supported element type!')
        
    return Ndisc.T

def get_dNdisc(conf,elementType,polynomialOrder,numPhysNodes,alpha,eta):
    """
    Evaluates the derivatives of the discontinuous interpolation functions 
    used to approetaXmate the physical quantities. The evaluation is done in isoparametric space on the domain 
    [-1,1] x [-1,1] for quadrangular and on [0,1] x [0,1] for triangular elements.     
    
    [in]    elementType        Element type of continous geometry
    [in]    polynomialOrder    Order or Lagrange polynomials for physics approetaXmation
    [in]    numPhysNodes       Number of discontinous nodes, i.e. collocation points per element
    [in]    alpha              Value specifiying the distance between the discontinous nodes and the edge of the continous element
    [in]    eta                Local quadr./triang. gauss point coordinates
                               Note: For simplicity triang. coordinates are also named "eta" instead of "gamma"
    [out]   dNdisc             Evaluated derivatives of the interpolation functions
    """
    
    etaX = eta[:,0]
    etaY = eta[:,1]
    
    if elementType == "quadrilateral":
        alphaFac1 = 1-alpha
    else:
         sol = computeCoefficentTriangularInterFunction(conf,polynomialOrder)
    
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if polynomialOrder == 0:
        dNdisc = np.array([[0*lengthEqualizer,0*lengthEqualizer,0*lengthEqualizer]]) # 1-node triangle or quadrangle
   
    elif elementType == "triangular" and polynomialOrder == 1:
        dNdisc = np.array([[sol[0][1]*lengthEqualizer,sol[0][2]*lengthEqualizer,
                            0*lengthEqualizer],
                            [sol[1][1]*lengthEqualizer,sol[1][2]*lengthEqualizer,
                            0*lengthEqualizer],
                            [sol[2][1]*lengthEqualizer,sol[2][2]*lengthEqualizer,
                            0*lengthEqualizer]]) # 3-node triangle

    elif elementType == "quadrilateral" and polynomialOrder == 1:
        dNdisc = np.array([[-1/(2*alphaFac1)*(1/2-etaY/(2*alphaFac1)),
                           -1/(2*alphaFac1)*(1/2-etaX/(2*alphaFac1)), 0*lengthEqualizer],
                          [1/(2*alphaFac1)*(1/2-etaY/(2*alphaFac1)),
                           -1/(2*alphaFac1)*(1/2+etaX/(2*alphaFac1)), 0*lengthEqualizer],
                          [1/(2*alphaFac1)*(1/2+etaY/(2*alphaFac1)),
                           1/(2*alphaFac1)*(1/2+etaX/(2*alphaFac1)), 0*lengthEqualizer],
                          [-1/(2*alphaFac1)*(1/2+etaY/(2*alphaFac1)),
                           1/(2*alphaFac1)*(1/2-etaX/(2*alphaFac1)), 0*lengthEqualizer]]) 
        
    elif elementType == "triangular" and polynomialOrder == 2:       
        dNdisc = np.array([[sol[0][1]*lengthEqualizer + sol[0][3]*etaY + 2*sol[0][4]*etaX, 
                            sol[0][2]*lengthEqualizer + sol[0][3]*etaX + 2*sol[0][5]*etaY,
                            0*lengthEqualizer],
                           [sol[1][1]*lengthEqualizer + sol[1][3]*etaY + 2*sol[1][4]*etaX, 
                            sol[1][2]*lengthEqualizer + sol[1][3]*etaX + 2*sol[1][5]*etaY,
                            0*lengthEqualizer],
                           [sol[2][1]*lengthEqualizer + sol[2][3]*etaY + 2*sol[2][4]*etaX, 
                            sol[2][2]*lengthEqualizer + sol[2][3]*etaX + 2*sol[2][5]*etaY,
                            0*lengthEqualizer],
                           [sol[3][1]*lengthEqualizer + sol[3][3]*etaY + 2*sol[3][4]*etaX, 
                            sol[3][2]*lengthEqualizer + sol[3][3]*etaX + 2*sol[3][5]*etaY,
                            0*lengthEqualizer],
                           [sol[4][1]*lengthEqualizer + sol[4][3]*etaY + 2*sol[4][4]*etaX, 
                            sol[4][2]*lengthEqualizer + sol[4][3]*etaX + 2*sol[4][5]*etaY,
                            0*lengthEqualizer],
                           [sol[5][1]*lengthEqualizer + sol[5][3]*etaY + 2*sol[5][4]*etaX, 
                            sol[5][2]*lengthEqualizer + sol[5][3]*etaX + 2*sol[5][5]*etaY,
                            0*lengthEqualizer]]) # 6-node second order triangle  
        
    # elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 8:
    #     Ndisc = np.array([[]])  # 8-node second order quadrangle
    
    elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9:
        dNdisc = np.array([[(etaX/alphaFac1**2-1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),
                            (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY/alphaFac1**2-1/(2*alphaFac1)),
                            0*lengthEqualizer],
                          [(etaX/alphaFac1**2+1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),
                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY/alphaFac1**2-1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2+1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),
                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY/alphaFac1**2+1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2-1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),
                            (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY/alphaFac1**2+1/(2*alphaFac1)),
                            0*lengthEqualizer],
                          [-2*etaX/alphaFac1**2*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),
                           (1-etaX**2/alphaFac1**2)*(etaY/alphaFac1**2-1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2+1/(2*alphaFac1))*(1-etaY**2/alphaFac1**2),
                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(-2*etaY/alphaFac1**2),
                           0*lengthEqualizer],
                          [-2*etaX/alphaFac1**2*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),
                           (1-etaX**2/alphaFac1**2)*(etaY/alphaFac1**2+1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2-1/(2*alphaFac1))*(1-etaY**2/alphaFac1**2),
                           (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(-2*etaY/alphaFac1**2),
                           0*lengthEqualizer],
                          [-2*etaX/alphaFac1**2*(1-etaY**2/alphaFac1**2),
                           (1-etaX**2/alphaFac1**2)*(-2*etaY/alphaFac1**2),
                           0*lengthEqualizer]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
        
    return dNdisc.T
    
def get_dNdisc_globCoord(conf,shapeFuncDeriv,elCoord,intFuncDeriv):
    """
    get the derivatives of the interpolation functions with respect to the global coordinates
    for a given element.
    
    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
    [in]    shapeFuncDeriv     Derivative of shape functions evaluated here at the discontinuous nodes
    [in]    elCoord            Global nodal coordinates of the continuous element
    [in]    intFuncDeriv       Derivatives of the interpolation functions evaluated at the discontinuous nodes
    
    [out]   intFuncDeriv_glob  Derivative of the interpolation functions wrt global coordinates
    [out]   J3D                3D Jacobian
    """
    
    intFuncDeriv_glob = np.zeros((conf['numPhysNodes'],3,conf['numPhysNodes']),dtype=np.float32)
       
    # jacobian matrices in 2D and 3D and inverse
    J = JacobianMatrix(shapeFuncDeriv,elCoord)
    J3D = JacobianMatrix3D(J,conf['numPhysNodes'],conf['intExt'])
    J3D_inv = np.linalg.inv(J3D)    
    
    # derivative of interpolation functions w.r.t. global coordinates at discontinuous nodes
    intFuncDeriv_glob = np.matmul(J3D_inv,intFuncDeriv)
        
    return intFuncDeriv_glob,J

def get_dNdisc_tang(conf,intFuncDeriv_glob,J,numPhysNodes):
    """
    get the tangential derivatives of the interpolation functions
    for a given element.
    
    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
    [in]    intFuncDeriv_glob  Derivative of interpolation functions with respect to global coordinates
    [in]    J                  Jacobian matrix (2D)
    [in]    numPhysNodes       Number of discontinuous nodes inside one element
    
    [out]   intFuncDeriv_tang  Derivative of the interpolation functions wrt global coordinates
    """
    
    intFuncDeriv_tang = np.zeros((numPhysNodes,2,numPhysNodes),dtype=np.float32)
    
    nVec_unit, _ = calcNvecJdet(J,conf['intExt'])
    
    # get normed tangential vectors
    tVec1_unit,tVec2_unit = calcTvec_disc(J,nVec_unit)

    # get the tangential vectors    
    J_t1 = np.matmul(tVec1_unit[:,None],intFuncDeriv_glob)
    J_t2 = np.matmul(tVec2_unit[:,None],intFuncDeriv_glob)

    # store in matrices    
    intFuncDeriv_tang[:,0,:] = J_t1[:,0,:]
    intFuncDeriv_tang[:,1,:] = J_t2[:,0,:]
    
    return intFuncDeriv_tang

def getAllShapeIntFunctions(conf,elementType,GP_dict):
    """
    Evaluates the continous Lagrange shape functions, 
    their first derivatives (jacobian matrix) and the discontinous Lagrange shape functions
    (interpolation functions) for all possible gauss integration orders, which 
    can be used for regular integration.
    
    [in]    elementType        Element type of continous geometry
    [in]    conf               Configuration dictionary including properties for discontinous physics approximation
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
        Ndisc = get_Ndisc(conf,conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaGP) 
        
        shapeInt_dict[numGP_key]={'shapeFunc':N,'intFunc':Ndisc,'shapeFuncDer':dN}
        
    return shapeInt_dict

def JacobianMatrix(shapeFuncDeriv,elCoord):
    """
    Calculate the 2D Jacobian matrix
    Taken from [Wu2000 p. 53].
    
    [in]     shapeFuncDeriv   First derivarive of the continuous shape functions evaluated at either the gaussian points x or the collocation points y 
    [in]     elCoord          Real space coordinates of the continous nodes on the current element
    
    [out]    J                2D Jacobian matrix
    """
    
    J = np.matmul(shapeFuncDeriv,elCoord) # jacobian matrix
    
    return J

@njit
def norm_jit(vec):
    """
    Calculate the norm of arrays. Necessary in order to use njit.
    Adapted from : https://github.com/numba/numba/issues/2558

    [in]    vec             Vector
    
    [out]   res             Norm of the vector

    """
    
    res = np.zeros(vec.shape[0])
    for i in range(vec.shape[0]):
        nrm = np.linalg.norm(vec[i, :])
        res[i] = nrm
    return res

@njit
def JacobianMatrix3D(J,numPhysNodes,intExt):
    """
    Calculate the 3D Jacobian matrix.
    Optimization with njit possible.
    Taken from [Wu2000 p. 53].
    
    [in]     J                2D Jacobian matrix
    [in]     numPhysNodes     Number of discontinuous nodes used
    [in]     intExt           Direction of normal vector, depending on interior/exterior analysis type
    
    [out]    J_3D             3D Jacobian matrix
    """
    
    J_3D=np.zeros((numPhysNodes,3,3),np.float32)
    
    tVec1 = J[:,0,:] # tangential vectors
    tVec2 = J[:,1,:]
    nVec = np.cross(tVec1,tVec2) # normal vector
    nVec = np.expand_dims(nVec,1)*intExt # np.expand_dims works with numba. Necessary here in order to match with the dimension of J.
    
    for pt in range(len(J)):
        J_3D[pt,:,:] = np.vstack((J[pt,:,:],nVec[pt,:]))
        
    return J_3D

# REMARK about the norm: recap of some methods used
   # Jdet = np.linalg.norm(nVec.T,axis=0) 1st implementation -> 4.43*10**(-6) s with timeit
   # Jdet = np.sqrt(np.einsum('ij,ij->i',nVec,nVec)) 2nd implementaiton -> 2.3*10**(-6) s with timeit
   # Jdet = norm_jit(nVec) 3rd implementation -> 718*10**(-9) s = 0.718*10**(-6) s with timeit

def calcNvecJdet(J,intExt):
    """
    Calculate the unit normal vectors and the Jacobi determinant
    for the isoparametric mapping.
    Taken from [Wu2000 p. 53].
    
    [in]     J                Jacobian matrix 
    [in]     intExt           Direction of normal vector, depending on interior/exterior analysis type
    
    [out]    nVec_unit        Unit normal vector in gaussian or collocation points
    [out]    Jdet             Determinant for mapping and gauss integration in isoparametric space
    """
    
    tVec1 = J[:,0,:] # tangential vectors
    tVec2 = J[:,1,:]
    nVec = np.cross(tVec1,tVec2) # normal vector
    Jdet = norm_jit(nVec) #3rd implementation adapted to njit
    nVec_unit = nVec/np.expand_dims(Jdet,1)*intExt # unit normal vector Jdet[:,None]
    
    return nVec_unit,Jdet

def calcTvec(J):
    """
    Calculate the unit tangential vectors for the isoparametric mapping. at the continuous nodes
    Taken from [Wu2000 p. 53].
    
    [in]     J                Jacobian matrix 
    
    [out]    tVec1_unit       Unit tangential vectors in gaussian or collocation points in etaX direction
    [out]    tVec2_unit       Unit tangential vectors in gaussian or collocation points in etaY direction
    """
    
    tVec1 = J[:,0,:] # tangential vectors in etaX direction
    tVec2 = J[:,1,:] # tangential vectors in etaY direction
    tVec1_norm = norm_jit(tVec1)
    tVec2_norm = norm_jit(tVec2)
    tVec1_unit = tVec1/np.expand_dims(tVec1_norm,1)
    tVec2_unit = tVec2/np.expand_dims(tVec2_norm,1)
    
    return tVec1_unit,tVec2_unit

def calcTvec_disc(J,n):
    """
    Calculate the unit tangential vectors at the discontinuous nodes
    
    [in]     J                Jacobian matrix
    [in]     n                Normal vector (ALREADY ORIENTED according to interior/exterior problem)
    
    [out]    tVec1_unit       Unit tangential vectors in discontinuous nodes in etaX direction
    [out]    tVec2_unit       Unit tangential vectors in discontinuous nodes in etaY direction
    """
    
    # Vectors t1
    tVec1 = J[:,0,:] # tangential vectors in etaX direction
    tVec1_norm = norm_jit(tVec1)
    tVec1_unit = tVec1/tVec1_norm[:,None]
    
    # Vectors t2
    tVec2 = np.cross(n,tVec1_unit) # creation of vectors t2 which respect the orientation of the (t1,t2,n) coordinate system
    tVec2_norm = norm_jit(tVec2)
    tVec2_unit = tVec2/tVec2_norm[:,None]
    
    return tVec1_unit,tVec2_unit
