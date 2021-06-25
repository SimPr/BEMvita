#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 16:50:35 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np
from numba import njit

@njit    
def evalContLocCoord(elementType):
    """
    Evaluates the continous nodal coordinates in the local, isoparametric space
    according to the meshio element classification 
    (https://github.com/nschloe/meshio/blob/master/meshio/_common.py).
    
    [in]   elementType   Element type of continous geometry
    
    [out]  etaCont       Continous local node coordinates
    """
    
    # 2D
    if elementType =="triangle": 
        etaCont = np.array([[0.,0.],[1.,0.],[0.,1.]]) # 3-node triangle
        
    elif elementType =="quad": 
        etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]]) # 4-node quadrangle
        
    elif elementType =="triangle6": 
        etaCont = np.array([[0.,0.],[1.,0.],[0.,1.],[0.5,0.],[0.5,0.5],[0.,0.5]]) # 6-node second order triangle
        
    elif elementType =="quad8": 
        etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.]])  # 8-node second order quadrangle
        
    elif elementType =="quad9": 
        etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.],[0.,0.]]) # 9-node second order quadrangle
    
    else: 
        raise ValueError('Not supported element type!')
    
    return etaCont

@njit
def evalDiscLocCoord(elementShape,polynomialOrder,numPhysNodes,alpha):
    """
    Evaluates the discontinous nodal coordinates in the local, isoparametric space.
    
    [in]   elementShape         Element shape of continous geometry
    [in]   polynomialOrder      Order of Lagrangian polynomials for physics approximation
    [in]   numPhysNodes         Number of discontinous nodes, i.e. collocation points per element
    [in]   alpha                Discontinous mesh parameter
    
    [out]  etaDisc              Discontinous local node coordinates
    """

    # choice of the parameter for the computation of the discontinuous coordinates
    if elementShape == "quadrilateral":
        etaDiscBasis = [-1.+alpha,0.,1.-alpha]
    else:
        # for triangular mesh collocation points are meshed into the zeros of Legendre polynomials
        if polynomialOrder == 1:
            # first version: position with the alpha parameter
            etaDiscBasisTri = [alpha,1./2-alpha/2,1.-2*alpha]
            
            # second version: with the zeros of Legendre polynomials for quadrilaterals
            a = 0.4226
            
        else:
            # first version : position of the nodes of the quadratic triangle with alpha                   
            etaDiscBasisTri = [alpha,1./2-alpha/2,1.-2*alpha]            
            
            # second version: with the zeros of Legendre polynomials for quadrilaterals
            a = 0.2254

    # 2D
    if elementShape == "triangular" and polynomialOrder == 0:
       etaDisc = np.array([[etaDiscBasisTri[0],etaDiscBasisTri[0]]])
       
    elif elementShape == "quadrilateral" and polynomialOrder == 0:
       etaDisc = np.array([[etaDiscBasis[0],etaDiscBasis[0]]]) 
       
    elif elementShape == "triangular" and polynomialOrder == 1:       
        etaDisc = np.array([[etaDiscBasisTri[0],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[2],etaDiscBasisTri[0]],
                          [etaDiscBasisTri[0],etaDiscBasisTri[2]]]) # 3-node triangle
        
        # etaDisc = np.array([[1/4*a*(2-a),1/4*a**2],
        #                     [(2-a)**2/4,a*(2-a)/4],
        #                     [a*(2-a)/4,(2-a)**2/4]]) # 3-node triangle
        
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

        # etaDisc = np.array([[1/4*a*(2-a),1/4*a**2],
        #                     [(2-a)**2/4,a*(2-a)/4],
        #                     [a*(2-a)/4,(2-a)**2/4],
        #                     [1/4*a**2, 1/4*a*(2-a)],
        #                     [1/4*(2-a),1/4*a],
        #                     [1/4*(2-a),1/4*(2-a)]]) # 6-node second order triangle
            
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
    else:
        raise ValueError('Not supported element type!')

    return etaDisc

@njit 
def mappingTriToQuad(gamma):
    """
    Maps collocation point from 2D triangular (gamma) to 2D quadrilateral (eta) 
    local coordinates by projecting corner gammaX = gammaY = 0 onto side etaX = -1. 
    Taken from doRegoSilva1994, ISBN: 1853122939
    
    [in]   gamma    2D local triangular coordinates of single point
    
    [out]  eta      Mapped 2D local quadrilateral coordinates of single point
    """
    gammaX = gamma[0]
    gammaY = gamma[1]
    
    # mapping onto the first coordinate etaX
    etaX = 2*(gammaX+gammaY)-1
    
    # mapping onto the second coordinate etaY    
    if gammaX+gammaY==0: # in this case etaY is set equal to -1. 
        etaY = -1
    else:
        etaY = (gammaY-gammaX)/(gammaY+gammaX)

    # new mapped coordinates (forthtransformation)
    eta = np.array([etaX,etaY])
    
    return eta

#@njit doesn't work (chaning input/output size)
def mappingQuadToTri(eta):
    """
    Backtransformation of multiple gaussian points from 2D quadrilateral (eta) to 2D 
    triangular (gamma) local coordinates.
    Taken from doRegoSilva1994, ISBN: 1853122939
    
    [in]   eta    2D local quadrilatral coordinates of multiple points
   
    [out]  gamma  Mapped 2D local triangular coordinates of multiple points
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
        
    # mapping onto the first coordinate gammaX
    gammaX = 0.25*(1+etaX)*(1-etaY)
    
    # mapping onto the second coordinate gammaY
    gammaY = 0.25*(1+etaX)*(1+etaY)
    
    # new mapped coordinates (backtransformation)
    gamma = np.array([gammaX,gammaY])
    
    return gamma.T

#@njit doesn't work (chaning input/output size)
def polarTrafoTriangle(etaCP,etaGP,numTri):
    """
    Splits the quadrilateral elements into 4 triangles starting from the singularity.
    Performs a polar transformation of the gauss point coordinates to eliminate the
    weak singularity (1/r cancels out with jacobian rho). Back-transforms into 
    cartesian coordinates (for further integration). Calculates jacobians of transformations.
    Taken from doRegoSilva1994, ISBN: 1853122939
    
    [in]   etaCP     Discontinous local coordinates of singular collocation point
    [in]   etaGP     Local gauss point coordinates on quadrilateral element
    [in]   numTri    Number of current triangle
    
    [out]  etaTri    Mapped local gauss point coordinates
    [out]  JdetTri   Jacobian determinant of coordinate transformations
    """
    
    etaCPx,etaCPy = etaCP[0],etaCP[1]
    etaGPx,etaGPy = etaGP[:,0],etaGP[:,1]
    
    # height of triangles (=distances of the singular point to the edges of quad.)
    H = 1 + etaCPy,1 - etaCPx,1 - etaCPy,1 + etaCPx
    
    # angles in the corner of the triangle
    theta = [- np.pi + np.arctan(H[0]/H[3]),-np.arctan(H[0]/H[1]),np.arctan(H[2]/H[1]),np.pi - np.arctan(H[2]/H[3])]
    theta.append(theta[0] + 2*np.pi) # additional 5th angle to describe triangles

    # linear interpolation of theta
    thetaMax = theta[numTri+1]
    thetaMin = theta[numTri]
    xMax = 1 # mininmal value on quad. standard element
    xMin = -1 # maximal value on quad. standard element
    theta = thetaMin+(thetaMax-thetaMin)/(xMax-xMin)*(etaGPx-xMin)

    # linear interpolation of rho
    H_Tri = H[numTri]
    yMax = 1 # mininmal value on quad. standard element
    yMin = -1 # maximal value on quad. standard element
    rhoMin = 0
    if numTri in [0,2]: # depending on triangle change of sin/cos due to angle definition (cos(90-alpha)=sin(alpha),...)
        rhoMax = H_Tri/np.absolute(np.sin(theta)) # abs due to negative/bigger than 180∞ angles 
    elif numTri in [1,3]:
        rhoMax = H_Tri/np.absolute(np.cos(theta))    
    rho = rhoMin+(rhoMax-rhoMin)/(yMax-yMin)*(etaGPy-yMin)
    
    # evalutation of triangle coordinates
    etaTri = np.concatenate(((etaCPx+rho*np.cos(theta))[:,None],(etaCPy+rho*np.sin(theta))[:,None]), axis=1)

    # determinante for polar transformation on triangle dEta1dEta2 = J dRhodTheta
    detQuadTri = rho

    # determinante for backtransformation to quad. system dRhodTheta = J' dEta1'dEta2'
    detTriQuad = np.absolute(rhoMax/2*(thetaMax-thetaMin)/2)

    JdetTri = detQuadTri*detTriQuad
    
    return etaTri,JdetTri