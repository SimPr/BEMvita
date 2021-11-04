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
    Evaluates the continuous nodal coordinates in the local, isoparametric space
    according to the meshio element classification 
    (https://github.com/nschloe/meshio/blob/master/meshio/_common.py).
    
    [in]   elementType   Element type of continuous geometry
    [out]  etaCont       continuous local node coordinates
    """
    
    # 2D
    if elementType =="triangle": etaCont = np.array([[0.,0.],[1.,0.],[0.,1.]]) # 3-node triangle
    elif elementType =="quad": etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]]) # 4-node quadrangle
    elif elementType =="triangle6": etaCont = np.array([[0.,0.],[1.,0.],[0.,1.],[0.5,0.],[0.5,0.5],[0.,0.5]]) # 6-node second order triangle
    elif elementType =="quad8": etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.]])  # 8-node second order quadrangle
    elif elementType =="quad9": etaCont = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.],[0.,-1.],[1.,0.],[0.,1.],[-1.,0.],[0.,0.]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
    
    return etaCont

@njit
def evalDiscLocCoord(elementShape,polynomialOrder,numPhysNodes,alpha):
    """
    Evaluates the discontinuous nodal coordinates in the local, isoparametric space.
    
    [in]   elementShape         Element shape of continuous geometry
    [in]   polynomialOrder      Order of Lagrangian polynomials for physics approximation
    [in]   numPhysNodes         Number of discontinuous nodes, i.e. collocation points per element
    [in]   alpha                Discontinuous mesh parameter
    [out]  etaDisc              Discontinuous local node coordinates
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
            
    etaX = (gammaY-gammaX)/(gammaY+gammaX)
    etaY = 2*(gammaX+gammaY)-1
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
        
    gammaX = 0.25*(1+etaX)*(1-etaY)
    gammaY = 0.25*(1+etaX)*(1+etaY)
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
    
    [in]   etaCP     Discontinuous local coordinates of singular collocation point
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

def calcJacobian (shapeFuncDeriv,elCoord):
    """
    Calculate the Jacobian matrix for mapping
    the 3D x,y,z coordinates to 2D isoparametric coordinates.
    Taken from [Wu2000 p. 53].
    
    [in]     shapeFuncDeriv   First derivative of the continuous shape functions evaluated at either the gaussian points x or the collocation points y 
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
    Calculate the unit tangential vectors at the discontinuous nodes.
    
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
    tVec2 = np.cross(nVec_unit,tVec1_unit) # calculation of vectors t2 wrt the orientation of the (t1,t2,n) coordinate system
    tVec2_norm = np.linalg.norm(tVec2,axis=1)
    tVec2_unit = tVec2/tVec2_norm[:,None]
    
    return tVec1_unit,tVec2_unit