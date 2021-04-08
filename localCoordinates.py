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
    Evaluates the discontinous nodal coordinates in the local, isoparametric space.
    
    [in]   elementShape         Element shape of continous geometry
    [in]   polynomialOrder      Order of Lagrangian polynomials for physics approximation
    [in]   numPhysNodes         Number of discontinous nodes, i.e. collocation points per element
    [in]   alpha                Discontinous mesh parameter
    [out]  etaDisc              Discontinous local node coordinates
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
    Taken from doRegoSilva1994, ISBN: 1853122939, based on Lague1977 DOI: 10.1002/nme.1620110214
    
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
    
    [in]   eta    2D local quadrilatral coordinates of multiple points
    [out]  gamma  Mapped 2D local triangular coordinates of multiple points
    """

    etaX = eta[:,0]
    etaY = eta[:,1]
        
    gammaX = 0.25*(1+etaX)*(1-etaY)
    gammaY = 0.25*(1+etaX)*(1+etaY)
    gamma = np.array([gammaX,gammaY])
    
    return gamma.T

def polynomTrafoGaussPoints(etaGP,elementType,idxRmin,D):
    """
    3rd grade polynomial transformation of local 2D gauss point coordinates to 
    condense gaussian points on element close to singularity.
    Taken from Telles1987, DOI: 10.1002/nme.1620240509
    Note: Doesn't work propperly yet, so doesn't get called. Otherwise functions 
    stored in shapeInt_dict need to be updated according to new gauss point coordinates
    >> precalculation in regular integration meaningless.
    
    [in]  etaGP           2D local gauss point coordinates
    [in]  elementType     Element type of continous geometry
    [in]  idxRmin         Node index of nearest node on element      
    [in]  D               Dimensionless minimum distance between collocation point and nearest node on element
    [out] etaGP_trans     Mapped 2D local gauss point coordinates
    [out] Jdet_trans      Jacobian determinant of coordinate transformation  
   """
    
    assert D >.05, 'Warning: Relative distance is too small. Please use a finer mesh.'
    
    if D > 3.618:
        R = 1
    elif 1.3 < D and D <= 3.618:
        R = 0.893 + 0.0832*np.log(D)
    elif .05<D and D <= 1.3:
        R = 0.85 + 0.24*np.log(D)
    
    etaS = evalContLocCoord(elementType)[idxRmin]
    P = 1/(3*(1+2*R)**2)*(4*R*(1-R)+4*(1-etaS**2))
    q = etaS/((1+2*R)**3)*(1-4*R**2-etaS**2)
    gamma = np.cbrt(-q+np.sqrt(q**2+P**3))+np.cbrt(-q-np.sqrt(q**2+P**3))+etaS/(1+2*R)
    a = (1-R)/(1+3*gamma**2)
    b = -(3*gamma*(1-R))/(1+3*gamma**2)
    c = (R+3*gamma**2)/(1+3*gamma**2)
    d = -b
    etaGP_trans = a*etaGP**3+b*etaGP**2+c*etaGP+d
    Jdet2D = 3*a*etaGP**2+2*b*etaGP+c
    Jdet_trans = Jdet2D[:,0]*Jdet2D[:,1]
    
    # plot gaussian points before and after trafo
    # if .05<D and D <= 1.3: # visualize GP grid for small D
    #     figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
    #     axA.plot(etaGP[:,0],etaGP[:,1],'rx')
    #     axA.plot(etaGP_trans[:,0],etaGP_trans[:,1],'bx')
    #     axA.plot(etaS[0],etaS[1],'ko')
    #     pyplot.show()
    
    return etaGP_trans,Jdet_trans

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

def polarTrafoTriangleBM(etaCP,etaGPx,etaGPy,numTri):
    """
    Splits the quadrilateral elements into 4 triangles starting from the singularity.
    Performs a polar transformation of the gauss point coordinates to eliminate the
    weak singularity (1/r cancels out with jacobian rho). Back-transforms into 
    cartesian coordinates (for further integration). Calculates jacobians of transformations.
    Taken from doRegoSilva1994, ISBN: 1853122939
    
    [in]   etaCP            Discontinous local coordinates of singular collocation point
    [in]   etaGPx           Gauss point coordinates on quadrilateral element in first local direction
    [in]   etaGPy           Gauss point coordinates on quadrilateral element in second local direction
    [in]   numTri           Number of current triangle
    [out]  etaTri           Mapped local gauss point coordinates
    [out]  JdetTri          Product of jacobian determinants
    [out]  rho              First Jacobian determinant for polar transformation
    [out]  theta            Angular coordinate in polar system 
    [out]  dThetadEtaGPx    Jacobian matrix for coordinate transformation in first local direction from cartesian etaX to polar theta 
    """
    
    etaCPx,etaCPy = etaCP[0],etaCP[1]
    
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
    dThetadEtaGPx = (thetaMax-thetaMin)/(xMax-xMin)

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
    #Jdet1 = rho

    # determinante for backtransformation to quad. system dRhodTheta = J' dEta1'dEta2'
    Jdet2 = np.absolute(rhoMax/2*(thetaMax-thetaMin)/2)

    JdetTri = rho*Jdet2
    
    return etaTri,JdetTri, rho, theta, dThetadEtaGPx