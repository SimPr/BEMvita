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
    if elementType =="triangle": 
        etaCont = np.array([[0.,    0.],
                            [1.,    0.],
                            [0.,    1.]]) # 3-node triangle
    elif elementType =="quad":  
        etaCont = np.array([[-1.,   -1.],
                            [1.,    -1.],
                            [1.,    1.],
                            [-1.,   1.]]) # 4-node quadrangle
    elif elementType =="triangle6": 
        etaCont = np.array([[0.,    0.],
                            [1.,    0.],
                            [0.,    1.],
                            [0.5,   0.],
                            [0.5,   0.5],
                            [0.,    0.5]]) # 6-node second order triangle
    elif elementType =="quad8": 
        etaCont = np.array([[-1.,   -1.],
                            [1.,    -1.],
                            [1.,    1.],
                            [-1.,   1.],
                            [0.,    -1.],
                            [1.,    0.],
                            [0.,    1.],
                            [-1.,   0.]])  # 8-node second order quadrangle
    elif elementType =="quad9": 
        etaCont = np.array([[-1.,   -1.],
                            [1.,    -1.],
                            [1.,    1.],
                            [-1.,   1.],
                            [0.,    -1.],
                            [1.,    0.],
                            [0.,    1.],
                            [-1.,   0.],
                            [0.,    0.]]) # 9-node second order quadrangle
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
    
    etaDiscBasis = [-1.+alpha,0.,1.-alpha]
    etaDiscBasisTri = [alpha,1./2-alpha/2,1.-2*alpha]

    # 2D
    if elementShape == "triangular" and polynomialOrder == 0:
       etaDisc = np.array([[etaDiscBasisTri[0],     etaDiscBasisTri[0]]])
    elif elementShape == "quadrilateral" and polynomialOrder == 0:
       etaDisc = np.array([[etaDiscBasis[0],        etaDiscBasis[0]]]) 
    elif elementShape == "triangular" and polynomialOrder == 1:
        etaDisc = np.array([[etaDiscBasisTri[0],    etaDiscBasisTri[0]],
                            [etaDiscBasisTri[2],    etaDiscBasisTri[0]],
                            [etaDiscBasisTri[0],    etaDiscBasisTri[2]]]) # 3-node triangle
    elif elementShape == "quadrilateral" and polynomialOrder == 1: 
        etaDisc = np.array([[etaDiscBasis[0],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[2]],
                            [etaDiscBasis[0],       etaDiscBasis[2]]]) # 4-node quadrangle
    elif elementShape == "triangular" and polynomialOrder == 2: 
        etaDisc = np.array([[etaDiscBasisTri[0],    etaDiscBasisTri[0]],
                            [etaDiscBasisTri[2],    etaDiscBasisTri[0]],
                            [etaDiscBasisTri[0],    etaDiscBasisTri[2]],
                            [etaDiscBasisTri[1],    etaDiscBasisTri[0]],
                            [etaDiscBasisTri[1],    etaDiscBasisTri[1]],
                            [etaDiscBasisTri[0],    etaDiscBasisTri[1]]]) # 6-node second order triangle
    elif elementShape == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 8: #check
        etaDisc = np.array([[etaDiscBasis[0],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[2]],
                            [etaDiscBasis[0],       etaDiscBasis[2]],
                            [etaDiscBasis[1],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[1]],
                            [etaDiscBasis[1],       etaDiscBasis[2]],
                            [etaDiscBasis[0],       etaDiscBasis[1]]])   # 8-node second order quadrangle
    elif elementShape == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9: 
        etaDisc = np.array([[etaDiscBasis[0],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[2]],
                            [etaDiscBasis[0],       etaDiscBasis[2]],
                            [etaDiscBasis[1],       etaDiscBasis[0]],
                            [etaDiscBasis[2],       etaDiscBasis[1]],
                            [etaDiscBasis[1],       etaDiscBasis[2]],
                            [etaDiscBasis[0],       etaDiscBasis[1]],
                            [etaDiscBasis[1],       etaDiscBasis[1]]]) # 9-node second order quadrangle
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
            
    etaX = 2*(gammaX+gammaY)-1
    etaY = (gammaY-gammaX)/(gammaY+gammaX)
    eta = np.array([etaX,etaY])
    
    return eta

#@njit doesn't work (chaning input/output size)
def mappingQuadToTri(eta):
    """
    Backtransformation of multiple Gauss points from 2D quadrilateral (eta) to 2D 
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
    Performs a polar transformation of the Gauss point coordinates to eliminate the
    weak singularity (1/r cancels out with jacobian rho). Back-transforms into 
    cartesian coordinates (for further integration). Calculates jacobians of transformations.
    Taken from doRegoSilva1994, ISBN: 1853122939
    
    [in]   etaCP     Discontinuous local coordinates of singular collocation point
    [in]   etaGP     Local Gauss point coordinates on quadrilateral element
    [in]   numTri    Number of current triangle
    [out]  etaTri    Mapped local Gauss point coordinates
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

def calcJacobian(shapeFuncDeriv,elCoord):
    """
    Calculate the Jacobian matrix for mapping the 3D x,y,z coordinates to 
    2D isoparametric coordinates of boundary elements.
    Taken from [Wu2000 p. 53].
    
    [in]     shapeFuncDeriv   First derivative of the continuous shape functions evaluated at either the Gauss points x or the collocation points y 
    [in]     elCoord          Real space coordinates of the continuous nodes on the current element
    [out]    J                Rectangular Jacobian matrix
                              Structure: points x detaX,detaY x x,y,z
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
    [out]    nVec_unit  Unit normal vector in geometrical nodes or Gauss/collocation points
                        Structure: points x x,y,z
    [out]    Jdet       Scalar determinant for mapping and Gauss integration in isoparametric space
    """
    
    nVec = np.cross(J[:,0,:],J[:,1,:]) # normal vector
    Jdet = np.linalg.norm(nVec,axis=1) # jacobian determinante
    nVec_unit = nVec/Jdet[:,None]*intExt # unit normal vector
    
    return nVec_unit,Jdet

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

from scipy.sparse import diags

def expandJacobianToSquareDim(J_rect,intExt):
    """
    Expand the rectangular Jacobian, which maps from 3D global coordinates to 
    2D local boundary coordinates, by a third row to make in square and invertible. 
    The third row is given by the cross-product of the first two rows.
    Note: Since J is calculated for serveral points at once the array 
    has 3 dimensions.
    
    [in]     J_rect           Rectangular Jacobian matrix
    [in]     intExt           Direction of normal vector, depending on interior/exterior analysis type   
    [out]    J_square         Square Jacobian matrix
                              Structure: points x detaX,detaY,etaZ x x,y,z
    """
     
    nvec = np.cross(J_rect[:,0,:],J_rect[:,1,:])*intExt
    J_square = np.hstack((J_rect,nvec[:,None,])) 
    
    return J_square

def calcTvec(J,nVec_unit):
    """
    Calculate the unit tangential vectors at the discontinuous nodes.
    
    [in]     J                Rectangular Jacobian matrix
    [in]     nVec_unit        Unit normal vector (already orientated according to interior/exterior problem)    
    [out]    tVec1_unit       Unit tangential vector in geometrical nodes or collocation points in etaX direction
    [out]    tVec2_unit       Unit tangential vector in geometrical nodes or collocation points in etaY direction
                              Structure: points x x,y,z
    """
    
    # Vectors t1
    tVec1 = J[:,0,:] # tangential vectors in etaX direction
    tVec1_norm = np.linalg.norm(tVec1,axis=1)
    tVec1_unit = tVec1/tVec1_norm[:,None]
    
    # Vectors t2
    tVec2 = np.cross(nVec_unit,tVec1_unit) # calculation of vectors t2 according to orientation of (t1,t2,n) coordinate system
    tVec2_norm = np.linalg.norm(tVec2,axis=1)
    tVec2_unit = tVec2/tVec2_norm[:,None]
    
    return tVec1_unit,tVec2_unit

def calc_dNdiscGlobal(J_rect,shapeFuncDeriv,intFuncDeriv,intExt):
    """
    Calculate the derivatives of the interpolation functions w.r.t. the global
    x,y,z coordinates for a given element.
    Since direct derivation of the locally defined Lagrangian polynomials is not
    possible, the inverse of the Jacobian, which maps from global to local coordinates, 
    is used, according to:
        dPhi(eta)/deta = dx/deta * dPhi(eta)/dx = J * dPhi/dx
        => dPhi/dx = J^-1 * dPhi/deta
    
    [in]    J_rect             Rectangular Jacobian matrix 
    [in]    shapeFuncDeriv     Derivatives of the shape functions evaluated at the discontinuous nodes
    [in]    intFuncDeriv       Derivatives of the interpolation functions evaluated at the discontinuous nodes
    [in]    intExt             Direction of normal vector, depending on interior/exterior analysis type
    [out]   intFuncDeriv_glob  Derivatives of the interpolation functions mapped onto global coordinate system
                               Structure: points x dx,dy,dz x polynomials, acc. to number definition nodes 
    """
       
    # calculate inverse of jacobian
    J_square = expandJacobianToSquareDim(J_rect,intExt)
    J_square_inv = np.linalg.inv(J_square)    
    
    # derivative of interpolation functions w.r.t. global coordinates at discontinuous nodes
    intFuncDeriv_glob = np.matmul(J_square_inv,intFuncDeriv)
        
    return intFuncDeriv_glob

def calc_dNdiscTang(J,intFuncDeriv_glob,intExt):
    """
    Calculate the derivatives of the interpolation functions w.r.t. the local tangential
    coordinate axises t1 and t2 for a given element.
    Since direct derivation of the locally defined Lagrangian polynomials is not
    possible, they are first mapped onto the global coordinate system and then 
    projected onto the direction of the tangential vectors, according to:
        dPhi(eta)/dt1 = dPhi(eta)/dx o (t_1x*1^T) + dPhi(eta)/dy o (t_1y*1^T) + dPhi(eta)/dz o (t_1z*1^T)
    which results for one exemplary node i in:
        dPhi(i)/dt1 = dPhi(i)/dx o (t_1x(i)*1^T) + dPhi(i)/dy o (t_1y(i)*1^T) + dPhi(i)/dz o (t_1z(i)*1^T)       
    with o being the component-wise hadamard product and with 1^T being a 
   row array of length(number of interpolation functions per element) to broadcast
   each X, Y and Z value per point onto all Phis of the element, according to:

        + ..   -      -      -         + ..     -    -    -
          + p2   -      -      -          + p2    -    -    -
            + p1   -      -      -           + p1   -    -    -
                  dPhi1  dPhi2  dPhi3               t1   t1  -->
               dx   -      -      -              x   -    -    -
               dy   -      -      -       o      y   -    -    -
               dz   -      -      -              z   -    -    -                       
    This is equal to:
        dPhi(i)/dt1 = t_1(i) dot dPhi(i)/dx_vec        
        
    [in]    J                  Rectangular Jacobian matrix 
    [in]    intFuncDeriv_glob  Mapped derivatives of the interpolation functions evaluated at the discontinuous nodes
    [in]    intExt             Direction of normal vector, depending on interior/exterior analysis type
    [out]   intFuncDeriv_t1    Derivatives of the interpolation functions mapped onto the 1st local tangential coordinate direction
    [out]   intFuncDeriv_t2    Derivatives of the interpolation functions mapped onto the 2nd local tangential coordinate direction
                               Structure: points x polynomials, acc. to number definition nodes 
    """
  
    nVec_unit, _ = calcNvecJdet(J,intExt)
    
    # get normelized tangential vectors
    tVec1_unit,tVec2_unit = calcTvec(J,nVec_unit)

    # project onto tangential directions  
    intFuncDeriv_t1 = np.matmul(tVec1_unit[:,None,:],intFuncDeriv_glob)
    intFuncDeriv_t2 = np.matmul(tVec2_unit[:,None,:],intFuncDeriv_glob)
    
    #alternatively:
    #numNdisc = intFuncDeriv_glob.shape[2]
    # first broadcast 3rd array dimension by multiplying with 1^T in order to get the dx,dy,dz values of all polynomials for each point    
    # pick array entries according to room direction and directly sum up
    #J_t1 = intFuncDeriv_glob[:,0,:]*(tVec1_unit[:,0][:,None]*np.ones((numNdisc,1)).T)+intFuncDeriv_glob[:,1,:]*(tVec1_unit[:,1][:,None]*np.ones((numNdisc,1)).T)+intFuncDeriv_glob[:,2,:]*(tVec1_unit[:,2][:,None]*np.ones((numNdisc,1)).T)
    #J_t2 = intFuncDeriv_glob[:,0,:]*(tVec2_unit[:,0][:,None]*np.ones((numNdisc,1)).T)+intFuncDeriv_glob[:,1,:]*(tVec2_unit[:,1][:,None]*np.ones((numNdisc,1)).T)+intFuncDeriv_glob[:,2,:]*(tVec2_unit[:,2][:,None]*np.ones((numNdisc,1)).T)    
    # or first multiply and then sum up x,y,z direction per point 
    #J_t1 = np.sum((tVec1_unit[:,:,None]*np.ones((numNdisc,1,1)).T)*intFuncDeriv_glob,axis=1)
    #J_t2 = np.sum((tVec2_unit[:,:,None]*np.ones((numNdisc,1,1)).T)*intFuncDeriv_glob,axis=1)
    # same as:
    #J_t1 = np.sum(tVec1_unit[:,:,None]*intFuncDeriv_glob,axis=1)
    #J_t2 = np.sum(tVec2_unit[:,:,None]*intFuncDeriv_glob,axis=1)
    
    return intFuncDeriv_t1[:,0,:], intFuncDeriv_t2[:,0,:]

def separateNodalCoordinates(discMesh):
    """
    Create seperate arrays for x/y/x for the local coordinate vectors defined in
    the discontinuous nodes.
    
    [in]   discMesh         Dictionary containing the discontinuous physical mesh properties
    [out]  nx/y/z           Array containing the x/y/z coordinates of each nodal normal vector
    [out]  t1x/y/z          Array containing the x/y/z coordinates of each nodal tangential vector in etaX direction
    [out]  t2x/y/z          Array containing the x/y/z coordinates of each nodal tangential vector in etaY direction
    """
    
    nx = discMesh['nodalnvec'][:,0][:,None] # 2nd dimension is broadcasted to get a (N,1) dimensional array (slicing would create copy to dischMesh)
    ny = discMesh['nodalnvec'][:,1][:,None]
    nz = discMesh['nodalnvec'][:,2][:,None]
    
    t1x = discMesh['nodaltvec1'][:,0][:,None]
    t1y = discMesh['nodaltvec1'][:,1][:,None]
    t1z = discMesh['nodaltvec1'][:,2][:,None]
    
    t2x = discMesh['nodaltvec2'][:,0][:,None]
    t2y = discMesh['nodaltvec2'][:,1][:,None]
    t2z = discMesh['nodaltvec2'][:,2][:,None]

    return nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z

def mappingCartesianToSpherical(cartesianCoords):
    """
    Map 3-dimensional cartesian coordinates to spherical coordinates
    according to physics ISO standard 80000-2:2019.
    Taken from: https://en.wikipedia.org/wiki/Spherical_coordinate_system
    
    [in]    cartesianCoords     Cartesian x,y,z coordinates of the evaluation points
    [out]   radii               Radial distance of the evaluation points from the cartesian coordinate origin
    [out]   theta               Inclination angle wrt the polar axis z (in radians)
    [out]   phi                 Azimuthal angle wrt the xy-plane, which is orthogonal to the polar axis (in radians)    
    """

    radii = np.sqrt(cartesianCoords[:,0]**2+cartesianCoords[:,1]**2+cartesianCoords[:,2]**2)
    theta = np.arccos(cartesianCoords[:,2]/radii)
    numPts = len(radii)
    
    phi = np.zeros((numPts),dtype=float)
    phi[np.where(cartesianCoords[:,0] > 0.)] = np.arctan(cartesianCoords[:,1]/cartesianCoords[:,0])[np.where(cartesianCoords[:,0] > 0.)]
    phi[np.where(cartesianCoords[:,0] < 0.)] = np.arctan(cartesianCoords[:,1]/cartesianCoords[:,0])[np.where(cartesianCoords[:,0] < 0.)] + np.pi
    phi[np.where(cartesianCoords[:,0] == 0.)] = np.pi/2
    
    return radii,theta,phi,numPts

def mapping3DVecFromGlobalToNodal(discMesh,vec_x,vec_y,vec_z):
    """
    Map a 3-dimensional vector, e.g. a velocity, from the global xyz-coordinate
    system to the local, node-based system in normal and tangential direction.
    
    [in]   discMesh    Dictionary containing the discontinuous physical mesh properties
    [in]   vec_x/y/z   Array containing the nodal x/y/z values of a 3D vectorial quantity
    [out]  vec_n/t1    Array containing the nodal normal/tangential value of a 3D vectorial quantity
    """
    
    nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = separateNodalCoordinates(discMesh)
    
    vec_n = nx*vec_x + ny*vec_y + nz*vec_z
    vec_t1 = t1x*vec_x + t1y*vec_y + t1z*vec_z
    vec_t2 = t2x*vec_x + t2y*vec_y + t2z*vec_z
    
    return vec_n,vec_t1,vec_t2

######## UNUSED/NOT WORKING FUNCTIONS #########################################


def calcLocalCoordinateDiagMatrices(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z):
    """
    Turn local normal and tangential vector coordinates into sparse diagonal matrices.
    
    [in]   nx/y/z           Array containing the x/y/z coordinates of each nodal normal vector
    [in]   t1x/y/z          Array containing the x/y/z coordinates of each nodal tangential vector in etaX direction
    [in]   t2x/y/z          Array containing the x/y/z coordinates of each nodal tangential vector in etaY direction
    [out]  diag_nx/y/z      Sparse diagonal matrix containing the x/y/z coordinates of each nodal normal vector
    [out]  diag_t1x/y/z     Sparse diagonal matrix containing the x/y/z coordinates of each nodal tangential vector in etaX direction
    [out]  diag_t2x/y/z     Sparse diagonal matrix containing the x/y/z coordinates of each nodal tangential vector in etaY direction
    """
 
    diag_nx = diags(nx,format="csc")
    diag_ny = diags(ny,format="csc")
    diag_nz = diags(nz,format="csc")
    
    diag_t1x = diags(t1x,format="csc")
    diag_t1y = diags(t1y,format="csc")
    diag_t1z = diags(t1z,format="csc")
    
    diag_t2x = diags(t2x,format="csc")
    diag_t2y = diags(t2y,format="csc")
    diag_t2z = diags(t2z,format="csc")
    
    return diag_nx,diag_ny,diag_nz,diag_t1x,diag_t1y,diag_t1z,diag_t2x,diag_t2y,diag_t2z