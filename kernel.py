#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 10:22:03 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from numba import njit
from scipy.special import roots_legendre
from shapeIntFunc import get_N, get_dN, get_Ndisc, get_dN_mappedTriToQuad, getAllShapeIntFunctions
from localCoordinates import evalContLocCoord, evalDiscLocCoord, mappingQuadToTri, mappingTriToQuad, polarTrafoTriangle, calcJacobian, calcNvecJdet
#from matplotlib import pyplot

######## (ADAPTIVE) (MAPPED) GAUSS POINTS AND WEIGHTS #########################

#@njit doesn't work (calls function)
def getAllGaussPoints():
    """
    Calculate 2D local coordinates of Gauss points on quadrilateral element
    and 2D integration weights for all possible Gauss integration orders which might 
    occur during the regular integration. Stores results in new dictionary with 1D 
    number of Gauss points as key.

    [out]  GP_dict    Dictionary containing all local 2D coordinates and 2D integration weights
    """
  
    GP_dict = {}
    
    for numGP_1D in [4,6,8,10,12,24,36]:
        
        #GP1D,w1D = np.polynomial.legendre.leggauss(numGP_1D) # get 1D local Gauss point coordinates and weights on standard interval -1,1
        GP1D,w1D = roots_legendre(numGP_1D) # scipy.special faster then np.poly...
        etaGP = np.array(np.meshgrid(GP1D,GP1D)).T.reshape(-1,2) # matrix of local 2D Gauss point coordinates as all combination of 1D coords
        w2D = np.array(np.meshgrid(w1D,w1D)).T.reshape(-1,2) # matrix of all weight combinations
        weight = w2D[:,0]*w2D[:,1] # array of integration weights
        
        GP_dict[numGP_1D]={'etaGP':etaGP,'weight':weight,'numGP_2D':numGP_1D**2}
        
    return GP_dict

#@njit doesn't work (changing input/output size)
def evalDecisionCriterion(coordElemNodes,coordCollocPoint):
    """
    Evaluate the dimensionless minimum distance D as a decission criterion for
    setting the order of regular Gauss integration. To do so, the distance R between the 
    current collocation point and the nodes of the current element as well as 
    the element side lengths h1 and h2 as distances between two 
    adjacent element nodes will be calculated.
    Taken from Marburg2017, DOI: 10.1007/978-3-319-59038-7_3
    Note: This works only if the nodes are numbered clockwise or anti-clockwise.
      
    [in]   coordElemNodes      Real space coordinates of continuous nodes on current element
    [in]   coordCollocPoint    Real space coordinates of current collocation point
    [out]  D                   Dimensionless minimum distance between collocation point and nearest node on element
    [out]  idxRmin             Node index of nearest node on element
    """

    R = np.linalg.norm(coordElemNodes - coordCollocPoint,axis=1)
    idxRmin = np.argmin(R)
    Rmin = R[idxRmin]
    h1 = np.linalg.norm(coordElemNodes[1,:] - coordElemNodes[0,:])
    h2 = np.linalg.norm(coordElemNodes[2,:] - coordElemNodes[1,:])
    D1,D2 = 2*Rmin/h1, 2*Rmin/h2
    D = np.min([D1,D2])
    
    return D,idxRmin

@njit 
def numberOfGaussPoints(D):
    """
    Evaluate the regular Gauss integration order depending on the dimensionless minimum distance 
    D between the current collocation point and nearest node on the current element.
    Taken from Marburg2017, DOI: 10.1007/978-3-319-59038-7_3
    Note: Handling for D <.05 needs to be done!
      
    [in]   D               Dimensionless minimum distance between collocation point and nearest node on element
    [out]  numGP_1D        1D number of Gauss points (integration order)
    """
    #assert D >.05, 'Warning: Relative distance is too small. Please use a finer mesh.'
    
    if D > 20.:
        numGP_1D = 4
    elif 12.<D and D<=20.:
        numGP_1D = 6
    elif 7.<D and D<=12.:
        numGP_1D = 8
    elif 3.6<D and D<=7:
        numGP_1D = 10
    elif 1.2<D and D<=3.6:
        numGP_1D = 12
    elif .4<D and D<=1.2:
        numGP_1D = 24
    elif D<=.4: #.05<D and 
        numGP_1D = 36
        
    return numGP_1D

def getAdaptiveGaussPoints(elCoord,pCoord,GP_dict):
    """
    Adaptively determine the required number of Gauss points for accurate regular integration
    and calculates their 2D local coordinates and integration weights.
    Note: Normally a polynomial transformation of the coordinates in case of near singularity, 
    should be performed here, but, since Telles transformation doesn't work propperly yet, 
    transformation excluded. Fix required!
    
    [in]  elCoord     Real space coordinates of continuous nodes on current element    
    [in]  pCoord      Real space coordinates of current collocation/fieldpoint
    [in]  GP_dict     Dictionary containing local coordinates and integration weights for all possible Gauss integration orders
    [out] weight      2D Gauss integration weights for chosen integration order
    [out] numGP_1D    Chosen 1D number of Gauss points
    """

    relDist,idxRmin = evalDecisionCriterion(elCoord,pCoord)
    numGP_1D = numberOfGaussPoints(relDist) # get number of Gauss points depending on relative distance   
    weight = GP_dict[numGP_1D]['weight']# get 2D local coordinates, weights and total number of Gauss points for adaptive numGP

    return weight,numGP_1D

############ REGULAR AND SINGULAR NUMERICAL INTEGRATION (GAUSS) ###############

@njit
def findSingularity(elindices,pte):
    """
    Find the element, of which the current collocation point if part of,
    so that 3D Green Function becomes singular, and find its node ID.
    
    [in]   elindices    Discontinuous node indices of the current element
    [in]   cp           Node index of current collocation point
    [out]  singElem     The ID of the singular element
    [out]  DOF          The element's degree of freedom which represents the singularity
    """
            
    singElem,DOF = np.where(elindices == pte)
            
    return singElem[0],DOF[0]

def integrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv):
    """
    Evaluate the integration kernel functions (Green's fundamental solution and 
    its normal derivative) for the BEM element matrices.
    Note: The kernel is the same for the regular and singular integration routine.
    All Gauss points are considered simultaneously by using 3D array calculations
    and later on summed up.
    
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  elCoord           Real space coordinates of continuous nodes on current element  
    [in]  weightGP          2D Gauss integration weights for chosen integration order
    [in]  shapeFunc         Continuous shape function evaluated at Gauss points
    [in]  intFunc           Discontinuous interpolation function evaluated at Gauss points
    [in]  shapeFuncDeriv    Derivative of continuous shape function evaluated at Gauss points
    [out] g_el              Single layer potential of Gauss points on current element
    [out] h_el              Double layer potential f Gauss points on current element
    [out] c_el              Integral free term of Gauss points on current element
    """
      
    GPcoord = shapeFunc@elCoord # discontinuous nodal coordinates of the mapped element in real space
      
    # Jacobian determinant for isoparametric mapping
    # unit normal vector in Gauss points x
    J = calcJacobian (shapeFuncDeriv,elCoord)
    nxVec_unit,Jdet = calcNvecJdet(J,conf['intExt'])
 
    # Green's function (fundamental solution) G and its derivative dG
    # as well as the first derivative of the Laplace Kernel dG0 
    # w.r.t. the normal vector nx (do Rego Silva p. 10)
    rVec = GPcoord-pCoord # source point - receiver point (collocation or field point)
    r = np.linalg.norm(rVec,axis=1) # |x-y| 
    ikr = 1j*conf['k']*r
    drdnx = np.einsum("ij,ij->i",rVec/r[:,None],nxVec_unit)
    G = 1./(4.*np.pi*r)*np.exp(ikr)
    G0 = 1./(4.*np.pi*r)
    dGdnx = G*(ikr-1.)/r*drdnx
    dG0dnx = -G0*drdnx/r
    
    # element matrices
    g_el = G[:,None]*intFunc*Jdet[:,None]*weightGP[:,None]
    h_el = dGdnx[:,None]*intFunc*Jdet[:,None]*weightGP[:,None]
    
    # integral free term determined indirectly through quasi static case (Kaltenbacher p. 91)
    c_el = dG0dnx*Jdet*weightGP
    
    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),-np.sum(c_el) # summation over all Gauss points              

def regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict):
    """
    Regular numerical integration, using adaptive Gauss legendre quadrature,
    and final assembly of BEM element matrices. 
    
    [in]  contMesh          Dictionary containing the continuous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  el                Index of current element  
    [in]  GP_dict           Dictionary containing all local 2D coordinates and 2D integration weights
    [in]  shapeInt_dict     Dictionary containing all evaluated shape function, interpolation function and shape function derivates 
    [out] g_el              Element single layer potential
    [out] h_el              Element double layer potential
    [out] c_el              Element integral free term
    """
    
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    
    # get 2D polynomial transformed local coordinates, weights and total number of Gauss points (number depending on colloc source point distance)
    weightGP,numGP_1D = getAdaptiveGaussPoints(elCoord,pCoord,GP_dict)
  
    # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number      
    shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
    
    # element matrices and integral free term
    g_el,h_el,c_el = integrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv)
    
    return g_el,h_el,c_el 

def singularIntegration(contMesh,conf,cpCoord,el,DOF,singGP_dict):
    """
    Weakly singular numerical integration, using a polar transformation on triangles and 
    Gauss legendre quadrature, and final assembly of BEM element matrices.
    Note: The additional Jacobian for polartransforming the Gauss points to 
    triangles is considered by multiplication with the Gauss integration weights.
    
    [in]  contMesh          Dictionary containing the continuous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  el                Index of current element  
    [in]  DOF               The element's degree of free which represents the singularity
    [in]  singGP_dict       Dictionary containing the local 2D coordinates and 2D integration weights according to chosen singular integration order
    [out] g_el              Element single layer potential
    [out] h_el              Element double layer potential
    [out] c_el              Element integral free term
    """
    numNodes = conf['numPhysNodes']
    
    etaCP_sing = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
    if conf['elementShape'] == 'triangular':
        etaCP_sing = mappingTriToQuad(etaCP_sing) # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTriangle
      
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
      
    etaGP,weightGP,numGP_2D = singGP_dict.values() # get 2D local coordinates, weights and total number of Gauss points for fix singNumGP 
    
    # initialize
    g_el = np.zeros((numNodes),dtype=complex)
    h_el = np.zeros((numNodes),dtype=complex)
    c_el = 0.
    numTri = 4 # number triangles on (quadrilaterial) element

    for tri in range(numTri): # triangle loop
            
            etaTri,JdetTri = polarTrafoTriangle(etaCP_sing,etaGP,tri) # polar transformation on triangle elements  
        
            # since Gauss points coordinates get polar transformed for each triangle shape/int functions cannot be precaluculated so easily like in regularIntegration()
            # shape function derivative 
            if conf['elementShape'] == 'triangular':
                shapeFuncDeriv = get_dN_mappedTriToQuad(contMesh['elementType'], etaTri) # shape function derivative for jacobian        
                etaTri = mappingQuadToTri(etaTri) # overwrite eta with local quad Gauss point coordinates mapped onto triangle element
            else:              
                shapeFuncDeriv = get_dN(contMesh['elementType'], etaTri)
            
            # shape function
            shapeFunc = get_N(contMesh['elementType'], etaTri)
            
            # interpolation function 
            intFunc = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],numNodes,conf['discAlpha'],etaTri)
            
            g_el_Tri,h_el_Tri,c_el_Tri = integrationKernel(conf,cpCoord,elCoord,weightGP*JdetTri,shapeFunc,intFunc,shapeFuncDeriv) 

            # element matrices
            g_el += g_el_Tri
            h_el += h_el_Tri

            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el += c_el_Tri

    return g_el,h_el,c_el

def matrixAssembly(conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing):
    """
    Assemble the global system matrices of the isentropic collocation BEM. 
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinuous physical mesh properties
    [in]  contMesh              Dictionary containing the continuous geometrical mesh properties
    [in]  numCollocFieldPoints  Total number of collocation points (boundary solution) or fieldpoints (fieldpoint solution)
    [in]  pointsCoord           Real space coordinates of all collocation/fieldpoints
    [in]  performSing           Boolean value to determine whether singular integration is needed or not (e.g. for points exclusively in the field)
    [out] G                     Single layer potential
    [out] H                     Double layer potential
    [out] c0                    Integral free term
    """
        
    GP_dict = getAllGaussPoints() # 2D local coordinates, weights and total number of Gauss points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembling G, H matrices ...") 
    G = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # single layer potential
    H = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # double layer potential
    c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # integral free term (one for every cp)
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints): # collocation/field point loop
        
        pCoord = pointsCoord[pte,:] # collocation/field point coordinates
        singElem,DOF = findSingularity(discMesh['elements'],pte)
                    
        for el in range(discMesh['numElements']): # element loop
                 
            # singularity check
            if performSing and el == singElem:
                isSingular = True
            else: 
                isSingular = False
        
            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                g_el,h_el,c_el = singularIntegration(contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D])
                countSing += 1
                
            else:
                # regular Gauss integration with adaptive GP number
                g_el,h_el,c_el = regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict)
                countReg += 1
            
            # fill matrices with element arrays
            G[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = g_el
            H[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el
            c0[0,pte] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            
        if conf['intExt'] == -1: 
            c0[0,pte] += 1 # complementary for exterior problems
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(np.round(c0[0,pte],8))
        print(outputMsgC0) # output message to check accuracy
    
    print("Performed singular integrations:", countSing)   
    print("Performed regular integrations:", countReg)
    
    return G,H,c0

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

from shapeIntFunc import get_dNdisc
from localCoordinates import calc_dNdiscGlobal, calc_dNdiscTang, separateNodalCoordinates
from auxiliaryFunctions import calcDiagMatrixFromScalar, calcDiagMatrixFromArray, gmresMatMat, conditionalDecorator
from scipy.sparse import lil_matrix, diags, linalg, csc_matrix
from memory_profiler import profile
profMemory = True

#@conditionalDecorator(profile,profMemory)
def tangentialDerivativeMatrices(conf,contMesh,discMesh):
    """
    Assemble the global tangential derivative matrices for viscothermal acoustics. 
    Note: For memory savings the sparse matrices are stored in scipy csc format.
    
    [in]    conf               Dictionary including all model configuration parameters
    [in]    contMesh           Dictionary containing the continuous geometrical mesh properties    
    [in]    discMesh           Dictionary containing the discontinuous physical mesh properties    
    [out]   DT1/2              Global tangential derivative matrix in t1/t2 direction
                               Structure: sparse, block diagonal matrices with square 
                               blocks of size (number of discontinuous polynomials per element)^2    
    """
    
    # initialize
    numPhysNodes = conf['numPhysNodes']
    numNodes = discMesh['numNodes']
    
    DT1 = lil_matrix((numNodes,numNodes), dtype=float)
    DT2 = lil_matrix((numNodes,numNodes), dtype=float)
      
    # evaluate the Lagrangian polynomials at the discontinuous nodes
    etaDisc = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],numPhysNodes,conf['discAlpha']) # isoparametric space coord
    shapeFuncDeriv = get_dN(contMesh['elementType'], etaDisc)
    intFuncDeriv = get_dNdisc(conf['elementShape'],conf['polynomialOrder'],numPhysNodes,conf['discAlpha'],etaDisc)

    for el in range(contMesh['numElements']): # element loop
    
        # extract nodal information of geometrical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        
        # get the derivatives of the interpolation functions w.r.t. x,y,z for the considered element
        J = calcJacobian(shapeFuncDeriv,elCoord)
        intFuncDeriv_glob = calc_dNdiscGlobal(J,shapeFuncDeriv,intFuncDeriv,conf['intExt'])
        
        # get the tangential derivatives w.r.t. to t1,t2 for the considered element
        intFuncDeriv_t1, intFuncDeriv_t2 = calc_dNdiscTang(J,intFuncDeriv_glob,conf['intExt'])
        
        # write element block matrices into global arrays
        idx = slice(numPhysNodes*el,numPhysNodes*(el+1))
        DT1[idx,idx] = intFuncDeriv_t1
        DT2[idx,idx] = intFuncDeriv_t2
    
    return DT1.tocsc(),DT2.tocsc()

#@conditionalDecorator(profile,profMemory)  
def viscothermalIntegrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv):
    """
    Evaluate the integration kernel functions (Green's fundamental solution and 
    its normal derivative) for the viscothermal BEM element matrices.
    Note: The kernel is the same for the regular and singular integration routine.
    All Gauss points are considered simultaneously, by using 3D array calculations,
    and later on summed up.
    
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  elCoord           Real space coordinates of continuous nodes on current element  
    [in]  weightGP          2D Gauss integration weights for chosen integration order
    [in]  shapeFunc         Continuous shape function evaluated at Gauss points
    [in]  intFunc           Discontinuous interpolation function evaluated at Gauss points
    [in]  shapeFuncDeriv    Derivative of continuous shape function evaluated at Gauss points
    [out] g_el_a/h/v        Single layer potential of Gauss points on current element
    [out] h_el_a/h/v        Double layer potential of Gauss points on current element
    [out] c_el              Integral free term of Gauss points on current element
    """
      
    GPcoord = shapeFunc@elCoord # discontinuous nodal coordinates of the mapped element in real space
      
    # Jacobian determinant for isoparametric mapping
    # unit normal vector in Gauss points x
    J = calcJacobian(shapeFuncDeriv,elCoord)
    nxVec_unit,Jdet = calcNvecJdet(J,conf['intExt'])
 
    # Green's function (fundamental solution) G and its derivative dG
    # as well as the first derivative of the Laplace Kernel dG0 
    # w.r.t. the normal vector nx (do Rego Silva p. 10)
    rVec = GPcoord-pCoord # source point - receiver point (collocation or field point)
    r = np.linalg.norm(rVec,axis=1) # |x-y| 
    drdnx = np.einsum("ij,ij->i",rVec/r[:,None],nxVec_unit)
    
    G_a = 1./(4.*np.pi*r)*np.exp(1j*conf['k_a']*r)
    dGdnx_a = G_a*(1j*conf['k_a']*r-1.)/r*drdnx
    G_h = 1./(4.*np.pi*r)*np.exp(1j*conf['k_h']*r)
    dGdnx_h = G_h*(1j*conf['k_h']*r-1.)/r*drdnx  
    G_v = 1./(4.*np.pi*r)*np.exp(1j*conf['k_v']*r)
    dGdnx_v = G_v*(1j*conf['k_v']*r-1.)/r*drdnx          
    
    G0 = 1./(4.*np.pi*r)
    dG0dnx = -G0*drdnx/r
    
    # element matrices
    integrationFactor = intFunc*Jdet[:,None]*weightGP[:,None]
    g_el_a = G_a[:,None]*integrationFactor
    h_el_a = dGdnx_a[:,None]*integrationFactor
    g_el_h = G_h[:,None]*integrationFactor
    h_el_h = dGdnx_h[:,None]*integrationFactor
    g_el_v = G_v[:,None]*integrationFactor
    h_el_v = dGdnx_v[:,None]*integrationFactor
    
    # integral free term determined indirectly through quasi static case (Kaltenbacher p. 91)
    c_el = dG0dnx*Jdet*weightGP
    
    return np.sum(g_el_a,axis=0),np.sum(g_el_h,axis=0),np.sum(g_el_v,axis=0),np.sum(h_el_a,axis=0),np.sum(h_el_h,axis=0),np.sum(h_el_v,axis=0),-np.sum(c_el) # summation over all Gauss points              

#@conditionalDecorator(profile,profMemory)
def viscothermalRegularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict):
    """
    Regular numerical integration, using adaptive Gauss legendre quadrature,
    and final assembly of viscothermal BEM element matrices. 
    
    [in]  contMesh          Dictionary containing the continuous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  el                Index of current element  
    [in]  GP_dict           Dictionary containing all local 2D coordinates and 2D integration weights
    [in]  shapeInt_dict     Dictionary containing all evaluated shape function, interpolation function and shape function derivates 
    [out] g_el_a/h/v        Element single layer potential
    [out] h_el_a/h/v        Element double layer potential 
    [out] c_el              Element integral free term
    """
    
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    
    # get 2D polynomial transformed local coordinates, weights and total number of Gauss points (number depending on colloc source point distance)
    weightGP,numGP_1D = getAdaptiveGaussPoints(elCoord,pCoord,GP_dict)
  
    # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number      
    shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
    
    # element matrices and integral free term
    g_el_a,g_el_h,g_el_v,h_el_a,h_el_h,h_el_v,c_el = viscothermalIntegrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv)
    
    return g_el_a,g_el_h,g_el_v,h_el_a,h_el_h,h_el_v,c_el 

#@conditionalDecorator(profile,profMemory)
def viscothermalSingularIntegration(contMesh,conf,cpCoord,el,DOF,singGP_dict):
    """
    Weakly singular numerical integration, using a polar transformation on 
    triangles and Gauss legendre quadrature, and final assembly of viscothermal
    BEM element matrices.
    Note: The additional Jacobian for polartransforming the Gauss points to 
    triangles is considered by multiplication with the Gauss integration weights.
        
    [in]  contMesh          Dictionary containing the continuous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  el                Index of current element  
    [in]  DOF               The element's degree of free which represents the singularity
    [in]  singGP_dict       Dictionary containing the local 2D coordinates and 2D integration weights according to chosen singular integration order
    [out] g_el_a/h/v        Acoustic/thermal/viscous element single layer potential
    [out] h_el_a/h/v        Acoustic/thermal/viscous element double layer potential
    [out] c_el              Element integral free term
    """
    numNodes = conf['numPhysNodes']
    
    etaCP_sing = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
    if conf['elementShape'] == 'triangular':
        etaCP_sing = mappingTriToQuad(etaCP_sing) # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTriangle
      
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
      
    etaGP,weightGP,numGP_2D = singGP_dict.values() # get 2D local coordinates, weights and total number of Gauss points for fix singNumGP 
    
    # initialize
    g_el_a = np.zeros((numNodes),dtype=complex)
    g_el_h = np.zeros((numNodes),dtype=complex)
    g_el_v = np.zeros((numNodes),dtype=complex)
    h_el_a = np.zeros((numNodes),dtype=complex)
    h_el_h = np.zeros((numNodes),dtype=complex)
    h_el_v = np.zeros((numNodes),dtype=complex)
    c_el = 0.
    
    numTri = 4 # number triangles on (quadrilaterial) element

    for tri in range(numTri): # triangle loop
            
            etaTri,JdetTri = polarTrafoTriangle(etaCP_sing,etaGP,tri) # polar transformation on triangle elements  
        
            # since Gauss points coordinates get polar transformed for each triangle shape/int functions cannot be precaluculated so easily like in regularIntegration()
            # shape function derivative 
            if conf['elementShape'] == 'triangular':
                shapeFuncDeriv = get_dN_mappedTriToQuad(contMesh['elementType'], etaTri) # shape function derivative for jacobian        
                etaTri = mappingQuadToTri(etaTri) # overwrite eta with local quad Gauss point coordinates mapped onto triangle element
            else:              
                shapeFuncDeriv = get_dN(contMesh['elementType'], etaTri)
            
            # shape function
            shapeFunc = get_N(contMesh['elementType'], etaTri)
            
            # interpolation function 
            intFunc = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],numNodes,conf['discAlpha'],etaTri)
            
            g_el_a_Tri,g_el_h_Tri,g_el_v_Tri,h_el_a_Tri,h_el_h_Tri,h_el_v_Tri,c_el_Tri = viscothermalIntegrationKernel(conf,cpCoord,elCoord,weightGP*JdetTri,shapeFunc,intFunc,shapeFuncDeriv) 

            # element matrices
            g_el_a += g_el_a_Tri
            g_el_h += g_el_h_Tri
            g_el_v += g_el_v_Tri
            h_el_a += h_el_a_Tri
            h_el_h += h_el_h_Tri
            h_el_v += h_el_v_Tri

            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el += c_el_Tri

    return g_el_a,g_el_h,g_el_v,h_el_a,h_el_h,h_el_v,c_el

@conditionalDecorator(profile,profMemory)
def assembleViscothermalMatrices(conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing):
    """
    Assemble the global acoustic, thermal and viscous matrices of the viscothermal collocation BEM
    by using the isentropic integration routines adapted to 3 different wave numbers resulting
    in multiple single and double layer potentials (one for each Kirchhoff mode).
    Note: Since the viscothermal effects are rather local, the matrix entries for large
    distances between the collocation and integration point become zero, resulting in 
    sparse matrix patterns for G_h/v and H_h/v. For memory savings the sparse matrices 
    are stored in scipy lil --> csc format.
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinuous physical mesh properties
    [in]  contMesh              Dictionary containing the continuous geometrical mesh properties
    [in]  numCollocFieldPoints  Total number of collocation points (boundary solution) or fieldpoints (fieldpoint solution)
    [in]  pointsCoord           Real space coordinates of all collocation/fieldpoints
    [in]  performSing           Boolean value to determine whether singular integration is needed or not (e.g. for points exclusively in the field)
    [out] G_a/h/v               Acoustic/thermal/viscous single layer potential
    [out] H_a/h/v               Acoustic/thermal/viscous double layer potential
    [out] c0                    Integral free term
    """
        
    GP_dict = getAllGaussPoints() # 2D local coordinates, weights and total number of Gauss points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembling G, H matrices ...")
    numNodes = discMesh['numNodes']
    #G_a = np.memmap('./out/G_a.mymemmap', dtype=complex, mode='w+', shape=(numCollocFieldPoints,numNodes))
    G_a = np.zeros((numCollocFieldPoints,numNodes),dtype=complex) # acoustic single layer potential
    G_h = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # thermal single layer potential
    G_v = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # viscous single layer potential
    #H_a = np.memmap('./out/H_a.mymemmap', dtype=complex, mode='w+', shape=(numCollocFieldPoints,numNodes))
    H_a = np.zeros((numCollocFieldPoints,numNodes),dtype=complex) # acoustic double layer potential
    H_h = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # thermal double layer potential
    H_v = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # viscous double layer potential
    c0 = np.zeros((numCollocFieldPoints),dtype=float) # integral free term (one for every cp, not depending on k)

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints): # collocation/field point loop
        
        pCoord = pointsCoord[pte,:] # collocation/field point coordinates
        singElem,DOF = findSingularity(discMesh['elements'],pte)
                    
        for el in range(discMesh['numElements']): # element loop
                 
            # singularity check
            if performSing and el == singElem:
                isSingular = True
            else: 
                isSingular = False
                    
            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                g_el_a,g_el_h,g_el_v,h_el_a,h_el_h,h_el_v,c_el = viscothermalSingularIntegration(contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D])
                
            else:
                # regular Gauss integration with adaptive GP number
                g_el_a,g_el_h,g_el_v,h_el_a,h_el_h,h_el_v,c_el = viscothermalRegularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict)
            
            # fill matrices with element arrays
            idx = np.arange(discMesh['numNodPerEl']*el,discMesh['numNodPerEl']*(el+1))
            G_a[pte,idx] = g_el_a
            H_a[pte,idx] = h_el_a
            if np.any(g_el_h > 1e-20):
                G_h[pte,idx] = g_el_h
            if np.any(h_el_h > 1e-20):
                H_h[pte,idx] = h_el_h
            if np.any(g_el_v > 1e-20):
                G_v[pte,idx] = g_el_v
            if np.any(h_el_v > 1e-20):
                H_v[pte,idx] = h_el_v
            c0[pte] += c_el
            
        if conf['intExt'] == -1: 
            c0[pte] += 1 # complementary for exterior problems
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(np.round(c0[pte],8))
        print(outputMsgC0) # output message to check accuracy
            
    return G_a,G_h.tocsc(),G_v.tocsc(),H_a,H_h.tocsc(),H_v.tocsc(),c0

@conditionalDecorator(profile,profMemory)
def assembleViscothermalSystem(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,c0,DT1,DT2,v_b_n,v_b_t1,v_b_t2,p_inc,addIncidentPressure,numUnknowns):
    """
    Assemble the global system matrix and the right-hand-side of the viscothermal 
    collocation BEM, according to:
        S @ x = rhs
    in uncondensed (10 DOFs per node), partially condensed (4 DOFs per node)
    or fully condensed (1 DOF per node) format. The condensation is done using the
    Schur-complement. Furthermore, for the fully condensed system, the matrix-matrix-product 
    G^-1@H and a temporary value for the viscous velocities will be returned, to avoid recalculation of all 
    intermediate matrices while later reconstructing the condensed DOFs.
    Note: 
    - Since the sub-blocks of the uncondensed and partially condensed system matrix are mainly zero, 
    diagonal or sparse the full matrix will be sparse, too. For memory savings 
    and to ensure later usability of sparse solvers, the system matrix and the right-hand-side are stored in 
    scipy lil --> csc format for 10 and 4 DOFs. 
    - For the null-divergence equation, the tangential vectors 
    need to be broadcasted by multiplication with 1^T and then Hadamard-multiplied with DT,
    because the derivative is build by summation over all interpolation functions. This is not the 
    case for the normal direction, where the normal vector is diagonalized and then matrix-multiplied.
    In general the following holds: diag_arr@mat = (arr*1^T) o mat = mat_sparse.multiply(arr)
    - A_dense.dot(B_sparse) doesn't work since the numpy operator cannot interpret the sparse multiplication factor.
    A_sparse.dot(B_dense) on the other hand works, because scipy operator passes characteristic 
    for the math operation to second factor. As a remedy use A_dense.dot(B_sparse.toarray()) or A_dense @ B_sparse  
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinuous physical mesh properties
    [in]  G_a/h/v               Dense acoustic/ sparse thermal/viscous single layer potential
    [in]  H_a/h/v               Dense acoustic/ sparse thermal/viscous double layer potential
    [in]  c0                    Dense array of integral free terms
    [in]  DT1/2                 Sparse global tangential derivative matrix in t1/t2 direction
    [in]  v_b_n/t1/t2           csc-formatted normal and tangential boundary velocity
    [in]  p_inc                 csc-formatted complex incident pressure field
    [in]  addIncidentPressure   Boolean value to determine whether an incident pressure field is applied as boundary condition or not
    [in]  numUnknowns           Total number unknowns, depending on whether the systen was partially/fully condensed using the Schur-complement
    [out] S                     Dense fully condensed/sparse uncondensed/partially condensed global system matrix
    [out] rhs                   Dense fully condensed/sparse uncondensed/partially condensed right-hand-side array
    [out] G_a/h/vinvH_a/h/v     Dense acoustic/ sparse thermal/viscous matrix-matrix-product for reconstruction of d/dn unknowns
    [out] v_v_x/y/z_temp        Temporary list of contribution from BC [0] and multiplication factor for p_a [1] for reconstruction of v_v_x/y/z
    """
        
    nN = discMesh['numNodes'] # number of Nodes on element
    
    # create local variables for viscothermal constants
    phi_a = conf['phi_a']
    phi_h = conf['phi_h']
    tau_a = conf['tau_a']
    tau_h = conf['tau_h']
    del conf
    
    # create local arrays for the nodal local coordinate components
    nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = separateNodalCoordinates(discMesh)
    del discMesh
    
    # add the integral free term to the double layer potentials (this should be done beforehand)
    for i in range(nN): # add the integral free term for H_a by looping through diagonal entries to avoid creating a new dense diag matrix
        H_a[i,i] += c0[i]          
    H_h += diags(c0,format="csc") # add the integral free term for H_h by creating a sparse diag matrix          
    H_v += diags(c0,format="csc") # add the integral free term for H_v by creating a sparse diag matrix   
    del c0,i
    
    # assemble global matrix according to the requested system size
    if numUnknowns == 10:
    
        """
        Sparse global system containing 10 sub-blocks (uncondesed, all physical unknowns remain)
        
        \ Discretized acoustic BIE                   \      \ p_a      \     \ -p_inc \
        \ Discretized thermal BIE                    \      \ dp_a/dn  \     \    0   \ 
        \ Discretized viscous BIE in x-direction     \      \ p_h      \     \    0   \
        \ Discretized viscous BIE in y-direction     \      \ dp_h/dn  \     \    0   \
        \ Discretized viscous BIE in z-direction     \   @  \ v_vx     \  =  \    0   \
        \ Isothermal boundary condition              \      \ dv_vx/dn \     \    0   \
        \ No-slip boundary condition in n-direction  \      \ v_vy     \     \ v_b_n  \
        \ No-slip boundary condition in t1-direction \      \ dv_vy/dn \     \ v_b_t1 \
        \ No-slip boundary condition in t2-direction \      \ v_vz     \     \ v_b_t2 \
        \ Null-divergence equation                   \      \ dv_vz/dn \     \    0   \
        """        
        # create sparse diag matrices from local arrays
        diag_nx = calcDiagMatrixFromArray(nx)
        diag_ny = calcDiagMatrixFromArray(ny)
        diag_nz = calcDiagMatrixFromArray(nz)
        diag_t1x = calcDiagMatrixFromArray(t1x)
        diag_t1y = calcDiagMatrixFromArray(t1y)
        diag_t1z = calcDiagMatrixFromArray(t1z)
        diag_t2x = calcDiagMatrixFromArray(t2x)
        diag_t2y = calcDiagMatrixFromArray(t2y)
        diag_t2z = calcDiagMatrixFromArray(t2z)
        del nx,ny,nz
        
        # pre-allocate memory
        S = lil_matrix((nN*10,nN*10),dtype=complex)
        rhs = lil_matrix((nN*10,1),dtype=complex)
        
        # assemble rhs
        if addIncidentPressure:
            rhs[0*nN:1*nN,0] = -p_inc
        rhs[6*nN:7*nN,0] = v_b_n
        rhs[7*nN:8*nN,0] = v_b_t1
        rhs[8*nN:9*nN,0] = v_b_t2
        del p_inc,v_b_n,v_b_t1,v_b_t2
        rhs = rhs.tocsc()
        
        # assemble S
        diag_phi_a = calcDiagMatrixFromScalar(phi_a,nN)
        diag_phi_h = calcDiagMatrixFromScalar(phi_h,nN)
        diag_tau_a = calcDiagMatrixFromScalar(tau_a,nN)
        diag_tau_h = calcDiagMatrixFromScalar(tau_h,nN)        
        
        # row 1
        S[0*nN:1*nN,0*nN:1*nN]  = H_a                   # * p_a
        S[0*nN:1*nN,1*nN:2*nN]  = -G_a                  # * dp_a/dn
        del H_a,G_a
        # row 2
        S[1*nN:2*nN,2*nN:3*nN]  = H_h                   # * p_h
        S[1*nN:2*nN,3*nN:4*nN]  = -G_h                  # * dp_h/dn
        del H_h,G_h
        # row 3
        S[2*nN:3*nN,4*nN:5*nN]  = H_v                   # * v_vx
        S[2*nN:3*nN,5*nN:6*nN]  = -G_v                  # * dv_vx/dn
        del H_v,G_v
        # row 4
        S[3*nN:4*nN,6*nN:7*nN]  = S[2*nN:3*nN,4*nN:5*nN]    # * v_vy                                       
        S[3*nN:4*nN,7*nN:8*nN]  = S[2*nN:3*nN,5*nN:6*nN]    # * dv_vy/dn                                                 
        # row 5
        S[4*nN:5*nN,8*nN:9*nN]  = S[2*nN:3*nN,4*nN:5*nN]    # * v_vz                                      
        S[4*nN:5*nN,9*nN:10*nN] = S[2*nN:3*nN,5*nN:6*nN]    # dv_vz/dn
        # row 6
        S[5*nN:6*nN,0*nN:1*nN]  = diag_tau_a            # * p_a
        S[5*nN:6*nN,2*nN:3*nN]  = diag_tau_h            # * p_h
        del diag_tau_a,diag_tau_h
        # row 7
        S[6*nN:7*nN,1*nN:2*nN]  = diag_phi_a            # * dp_a/dn
        S[6*nN:7*nN,3*nN:4*nN]  = diag_phi_h            # * dp_h/dn
        S[6*nN:7*nN,4*nN:5*nN]  = diag_nx               # * v_vx
        S[6*nN:7*nN,6*nN:7*nN]  = diag_ny               # * v_vy
        S[6*nN:7*nN,8*nN:9*nN]  = diag_nz               # * v_vz
        del diag_phi_a,diag_phi_h
        # row 8
        S[7*nN:8*nN,0*nN:1*nN]  = DT1.multiply(phi_a)   # * p_a
        S[7*nN:8*nN,2*nN:3*nN]  = DT1.multiply(phi_h)   # * p_h
        S[7*nN:8*nN,4*nN:5*nN]  = diag_t1x              # * v_vx
        S[7*nN:8*nN,6*nN:7*nN]  = diag_t1y              # * v_vy
        S[7*nN:8*nN,8*nN:9*nN]  = diag_t1z              # * v_vz
        # row 9
        S[8*nN:9*nN,0*nN:1*nN]  = DT2.multiply(phi_a)   # * p_a
        S[8*nN:9*nN,2*nN:3*nN]  = DT2.multiply(phi_h)   # * p_h
        S[8*nN:9*nN,4*nN:5*nN]  = diag_t2x              # * v_vx
        S[8*nN:9*nN,6*nN:7*nN]  = diag_t2y              # * v_vy
        S[8*nN:9*nN,8*nN:9*nN]  = diag_t2z              # * v_vz
        del phi_a,phi_h,diag_t1x,diag_t1y,diag_t1z,diag_t2x,diag_t2y,diag_t2z
        # row 10
        S[9*nN:10*nN,4*nN:5*nN] = DT1.multiply(t1x) + DT2.multiply(t2x)     # * v_vx
        S[9*nN:10*nN,5*nN:6*nN] = diag_nx                                   # * dv_vx/dn
        S[9*nN:10*nN,6*nN:7*nN] = DT1.multiply(t1y) + DT2.multiply(t2y)     # * v_vy
        S[9*nN:10*nN,7*nN:8*nN] = diag_ny                                   # * dv_vy/dn
        S[9*nN:10*nN,8*nN:9*nN] = DT1.multiply(t1z) + DT2.multiply(t2z)     # * v_vz
        S[9*nN:10*nN,9*nN:10*nN] = diag_nz                                  # * dv_vz/dn
        del DT1,DT2,diag_nx,diag_ny,diag_nz,t1x,t1y,t1z,t2x,t2y,t2z
        
        S = S.tocsc()
        
        # Define dummy variables (not relevant for numUnknowns = 10) for consistent function output
        G_ainvH_a,G_hinvH_h,G_vinvH_v,v_vx_temp,v_vy_temp,v_vz_temp = 0,0,0,0,0,0
        
    elif numUnknowns == 4:
            
        """
        Sparse global system containing 4 sub-blocks (partially condensed)
        
        \ No-slip boundary condition in n-direction  \      \ p_a  \     \ v_b_n - phi_a*G_a^(-1)@p_inc \
        \ No-slip boundary condition in t1-direction \      \ v_vx \     \ v_b_t1                       \
        \ No-slip boundary condition in t2-direction \   @  \ v_vy \  =  \ v_b_t2                       \
        \ Null-divergence equation                   \      \ v_vz \     \   0                          \
        """
        
        if addIncidentPressure: G_aInv_mod = csc_matrix(phi_a*np.linalg.inv(G_a) @ p_inc.toarray())
        else: G_aInv_mod = 0
        del p_inc  
        
        # calculate result of the matrix product by use of direct solvers instead 
        # of explicitly building the inverses A@X = B --> X = A^-1@B
        #G_ainvH_a = np.memmap('./out/G_ainvH_a.mymemmap', dtype=complex, mode='w+', shape=(nN,nN))
        G_ainvH_a = np.linalg.solve(G_a,H_a) # dense direct solver
        del G_a,H_a
        G_hinvH_h = linalg.spsolve(G_h,H_h) # sparse direct solver
        del G_h,H_h            
        G_vinvH_v = linalg.spsolve(G_v,H_v)                        
        del G_v,H_v
        
        # create sparse diag matrices from local arrays
        diag_nx = calcDiagMatrixFromArray(nx)
        diag_ny = calcDiagMatrixFromArray(ny)
        diag_nz = calcDiagMatrixFromArray(nz)
        diag_t1x = calcDiagMatrixFromArray(t1x)
        diag_t1y = calcDiagMatrixFromArray(t1y)
        diag_t1z = calcDiagMatrixFromArray(t1z)
        diag_t2x = calcDiagMatrixFromArray(t2x)
        diag_t2y = calcDiagMatrixFromArray(t2y)
        diag_t2z = calcDiagMatrixFromArray(t2z)
        del nx,ny,nz
        
        # pre-allocate memory
        S = lil_matrix((nN*4,nN*4),dtype=complex)
        rhs = lil_matrix((nN*4,1),dtype=complex)
        
        # assemble rhs
        # Note: Although rhs will be mostly populated, a sparse data format
        # is kept for later use of sparse solvers. 
        rhs[0*nN:1*nN,0] = v_b_n - G_aInv_mod 
        del G_aInv_mod
        rhs[1*nN:2*nN,0] = v_b_t1
        rhs[2*nN:3*nN,0] = v_b_t2
        del v_b_n,v_b_t1,v_b_t2
        rhs = rhs.tocsc()
        
        # assemble S 
        # row 1
        S[0*nN:1*nN,0*nN:1*nN]  = (phi_a*G_ainvH_a - G_hinvH_h.multiply(tau_a/tau_h*phi_h)).A  # * p_a (Note: Substraction np.array - scipy.sparse gives np.matrix. Bugfix for now: np.matrix.A)
        S[0*nN:1*nN,1*nN:2*nN]  = diag_nx   # *v_vx
        S[0*nN:1*nN,2*nN:3*nN]  = diag_ny   # *v_vy
        S[0*nN:1*nN,3*nN:4*nN]  = diag_nz   # *v_vz
        # row 2
        S[1*nN:2*nN,0*nN:1*nN]  = DT1.multiply(phi_a-tau_a/tau_h*phi_h)   # * p_a
        S[1*nN:2*nN,1*nN:2*nN]  = diag_t1x   # *v_vx
        S[1*nN:2*nN,2*nN:3*nN]  = diag_t1y   # *v_vy
        S[1*nN:2*nN,3*nN:4*nN]  = diag_t1z   # *v_vz
        del diag_t1x,diag_t1y,diag_t1z
        # row 3
        S[2*nN:3*nN,0*nN:1*nN]  = DT2.multiply(phi_a-tau_a/tau_h*phi_h)   # * p_a
        S[2*nN:3*nN,1*nN:2*nN]  = diag_t2x   # *v_vx
        S[2*nN:3*nN,2*nN:3*nN]  = diag_t2y   # *v_vy
        S[2*nN:3*nN,3*nN:4*nN]  = diag_t2z   # *v_vz
        del phi_a,phi_h,tau_a,tau_h,diag_t2x,diag_t2y,diag_t2z
        # row 4
        S[3*nN:4*nN,1*nN:2*nN]  = diag_nx.dot(G_vinvH_v) + DT1.multiply(t1x) + DT2.multiply(t2x)   # *v_vx
        S[3*nN:4*nN,2*nN:3*nN]  = diag_ny.dot(G_vinvH_v) + DT1.multiply(t1y) + DT2.multiply(t2y)   # *v_vy
        S[3*nN:4*nN,3*nN:4*nN]  = diag_nz.dot(G_vinvH_v) + DT1.multiply(t1z) + DT2.multiply(t2z)   # *v_vz
        del DT1,DT2,diag_nx,diag_ny,diag_nz,t1x,t1y,t1z,t2x,t2y,t2z 
        
        S = S.tocsc()
        
        # Define dummy variables (not relevant for numUnknowns = 4) for consistent function output
        v_vx_temp,v_vy_temp,v_vz_temp = 0,0,0
        
    elif numUnknowns == 1:
            
        """
        Dense global system matrix containing 1 sub-block (fully condensed)
        
        \ Null-divergence equation \   @   \ p_a \ = \ ... \
        """
        
        # calculate explicit inverse of dense G_a if required
        if addIncidentPressure: G_aInv_mod = csc_matrix(phi_a*np.linalg.inv(G_a) @ p_inc.toarray())
        else: G_aInv_mod = 0
        del p_inc                      
    
        # calculate result of the matrix product by use of direct solvers instead 
        # of explicitly building the inverses A@X = B --> X = A^-1@B
        #G_ainvH_a = np.memmap('./out/G_ainvH_a.mymemmap', dtype=complex, mode='w+', shape=(nN,nN))
        G_ainvH_a = np.linalg.solve(G_a,H_a) # dense direct solver
        del G_a,H_a
        G_hinvH_h = linalg.spsolve(G_h,H_h) # sparse direct solver
        del G_h,H_h            
        G_vinvH_v = linalg.spsolve(G_v,H_v)                     
        del G_v,H_v
        
        # calculate intermediate coefficients
        r_ah = tau_a/tau_h*phi_h # scalar ratio for relation between acoustic and thermal pressure
        r_ah2 = phi_a-r_ah 
        del phi_h,tau_a,tau_h

        # assemble temporary variable list for v_v
        v_vx_temp = [nx*(v_b_n-G_aInv_mod).toarray() + t1x*v_b_t1.toarray() + t2x*v_b_t2.toarray(),   # dense
                     (G_hinvH_h.multiply(r_ah*nx)                                                     # sparse 
                      - DT1.multiply(r_ah2*t1x)                                                       # ...   
                      - DT2.multiply(r_ah2*t2x)).toarray()                                            # ... to dense 
                     - nx*phi_a*G_ainvH_a]                                                            # dense
        v_vy_temp = [ny*(v_b_n-G_aInv_mod).toarray() + t1y*v_b_t1.toarray() + t2y*v_b_t2.toarray(), 
                     (G_hinvH_h.multiply(r_ah*ny) 
                      - DT1.multiply(r_ah2*t1y) 
                      - DT2.multiply(r_ah2*t2y)).toarray() 
                     - ny*phi_a*G_ainvH_a]
        v_vz_temp = [nz*(v_b_n-G_aInv_mod).toarray() + t1z*v_b_t1.toarray() + t2z*v_b_t2.toarray(), 
                     (G_hinvH_h.multiply(r_ah*nz) 
                      - DT1.multiply(r_ah2*t1z) 
                      - DT2.multiply(r_ah2*t2z)).toarray() 
                     - nz*phi_a*G_ainvH_a]

        # assemble rhs by use of sparsely stored intermediate matrices and finally turn vector dense 
        #rhs =  np.memmap('./out/rhs.mymemmap', dtype=complex, mode='w+', shape=(nN,1))
        rhs = ((G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                                       # sparse matrix-vec products 
                   + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                     # ...   
                   + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)) @ (v_b_n - G_aInv_mod)               
                  +(G_vinvH_v.multiply(t1x.T*nx+t1y.T*ny+t1z.T*nz)                    
                    + DT1.multiply(t1x.T*t1x+t1y.T*t1y+t1z.T*t1z)                            
                    + DT2.multiply(t1x.T*t2x+t1y.T*t2y+t1z.T*t2z)) @ v_b_t1  
                  +(G_vinvH_v.multiply(t2x.T*nx+t2y.T*ny+t2z.T*nz)                   
                    + DT1.multiply(t2x.T*t1x+t2y.T*t1y+t2z.T*t1z)                       
                    + DT2.multiply(t2x.T*t2x+t2y.T*t2y+t2z.T*t2z)) @ v_b_t2).toarray()             # ... vector to dense                 
        del G_aInv_mod,v_b_n,v_b_t1,v_b_t2
        
        # assemble S
        #S =  np.memmap('./out/S.mymemmap', dtype=complex, mode='w+', shape=(nN,nN))
        S = ((- (G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                                       # sparse matrix-matrix products
                    + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                     # ...   
                    + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)) @ G_hinvH_h.multiply(r_ah)         # ... 
                 + (G_vinvH_v.multiply(t1x.T*nx+t1y.T*ny+t1z.T*nz)                    
                    + DT1.multiply(t1x.T*t1x+t1y.T*t1y+t1z.T*t1z)                            
                    + DT2.multiply(t1x.T*t2x+t1y.T*t2y+t1z.T*t2z)) @ DT1.multiply(r_ah2)
                 + (G_vinvH_v.multiply(t2x.T*nx+t2y.T*ny+t2z.T*nz)                   
                    + DT1.multiply(t2x.T*t1x+t2y.T*t1y+t2z.T*t1z)                       
                    + DT2.multiply(t2x.T*t2x+t2y.T*t2y+t2z.T*t2z)) @ DT2.multiply(r_ah2)).toarray()  # ... matrix to dense
                 + (G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                                      # add to dense 
                    + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                       # ...   
                    + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)).toarray() @ (phi_a*G_ainvH_a))
        del DT1,DT2,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,r_ah,r_ah2
        
    else: print("Given number of unknowns not implemented yet for viscothermal BEM matrix system!")
    
    return S,rhs,G_ainvH_a,G_hinvH_h,G_vinvH_v,v_vx_temp,v_vy_temp,v_vz_temp

@conditionalDecorator(profile,profMemory)
def assembleViscothermalSystem1VarPa(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,c0,DT1,DT2,v_b_n,v_b_t1,v_b_t2,p_inc,addIncidentPressure,avoidDenseInversion,useIterativeSolver):
    """
    Assemble the global system matrix and the right-hand-side of the viscothermal 
    collocation BEM, according to:
        S @ x = rhs
    in fully condensed (1 DOF per node) format. The condensation is done using the
    Schur-complement. There are two formulations available for the condensed system, 
    the latter of which avoids inverting the dense acoustic matrices, 
    leading to a more efficient computation. Contrary to the function assembleViscothermalSystem()
    no additional outputs are created for later reconstruction of the remaining unknowns. This functions
    aims to give an less costly solution to the lossy system focusing on the main quantity, the acoustic pressure.
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinuous physical mesh properties
    [in]  G_a/h/v               Dense acoustic/ sparse thermal/viscous single layer potential
    [in]  H_a/h/v               Dense acoustic/ sparse thermal/viscous double layer potential
    [in]  c0                    Dense array of integral free terms
    [in]  DT1/2                 Sparse global tangential derivative matrix in t1/t2 direction
    [in]  v_b_n/t1/t2           csc-formatted normal and tangential boundary velocity
    [in]  p_inc                 csc-formatted complex incident pressure field
    [in]  addIncidentPressure   Boolean value to determine whether an incident pressure field is applied as boundary condition or not
    [in]  avoidDenseInversion   Boolean value to determine whether the original fully condensed or the modified formulation shall be used            
    [out] S                     Dense fully condensed/sparse uncondensed/partially condensed global system matrix
    [out] rhs                   Dense fully condensed/sparse uncondensed/partially condensed right-hand-side array
    """
    
    nN = discMesh['numNodes'] # number of Nodes on element
    
    # create local variables for viscothermal constants
    phi_a = conf['phi_a']
    phi_h = conf['phi_h']
    tau_a = conf['tau_a']
    tau_h = conf['tau_h']
    del conf
    
    # calculate intermediate coefficients
    r_ah = tau_a/tau_h*phi_h # scalar ratio for relation between acoustic and thermal pressure
    r_ah2 = phi_a-r_ah 
    del phi_h,tau_a,tau_h
    
    # create local arrays for the nodal local coordinate components
    nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = separateNodalCoordinates(discMesh)
    del discMesh
    
    # add the integral free term to the double layer potentials (this should be done beforehand)
    for i in range(nN): # add the integral free term for H_a by looping through diagonal entries to avoid creating a new dense diag matrix
        H_a[i,i] += c0[i]                       
    H_h += diags(c0,format="csc") # add the integral free term for H_h by creating a sparse diag matrix          
    H_v += diags(c0,format="csc") # add the integral free term for H_v by creating a sparse diag matrix   
    del c0,i
    
    # calculate result of the matri-matrix-product without
    # explicitly building the inverses A@X = B --> X = A^-1@B ...
    if useIterativeSolver:
        # ... by use of an iterative solver (preferable because of close-to-diagonal matrices --> fast convergence)
        G_hinvH_h = gmresMatMat(G_h,H_h,nN)
        del G_h,H_h
        G_vinvH_v = gmresMatMat(G_v,H_v,nN)                                 
        del G_v,H_v
    else:
        # ... by use of a sparse LU-factorization (direct solver)
        G_hinvH_h = linalg.spsolve(G_h,H_h)
        del G_h,H_h            
        G_vinvH_v = linalg.spsolve(G_v,H_v)                     
        del G_v,H_v

    if avoidDenseInversion == False:
        
        # calculate explicit inverse of dense G_a if required
        if addIncidentPressure: G_aInv_mod = csc_matrix(phi_a*np.linalg.inv(G_a) @ p_inc.toarray())
        else: G_aInv_mod = 0
        del p_inc
    
        # directly calculate result of matrix-matrix-product
        #G_ainvH_a = np.memmap('./out/G_ainvH_a.mymemmap', dtype=complex, mode='w+', shape=(nN,nN))
        G_ainvH_a = np.linalg.solve(G_a,H_a) # dense direct solver
        del G_a,H_a
        
        # assemble S
        #S =  np.memmap('./out/S.mymemmap', dtype=complex, mode='w+', shape=(nN,nN))
        S = ((- (G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                                    # sparse 
                 + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                     # ...   
                 + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)) @ G_hinvH_h.multiply(r_ah)         # ... 
              + (G_vinvH_v.multiply(t1x.T*nx+t1y.T*ny+t1z.T*nz)                    
                 + DT1.multiply(t1x.T*t1x+t1y.T*t1y+t1z.T*t1z)                            
                 + DT2.multiply(t1x.T*t2x+t1y.T*t2y+t1z.T*t2z)) @ DT1.multiply(r_ah2)
              + (G_vinvH_v.multiply(t2x.T*nx+t2y.T*ny+t2z.T*nz)                   
                 + DT1.multiply(t2x.T*t1x+t2y.T*t1y+t2z.T*t1z)                       
                 + DT2.multiply(t2x.T*t2x+t2y.T*t2y+t2z.T*t2z)) @ DT2.multiply(r_ah2)).toarray()  # ... to dense
              + (G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                                      # sparse 
                 + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                       # ...   
                 + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)).toarray() @ (phi_a*G_ainvH_a))
        del G_ainvH_a,G_hinvH_h,phi_a,r_ah,r_ah2
        
        # assemble rhs by use of sparsely stored intermediate matrices and BC-vectors
        #rhs =  np.memmap('./out/S.mymemmap', dtype=complex, mode='w+', shape=(nN,1))
        rhs = ((G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                                     # sparse 
                 + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                     # ...   
                 + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)) @ (v_b_n - G_aInv_mod)             # ... to dense
               +(G_vinvH_v.multiply(t1x.T*nx+t1y.T*ny+t1z.T*nz)                    
                 + DT1.multiply(t1x.T*t1x+t1y.T*t1y+t1z.T*t1z)                            
                 + DT2.multiply(t1x.T*t2x+t1y.T*t2y+t1z.T*t2z)) @ v_b_t1  
               +(G_vinvH_v.multiply(t2x.T*nx+t2y.T*ny+t2z.T*nz)                   
                 + DT1.multiply(t2x.T*t1x+t2y.T*t1y+t2z.T*t1z)                       
                 + DT2.multiply(t2x.T*t2x+t2y.T*t2y+t2z.T*t2z)) @ v_b_t2).toarray()                 
        del G_vinvH_v,G_aInv_mod,v_b_n,v_b_t1,v_b_t2,DT1,DT2,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z
    
    else:
        
        # calculate array and convert to dense
        if addIncidentPressure: p_inc_mod = phi_a*p_inc.toarray()
        else: p_inc_mod = 0
        del p_inc
 
        # calc inverse of sparse matric to avoid inverting G_a
        SnInv = linalg.inv((G_vinvH_v.multiply(nx.T*nx+ny.T*ny+nz.T*nz)                               
                            + DT1.multiply(nx.T*t1x+ny.T*t1y+nz.T*t1z)                                      
                            + DT2.multiply(nx.T*t2x+ny.T*t2y+nz.T*t2z)).tocsc())

        # assemble S
        #S =  np.memmap('./out/S.mymemmap', dtype=complex, mode='w+', shape=(nN,nN))
        S = (G_a @ (- G_hinvH_h.multiply(r_ah) + SnInv.dot(
            (G_vinvH_v.multiply(t1x.T*nx+t1y.T*ny+t1z.T*nz)                    
              + DT1.multiply(t1x.T*t1x+t1y.T*t1y+t1z.T*t1z)                            
              + DT2.multiply(t1x.T*t2x+t1y.T*t2y+t1z.T*t2z)) @ DT1.multiply(r_ah2)
            +(G_vinvH_v.multiply(t2x.T*nx+t2y.T*ny+t2z.T*nz)                   
              + DT1.multiply(t2x.T*t1x+t2y.T*t1y+t2z.T*t1z)                       
              + DT2.multiply(t2x.T*t2x+t2y.T*t2y+t2z.T*t2z)) @ DT2.multiply(r_ah2))).toarray()
            + phi_a*H_a)
        del H_a,G_hinvH_h,r_ah,r_ah2,phi_a

        # assemble rhs by use of sparsely stored intermediate matrices and BC-vectors
        #rhs =  np.memmap('./out/S.mymemmap', dtype=complex, mode='w+', shape=(nN,1))
        rhs = (G_a @ (v_b_n + SnInv.dot(
            (G_vinvH_v.multiply(t1x.T*nx+t1y.T*ny+t1z.T*nz)                    
              + DT1.multiply(t1x.T*t1x+t1y.T*t1y+t1z.T*t1z)                            
              + DT2.multiply(t1x.T*t2x+t1y.T*t2y+t1z.T*t2z)) @ v_b_t1  
            +(G_vinvH_v.multiply(t2x.T*nx+t2y.T*ny+t2z.T*nz)                   
              + DT1.multiply(t2x.T*t1x+t2y.T*t1y+t2z.T*t1z)                       
              + DT2.multiply(t2x.T*t2x+t2y.T*t2y+t2z.T*t2z)) @ v_b_t2)).toarray() 
            - p_inc_mod)                
        del G_a,SnInv,G_vinvH_v,DT1,DT2,v_b_n,v_b_t1,v_b_t2,p_inc_mod,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z

    return S,rhs

@conditionalDecorator(profile,profMemory)
def solveSystem(S,rhs,numUnknowns,useIterativeSolver):
    """
    Solve the viscothermal system S @ x = rhs by use of an iterative or direct (sparse or dense) solver, 
    depending on format of system components as function of number of unknowns.
    
    [in]  S                     Sparse/dense global system matrix
    [in]  rhs                   Sparse/dense right-hand-side 
    [in]  numUnknowns           Total number of unknowns, depending on whether the systen was partially/fully condensed
    [out] x                     Nodal solution vector 
    """
    
    if useIterativeSolver:
        from auxiliaryFunctions import gmresCounter
        if numUnknowns == 1:
            x = linalg.gmres(S,rhs,callback=gmresCounter())[0][:,None]
        else:
            x = linalg.gmres(S,rhs.toarray(),callback=gmresCounter())[0][:,None]
    else:
        if numUnknowns == 1:
            x = np.linalg.solve(S,rhs)
        else:    
            x = linalg.spsolve(S,rhs)[:,None]
        
    return x

@conditionalDecorator(profile,profMemory)    
def reconstructUnknowns(conf,numUnknowns,x,G_ainvH_a,G_hinvH_h,G_vinvH_v,v_vx_temp,v_vy_temp,v_vz_temp):
    """
    Separate the physical quantities from the solution vector and reconstruct all
    viscothermal DOFs, which were not explicity solved for in the condensed system formulations.
    
    [in]  conf                  Dictionary including all model configuration parameters
    [in]  numUnknowns           Total number unknowns, depending on whether the systen was partially/fully condensed using the Schur-complement
    [in]  x                     Nodal solution vector 
    [in]  G_a/h/vinvH_a/h/v     Matrix-matrix-product for reconstruction of d/dn unknowns
    [in]  v_v_x/y/z_temp        Temporary list of contribution from BC [0] and multiplication factor for p_a [1] for reconstruction of v_v_x/y/z
    [out] p_a/h                 Acoustic/thermal pressure in physical nodes
    [out] dp_a/h                Normal derivative of acoustic/thermal pressure in physical nodes
    [out] v_vx/y/z              x/y/z component of viscous velocity in physical nodes
    [out] dv_vx/y/z             Normal derivative of x/y/z component of viscous velocity in physical nodes
    """
    
    if numUnknowns == 10:
        
        p_a,dp_a,p_h,dp_h,v_vx,dv_vx,v_vy,dv_vy,v_vz,dv_vz = np.split(x,numUnknowns)
    
    elif numUnknowns == 4:
        
        p_a,v_vx,v_vy,v_vz = np.split(x,numUnknowns)
        
    elif numUnknowns == 1:
        
        p_a = x      
        v_vx = v_vx_temp[0] + v_vx_temp[1] @ p_a
        del v_vx_temp
        v_vy = v_vy_temp[0] + v_vy_temp[1] @ p_a
        del v_vy_temp
        v_vz = v_vz_temp[0] + v_vz_temp[1] @ p_a
        del v_vz_temp
        
    else: print("Given number of unknowns not implemented yet for unknown reconstruction!")  
    
    if numUnknowns == 1 or numUnknowns == 4:
            
        p_h = -conf['tau_a']/conf['tau_h']*p_a
        
        dp_a = G_ainvH_a.dot(p_a)
        del G_ainvH_a
        dp_h = G_hinvH_h.dot(p_h)
        del G_hinvH_h
        dv_vx = G_vinvH_v.dot(v_vx)
        dv_vy = G_vinvH_v.dot(v_vy)
        dv_vz = G_vinvH_v.dot(v_vz)
        del G_vinvH_v
    
    return p_a,dp_a,p_h,dp_h,v_vx,dv_vx,v_vy,dv_vy,v_vz,dv_vz


######## UNUSED/NOT WORKING FUNCTIONS #########################################

def polynomTrafoGaussPoints(etaGP,elementType,idxRmin,D):
    """
    3rd order polynomial transformation of local 2D Gauss point coordinates to 
    condense Gauss points on element close to singularity.
    Taken from Telles1987
    Note: Doesn't work propperly yet, so doesn't get called. Otherwise functions 
    stored in shapeInt_dict need to be updated according to new Gauss point coordinates
    >> precalculation in regular integration meaningless.
    
    [in]  etaGP           2D local Gauss point coordinates
    [in]  elementType     Element type of continuous geometry
    [in]  idxRmin         Node index of nearest node on element      
    [in]  D               Dimensionless minimum distance between collocation point and nearest node on element
    [out] etaGP_trans     Mapped 2D local Gauss point coordinates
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
    
    # plot Gauss points before and after trafo
    # if .05<D and D <= 1.3: # visualize GP grid for small D
    #     figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
    #     axA.plot(etaGP[:,0],etaGP[:,1],'rx')
    #     axA.plot(etaGP_trans[:,0],etaGP_trans[:,1],'bx')
    #     axA.plot(etaS[0],etaS[1],'ko')
    #     pyplot.show()
    
    return etaGP_trans,Jdet_trans

@njit
def singularityCheck(elindices,cp):
    """
    Check if the current collocation point is part of the current element 
    (if its node index is equal to one of the DOFs of the element) 
    so that 3D Green Function becomes singular.
    
    [in]   elindices    Discontinuous node indices of the current element
    [in]   cp           Node index of current collocation point
    [out]  isSingular   Boolean value to determine whether singularity was found or not
    [out]  DOF          The element's degree of freedom which represents the singularity
    """
      
    isSingular = False
    DOF = 0
    
    for node in range(len(elindices)): # check if collocation point is on element (is equal to one of the DOF of element) so that 3D Green Func is singular
        if cp == elindices[node]:
            isSingular = True
            DOF = node
        
    return isSingular,DOF

def assembleViscothermalMatrices_separate(conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing):
    """
    Seperately assemble the global acoustic, thermal and viscous matrices of the 
    viscothermal collocation BEM by using the isentropic integration routines.
    Note: Since the viscothermal effects are rather local, the matrix entries for large
    distances between the collocation and integration point become zero, resulting in 
    sparse matrix patterns for G_h/v and H_h/v. For memory savings the sparse matrices 
    are stored in scipy lil --> csc format.
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinuous physical mesh properties
    [in]  contMesh              Dictionary containing the continuous geometrical mesh properties
    [in]  numCollocFieldPoints  Total number of collocation points (boundary solution) or fieldpoints (fieldpoint solution)
    [in]  pointsCoord           Real space coordinates of all collocation/fieldpoints
    [in]  performSing           Boolean value to determine whether singular integration is needed or not (e.g. for points exclusively in the field)
    [out] G_a,G_h,G_v           Acoutic, thermal, viscous single layer potential
    [out] H_a,H_h,H_v           Acoustic, thermal, viscous, double layer potential
    [out] c0                    Integral free term
    """
        
    GP_dict = getAllGaussPoints() # 2D local coordinates, weights and total number of Gauss points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembling G, H matrices ...")
    numNodes = discMesh['numNodes']
    G_a = np.zeros((numCollocFieldPoints,numNodes),dtype=complex) # acoustic single layer potential
    H_a = np.zeros((numCollocFieldPoints,numNodes),dtype=complex) # acoustic double layer potential
    G_h = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # thermal single layer potential
    H_h = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # thermal double layer potential
    G_v = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # viscous single layer potential
    H_v = lil_matrix((numCollocFieldPoints,numNodes),dtype=complex) # viscous double layer potential
    c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # acoustic integral free term (one for every cp)

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints): # collocation/field point loop
        
        pCoord = pointsCoord[pte,:] # collocation/field point coordinates
        singElem,DOF = findSingularity(discMesh['elements'],pte)
                    
        for el in range(discMesh['numElements']): # element loop
                 
            # singularity check
            if performSing and el == singElem:
                isSingular = True
            else: 
                isSingular = False
                    
            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                conf['k'] = conf['k_a']
                g_el_a,h_el_a,c_el = singularIntegration(contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D])
                conf['k'] = conf['k_h']
                g_el_h,h_el_h,__ = singularIntegration(contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D])
                conf['k'] = conf['k_v']
                g_el_v,h_el_v,__ = singularIntegration(contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D])
                
            else:
                # regular Gauss integration with adaptive GP number
                conf['k'] = conf['k_a']
                g_el_a,h_el_a,c_el = regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict)
                conf['k'] = conf['k_h']
                g_el_h,h_el_h,__ = regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict)
                conf['k'] = conf['k_v']
                g_el_v,h_el_v,__ = regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict)
            
            # fill matrices with element arrays
            idx = slice(discMesh['numNodPerEl']*el,discMesh['numNodPerEl']*(el+1))
            G_a[pte,idx] = g_el_a
            H_a[pte,idx] = h_el_a
            G_h[pte,idx] = g_el_h
            H_h[pte,idx] = h_el_h 
            G_v[pte,idx] = g_el_v
            H_v[pte,idx] = h_el_v            
            c0[0,pte] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
             
        if conf['intExt'] == -1: 
            c0[0,pte] += 1 # complementary for exterior problems

        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(np.round(c0[0,pte],8))
        print(outputMsgC0) # output message to check accuracy
    
    return G_a,H_a,G_h.tocsc(),H_h.tocsc(),G_v.tocsc(),H_v.tocsc(),c0
