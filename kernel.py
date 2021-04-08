#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 10:22:03 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from numba import njit
from scipy.special import roots_legendre
from shapeIntFunc import get_N, get_dN, get_ddN, get_Ndisc, get_dNdisc, getAllShapeIntFunctions, get_dN_mappedTriToQuad
from localCoordinates import evalDiscLocCoord, mappingQuadToTri, mappingTriToQuad, polarTrafoTriangle, polarTrafoTriangleBM, polynomTrafoGaussPoints
#from matplotlib import pyplot

######## (ADAPTIVE) (MAPPED) GAUSS POINTS AND WEIGHTS #########################

#@njit doesn't work (calls function)
def getAllGaussianPoints(hyperInt):
    """
    Calculates 2D local coordinates of gaussian points on quadrilateral element
    and 2D (+ for Burton Miller 1D) integration weights for all possible gauss 
    integration orders which might occur during the regular integration. Stores 
    results in new dictionary with 1D number of gaussian points as key.
    
    [in]   hyperInt   Boolean value to determine wether hypersingular integration for Burton Miller will be performed or not
    [out]  GP_dict    Dictionary containing all local 2D coordinates and 2D integration weights
    """
  
    GP_dict = {}
    
    for numGP_1D in [4,6,8,10,12,24,36]:
        
        #GP1D,w1D = np.polynomial.legendre.leggauss(numGP_1D) # get 1D local gauss point coordinates and weights on standard interval -1,1
        GP1D,w1D = roots_legendre(numGP_1D) # scipy.special faster then np.poly...
        etaGP = np.array(np.meshgrid(GP1D,GP1D)).T.reshape(-1,2) # matrix of local 2D gauss point coordinates as all combination of 1D coords
        w2D = np.array(np.meshgrid(w1D,w1D)).T.reshape(-1,2) # matrix of all weight combinations
        weight = w2D[:,0]*w2D[:,1] # array of integration weights
        
        GP_dict[numGP_1D]={'etaGP':etaGP,'weight':weight,'numGP_2D':numGP_1D**2}
                
        if hyperInt: # for hadamard regularization one-dimensional integration required
            GP_dict[numGP_1D]['weightGP1'] = w2D[:,0]
            
    return GP_dict

#@njit doesn't work (changing input/output size)
def evalDecisionCriterion(coordElemNodes,coordCollocPoint):
    """
    Evaluates the dimensionless minimum distance D as a decission criterion for
    setting the order of regular gauss integration. To do so, the distance R between the 
    current collocation point and the nodes of the current element as well as 
    the element side lengths h1 and h2 as distances between two 
    adjacent element nodes will be calculated.
    Taken from Brebbia1984, DOI: 10.1007/978-3-642-48860-3
    Note: This works only if the nodes are numbered clockwise or anti-clockwise.
      
    [in]   coordElemNodes      Real space coordinates of continous nodes on current element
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
    Evaluates the regular gauss integration order depending on the dimensionless minimum distance 
    D between the current collocation point and nearest node on the current element.
    Taken from Marburg2017, DOI: 10.1007/978-3-319-59038-7_3
    Note: Handling for D <.05 needs to be done!
      
    [in]   D               Dimensionless minimum distance between collocation point and nearest node on element
    [out]  numGP_1D        1D number of gaussian points (integration order)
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

def getAdaptiveGaussianPoints(elCoord,pCoord,GP_dict):
    """
    Adaptively determines the required number of gaussian points for accurate regular integration
    and calculates their 2D local coordinates and integration weights.
    Note: Normally a polynomial transformation of the coordinates in case of near singularity, 
    should be performed here, but, since Telles transformation doesn't work propperly yet, 
    transformation excluded. Fix required!
    
    [in]  elCoord     Real space coordinates of continous nodes on current element    
    [in]  pCoord      Real space coordinates of current collocation/fieldpoint
    [in]  GP_dict     Dictionary containing local coordinates and integration weights for all possible gauss integration orders
    [out] weight      2D gauss integration weights for chosen integration order
    [out] numGP_1D    Chosen 1D number of gaussian points
    """

    relDist,idxRmin = evalDecisionCriterion(elCoord,pCoord)
    numGP_1D = numberOfGaussPoints(relDist) # get number of gauss points depending on relative distance   
    weight = GP_dict[numGP_1D]['weight']# get 2D local coordinates, weights and total number of gaussian points for adaptive numGP

    return weight,numGP_1D

############ REGULAR AND SINGULAR NUMERICAL INTEGRATION (GAUSS) ###############

def calcNvecJdet(shapeFuncDeriv,elCoord,intExt):
    """
    Calculate the unit normal vector, the Jacobian matrix
    and its determinant for the isoparametric mapping.
    Taken from Wu2000, ISBN: 978-1-85312-570-6
    
    [in]     shapeFuncDeriv   First derivarive of the continuous shape functions evaluated at either the gaussian points x or the collocation points y 
    [in]     elCoord          Real space coordinates of the continous nodes on the current element
    [in]     intExt           Direction of normal vector, depending on interior/exterior analysis type
    [out]    nVec_unit        Unit normal vector in gaussian or collocation points
    [out]    Jdet             Determinant for mapping and gauss integration in isoparametric space
    """
    
    J = np.matmul(shapeFuncDeriv,elCoord) # jacobian matrix
    tVec1 = J[:,0,:] # tangential vectors
    tVec2 = J[:,1,:]
    nVec = np.cross(tVec1,tVec2) # normal vector
    Jdet = np.linalg.norm(nVec,axis=1) # jacobian determinante
    nVec_unit = nVec/Jdet[:,None]*intExt # unit normal vector
    
    return nVec_unit,Jdet

def integrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv):
    """
    Evaluates the integration kernel functions (Green's fundamental solution and 
    its normal derivative) for the BEM element matrices.
    Taken from Marburg2017, DOI: 10.1007/978-3-319-59038-7_3
    Note: The kernel is the same for the regular and singular integration routine.
    
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  elCoord           Real space coordinates of continous nodes on current element  
    [in]  weightGP          2D gauss integration weights for chosen integration order
    [in]  shapeFunc         Continuous shape function evaluated at gaussian points
    [in]  intFunc           Discontinous interpolation function evaluated at gaussian points
    [in]  shapeFuncDeriv    Derivative of continuous shape function evaluated at gaussian points
    [out] g_el              Single layer potential of gaussian points on current element
    [out] h_el              Double layer potential f gaussian points on current element
    [out] c_el              Integral free term of gaussian points on current element
    """
      
    GPcoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element in real space
      
    # Jacobian determinant for isoparametric mapping
    # unit normal vector in gaussian points x
    nxVec_unit,Jdet = calcNvecJdet(shapeFuncDeriv,elCoord,conf['intExt'])
 
    # Green's function (fundamental solution) G and its derivative dG
    # as well as the first derivative of the Laplace Kernel dG0 
    # w.r.t. the normal vector nx (do Rego Silva p. 10)
    rVec = GPcoord[:,0,:]-pCoord # source point - receiver point (collocation or field point)
    r = np.linalg.norm(rVec,axis=1) # |x-y| 
    ikr = 1j*conf['k']*r
    drdnx = np.einsum("ij,ij->i",rVec/r[:,None],nxVec_unit)
    G = 1./(4.*np.pi*r)*np.exp(ikr)
    G0 = 1./(4.*np.pi*r)
    dGdnx = G*(ikr-1.)/r*drdnx
    dG0dnx = -G0*drdnx/r
    
    # element matrices
    g_el = G[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    h_el = dGdnx[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    
    # integral free term determined indirectly through quasi static case (Kaltenbacher p. 91)
    c_el = dG0dnx*Jdet*weightGP
    
    return g_el,h_el,c_el               

def regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict):
    """
    Regular numerical integration, using adaptive gauss legendre quadrature,
    and final assembly of BEM element matrices. 
    
    [in]  contMesh          Dictionary containing the continous geometrical mesh properties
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
    
    # get 2D polynomial transformed local coordinates, weights and total number of gaussian points (number depending on colloc source point distance)
    weightGP,numGP_1D = getAdaptiveGaussianPoints(elCoord,pCoord,GP_dict)
  
    # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number      
    shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
    
    # element matrices and integral free term
    g_el,h_el,c_el = integrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv)
    
    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),-np.sum(c_el) # summation over all gaussian points

def singularIntegration(contMesh,conf,cpCoord,el,DOF,singGP_dict):
    """
    Weakly singular numerical integration, using a polar transformation on triangles and 
    gauss legendre quadrature, and final assembly of BEM element matrices. 
    
    [in]  contMesh          Dictionary containing the continous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  el                Index of current element  
    [in]  DOF               The element's degree of free which represents the singularity
    [in]  singGP_dict       Dictionary containing the local 2D coordinates and 2D integration weights according to chosen singular integration order
    [out] g_el              Element single layer potential
    [out] h_el              Element double layer potential
    [out] c_el              Element integral free term
    """

    etaCP_sing = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
    if conf['elementShape'] == 'triangular':
        etaCP_sing = mappingTriToQuad(etaCP_sing) # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTriangle
      
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
      
    etaGP,weightGP,numGP_2D = singGP_dict.values() # get 2D local coordinates, weights and total number of gaussian points for fix singNumGP 
    
    # initialize
    g_el = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    h_el = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    c_el = np.zeros((numGP_2D,),dtype=float)
    numTri = 4 # number triangles on (quadrilaterial) element

    for tri in range(numTri): # triangle loop
            
            etaTri,JdetTri = polarTrafoTriangle(etaCP_sing,etaGP,tri) # polar transformation on triangle elements  
        
            # since gauss points coordinates get polar transformed for each triangle shape/int functions cannot be precaluculated so easily like in regularIntegration()
            # shape function derivative 
            if conf['elementShape'] == 'triangular':
                shapeFuncDeriv = get_dN_mappedTriToQuad(contMesh['elementType'], etaTri) # shape function derivative for jacobian        
                etaTri = mappingQuadToTri(etaTri) # overwrite eta with local quad gauss point coordinates mapped onto triangle element
            else:              
                shapeFuncDeriv = get_dN(contMesh['elementType'], etaTri)
            
            # shape function
            shapeFunc = get_N(contMesh['elementType'], etaTri)
            
            # interpolation function 
            intFunc = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaTri)
            
            g_el_Tri,h_el_Tri,c_el_Tri = integrationKernel(conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv) 

            # element matrices
            g_el += g_el_Tri*JdetTri[:,None]
            h_el += h_el_Tri*JdetTri[:,None]

            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el += c_el_Tri*JdetTri

    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),-np.sum(c_el) # summation over all gaussian points

@njit
def singularityCheck(elindices,cp):
    """
    Checks if the current collocation point is part of the current element 
    (if its node index is equal to one of the DOFs of the element) 
    so that 3D Green Function becomes singular.
    
    [in]   elindices    Discontinous node indices of the current element
    [in]   cp           Node index of current collocation point
    [out]  isSingular   Boolean value to determine whether singularity was found or not
    [out]  DOF          The element's degree of free which represents the singularity
    """
      
    isSingular = False
    DOF = 0
    
    for node in range(len(elindices)): # check if collocation point is on element (is equal to one of the DOF of element) so that 3D Green Func is singular
        if cp == elindices[node]:
            isSingular = True
            DOF = node
        
    return isSingular,DOF

def matrixAssembly(conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing):
    """
    Assembly of the global system matrices of the isentropic collocation BEM. 
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinous physical mesh properties
    [in]  contMesh              Dictionary containing the continous geometrical mesh properties
    [in]  numCollocFieldPoints  Total number of collocation points (boundary solution) or fieldpoints (fieldpoint solution)
    [in]  pointsCoord           Real space coordinates of all collocation/fieldpoints
    [in]  performSing           Boolean value to determine wether singular integration is needed or not (e.g. for points exclusively in the field)
    [out] G                     Single layer potential
    [out] H                     Double layer potential
    [out] c0                    Integral free term
    """
        
    GP_dict = getAllGaussianPoints(False) # 2D local coordinates, weights and total number of gaussian points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembly G, H matrices ...") 
    G = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # single layer potential
    H = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # double layer potential
    c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # integral free term (one for every cp)
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints): # collocation/field point loop
        
        singularityFound = False # for each collocation point there is only one singularity -> perform singularityCheck only until sing found
        
        for el in range(discMesh['numElements']): # element loop
        
            pCoord = pointsCoord[pte,:] # collocation/field point coordinates
            
            # singularity check
            if performSing and singularityFound == False: isSingular,DOF = singularityCheck(discMesh['elements'][el,:],pte) # for field point analysis only regular integration
            else: isSingular = False
                    
            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                g_el,h_el,c_el = singularIntegration(contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D])
                countSing += 1
            else:
                # regular Gauss integration with adaptive GP number
                g_el,h_el,c_el = regularIntegration(contMesh,conf,pCoord,el,GP_dict,shapeInt_dict)
                countReg += 1
            
            # fill matrices with element vectors
            G[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = g_el
            H[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el
            c0[0,pte] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            
        if conf['intExt'] == -1: c0[0,pte] += 1 # complementary for exterior problems
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(np.round(c0[0,pte],8))
        print(outputMsgC0) # output message to check singularity
    
    print("Performed singular integrations:", countSing)   
    print("Performed regular integrations:", countReg)
    
    return G,H,c0

############ BURTON MILLER SPECIFIC FUNCTIONS #################################

def integrationKernelBM(conf,cpCoord,nyVec_unit,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv):
    """
    Evaluates the integration kernel functions (first and second order derivative
    of Green's fundamental solution) for the Burton Miller element matrices.
    Taken from Marburg2017, DOI: 10.1007/978-3-319-59038-7_3, based on Burton1997, ISBN: 2053-9169
    Note: The kernel is the same for the regular and singular integration routine.
    
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  nyVec_unit        Unit normal vector in current collocation point
    [in]  elCoord           Real space coordinates of continous nodes on current element  
    [in]  weightGP          2D gauss integration weights for chosen integration order
    [in]  shapeFunc         Continuous shape function evaluated at gaussian points
    [in]  intFunc           Discontinous interpolation function evaluated at gaussian points
    [in]  shapeFuncDeriv    Derivative of continuous shape function evaluated at gaussian points
    [out] e_el              Derivative of single layer potential of gaussian points on current element
    [out] f_el              Derivative of double layer potential f gaussian points on current element
    """
      
    GPcoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element in real space
    
    # Jacobian determinant for isoparametric mapping
    # unit normal vector in gaussian points x
    nxVec_unit,Jdet = calcNvecJdet(shapeFuncDeriv,elCoord,conf['intExt'])
    
    # Green's function (fundamental solution) G and its derivatives dG
    # as well as the first derivative of the Laplace Kernel dG0 
    # w.r.t. the normal vector in gauss point x and ny in collocation point y
    rVec = GPcoord[:,0,:]-cpCoord # source point - receiver point (collocation point)
    r = np.linalg.norm(rVec,axis=1) # |x-y| 
    ikr = 1j*conf['k']*r
    drdnx = np.einsum("ij,ij->i",rVec/r[:,None],nxVec_unit) # dot product
    drdny = -np.einsum("ij,ij->i",rVec/r[:,None],nyVec_unit[:,None].T) # neg. due to rvec pointing in opposite direction
    G = 1./(4.*np.pi*r)*np.exp(ikr)
    dGdny = G*(ikr-1.)/r*drdny
    nxny = np.einsum("ij,ij->i",nxVec_unit,nyVec_unit[:,None].T) # dot product
    ddGdnxy = G*((3.-3.*ikr-conf['k']**2*r**2)*drdnx*drdny + (1.-ikr)*nxny)/(r**2)
    
    # element matrices
    e_el = ddGdnxy[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    f_el = dGdny[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    
    return e_el,f_el 

def regularIntegrationBM(contMesh,conf,cpCoord,cpVec_unit,el,GP_dict,shapeInt_dict):
    """
    Regular numerical integration, using adaptive gauss legendre quadrature,
    and final assembly of BEM element matrices. 
    
    [in]  contMesh          Dictionary containing the continous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  cpVec_unit        Unit normal vector in current collocation point
    [in]  el                Index of current element  
    [in]  GP_dict           Dictionary containing all local 2D coordinates and 2D integration weights
    [in]  shapeInt_dict     Dictionary containing all evaluated shape function, interpolation function and shape function derivates 
    [out] e_el              Derivative of element single layer potential
    [out] f_el              Derivative of element double layer potential
    """
    
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    
    # get 2D polynomial transformed local coordinates, weights and total number of gaussian points (number depending on colloc source point distance)
    weightGP,numGP_1D = getAdaptiveGaussianPoints(elCoord,cpCoord,GP_dict)
    
    # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number      
    shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
    
    e_el_GP,f_el_GP = integrationKernelBM(conf,cpCoord,cpVec_unit,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv)
    
    # element matrices
    e_el = e_el_GP
    f_el = f_el_GP
    
    return np.sum(e_el,axis=0),np.sum(f_el,axis=0) # summation over all gaussian points

def hypersingularIntegrationBM(contMesh,conf,cpCoord,nVec_sing_unit,el,DOF,singGP_dict):
    """
    Hyper singular numerical integration, using gauss legendre quadrature, 
    a polar transformation on triangles and regularization in the sense of hadamard finite parts, 
    and final assembly of Burton Miller element matrices.
    Taken from doRegoSilva1994, ISBN: 1853122939 , based on Guiggiani1992, DOI: 10.1115/1.2893766
    
    [in]  contMesh          Dictionary containing the continous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  nVec_sing_unit    Unit normal vector in current collocation point
    [in]  el                Index of current element  
    [in]  DOF               The element's degree of free which represents the singularity
    [in]  singGP_dict       Dictionary containing the local 2D coordinates and 2D integration weights according to chosen singular integration order
    [out] e_el              Derivative of flement single layer potential
    [out] f_el              Derivative of element double layer potential
    """
    
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    etaCP_sing = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
                 
    dN_sing = get_dN(contMesh['elementType'], etaCP_sing)
    ddN_sing = get_ddN(contMesh['elementType'], etaCP_sing)
    dNdisc_sing = get_dNdisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaCP_sing)
   
    N0_sing = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaCP_sing) 
    dNdiscdEta1_sing = dNdisc_sing[0,:]
    dNdiscdEta2_sing = dNdisc_sing[1,:]   
    J_sing = np.matmul(dN_sing,elCoord) # jacobian matrix
    dxdEta1_sing = J_sing[0,:]
    dxdEta2_sing = J_sing[1,:]
    nVec_sing = np.cross(dxdEta1_sing,dxdEta2_sing) # normal vector in collocation point
    J0_sing = np.linalg.norm(nVec_sing) # jacobian determinante
    #nVec_sing_unit = nVec_sing/J0_sing*conf['intExt'] # unit normal vector (same as input)
    dJ_sing = np.matmul(ddN_sing,elCoord)
    ddxddEta1_sing = dJ_sing[0,:]
    ddxddEta2_sing = dJ_sing[1,:]
    ddxdEta1dEta2_sing = dJ_sing[2,:]
    dJdEta1_sing = conf['intExt']*(np.cross(ddxddEta1_sing,dxdEta2_sing) + np.cross(dxdEta1_sing,ddxdEta1dEta2_sing))
    dJdEta2_sing = conf['intExt']*(np.cross(ddxdEta1dEta2_sing,dxdEta2_sing) + np.cross(dxdEta1_sing,ddxddEta2_sing))
    
    etaGP,weightGP,numGP_2D,weightGP1 = singGP_dict.values() # get 2D local coordinates, weights and total number of gaussian points for fix singNumGP 
    
    # initialize
    e_el = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    f_el = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    numTri = 4 # number triangles on (quadrilaterial) element

    for tri in range(numTri): # triangle loop
            
            etaTri,JdetTri,rho,__,__ = polarTrafoTriangleBM(etaCP_sing,etaGP[:,0],etaGP[:,1],tri) # polar transformation on triangle elements  
        
            # since gauss points coordinates get polar transformed for each triangle shape/int functions cannot be precaluculated so easily like in regularIntegration()
            # shape function derivative              
            shapeFuncDeriv = get_dN(contMesh['elementType'], etaTri)
            
            # shape function
            shapeFunc = get_N(contMesh['elementType'], etaTri)
            
            # interpolation function 
            intFunc = get_Ndisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaTri)
                
            e_el_Tri,f_el_Tri = integrationKernelBM(conf,cpCoord,nVec_sing_unit,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv) 
            
            # element matrices
            e_el += e_el_Tri*JdetTri[:,None]
            f_el += f_el_Tri*JdetTri[:,None]
            
            # polar coordinate mapping for GPy set to 1
            __,__,rhoHyper,thetaHyper,Jdet_dTheta = polarTrafoTriangleBM(etaCP_sing,etaGP[:,0],np.ones_like(etaGP[:,1]),tri)
            
            # coefficients for Taylor expansions           
            J1_sing = dJdEta1_sing[:,None]*np.cos(thetaHyper) + dJdEta2_sing[:,None]*np.sin(thetaHyper)
            N1_sing = dNdiscdEta1_sing[:,None]*np.cos(thetaHyper) + dNdiscdEta2_sing[:,None]*np.sin(thetaHyper)
            
            Ai = dxdEta1_sing[:,None]*np.cos(thetaHyper) + dxdEta2_sing[:,None]*np.sin(thetaHyper)
            Bi = ddxddEta1_sing[:,None]/2*np.cos(thetaHyper)**2 + ddxddEta2_sing[:,None]/2*np.sin(thetaHyper)**2 + np.cos(thetaHyper)*np.sin(thetaHyper)*ddxdEta1dEta2_sing[:,None]
            A = np.sqrt(np.einsum("ij,ij->j",Ai,Ai))

            beta = 1./A
            gamma = -np.einsum("ij,ij->j",Ai,Bi)/(A**4)
            
            Sminus3 = beta**3
            Sminus2 = 3.*beta*gamma
            
            # Laurent series
            Fminus1 = Sminus2[:,None]*N0_sing*J0_sing + Sminus3[:,None]*(N1_sing.T*J0_sing+N0_sing*np.einsum("ij,ij->j",nVec_sing_unit[:,None],J1_sing)[:,None])
            Fminus2 = Sminus3[:,None]*N0_sing*J0_sing
    
            Fm1_factor = np.log(np.abs(rhoHyper/beta))
            Fm2_factor = gamma/(beta**2)+1./rhoHyper
            
            # Hadamard finite part
            e_Hadm1 = np.real((Fminus1*Fm1_factor[:,None] - Fminus2*Fm2_factor[:,None])*weightGP1[:,None]*Jdet_dTheta)/(4*np.pi)
            e_Hadm2 = -(Fminus2/(rho[:,None]**2) + Fminus1/rho[:,None])*JdetTri[:,None]/rho[:,None]*weightGP[:,None]/(4*np.pi)
            
            numGP_1D = int(np.sqrt(numGP_2D))
            gauss1D_idx = np.arange(0,numGP_2D,numGP_1D)
            
            e_el[gauss1D_idx,:] += e_Hadm1[gauss1D_idx,:]
            e_el += e_Hadm2
    
    return np.sum(e_el,axis=0),np.sum(f_el,axis=0) # summation over all gaussian points


def matrixAssemblyBM(conf,discMesh,contMesh,performSing):
    """
    Assembly of the global system matrices E and H for Burton Miller handling 
    of irregular frquencies in isentropic collocation BEM. 
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinous physical mesh properties
    [in]  contMesh              Dictionary containing the continous geometrical mesh properties
    [in]  performSing           Boolean value to determine wether singular integration is needed or not (e.g. for points exclusively in the field)
    [out] E                     Drivatvive of single layer potential for BM
    [out] F                     Derivative of double layer potential for BM
    """
        
    GP_dict = getAllGaussianPoints(True) # 2D local coordinates, weights and total number of gaussian points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembly E, F matrices for Burton Miller ...") 
    E = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) # derivative single layer potential
    F = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) # derivative double layer potential

    ## MATRIX ASSEMBLY ##
    for cp in range(discMesh['numNodes']): # collocation/field point loop
        
        singularityFound = False # for each collocation point there is only one singularity -> perform singularityCheck only until sing found
        
        for el in range(discMesh['numElements']): # element loop
        
            cpCoord = discMesh['nodes'][cp,:] # collocation point coordinates
            cpVec_unit = discMesh['nodalnvec'][cp,:] # unit normal vector in collocation point
            
            # singularity check
            if performSing and singularityFound == False: isSingular,DOF = singularityCheck(discMesh['elements'][el,:],cp) # for field point analysis only regular integration
            else: isSingular = False
                    
            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                e_el,f_el = hypersingularIntegrationBM(contMesh,conf,cpCoord,cpVec_unit,el,DOF,GP_dict[singNumGP_1D])
                
            else:
                # regular Gauss integration with adaptive GP number
                e_el,f_el = regularIntegrationBM(contMesh,conf,cpCoord,cpVec_unit,el,GP_dict,shapeInt_dict)
            
            # fill matrices with element vectors
            E[cp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = e_el
            F[cp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = f_el
            
    return E,F
    
