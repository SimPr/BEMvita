#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 10:22:03 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from numba import njit
from scipy.special import roots_legendre
from shapeIntFunc import get_N, get_dN, get_Ndisc, getAllShapeIntFunctions, calcNvecJdet, get_dN_mappedTriToQuad
from localCoordinates import evalContLocCoord, evalDiscLocCoord, mappingQuadToTri, mappingTriToQuad, polarTrafoTriangle
from auxiliaryFunctions import getElementType
from scipy import sparse
from scipy.sparse import dok_matrix


#from matplotlib import pyplot

######## (ADAPTIVE) (MAPPED) GAUSS POINTS AND WEIGHTS #########################

#@njit doesn't work (calls function)
def getAllGaussianPoints():
    """
    Calculates 2D local coordinates of gaussian points on quadrilateral element
    and 2D integration weights for all possible gauss integration orders which might 
    occur during the regular integration. Stores results in new dictionary with 1D 
    number of gaussian points as key.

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
        
    return GP_dict

#@njit doesn't work (changing input/output size)
def evalDecisionCriterion(coordElemNodes,coordCollocPoint):
    """
    Evaluates the dimensionless minimum distance D as a decission criterion for
    setting the order of regular gauss integration. To do so, the distance R between the 
    current collocation point and the nodes of the current element as well as 
    the element side lengths h1 and h2 as distances between two 
    adjacent element nodes will be calculated.
    Taken from Marburg2017, DOI: 10.1007/978-3-319-59038-7_3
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
    04.21.2021 : Updated with Telles transformation
    
    (Note: Normally a polynomial transformation of the coordinates in case of near singularity, 
    should be performed here, but, since Telles transformation doesn't work propperly yet, 
    transformation excluded. Fix required!)
    
    [in]  elCoord     Real space coordinates of continous nodes on current element    
    [in]  pCoord      Real space coordinates of current collocation/fieldpoint
    [in]  GP_dict     Dictionary containing local coordinates and integration weights for all possible gauss integration orders
    
    [out] weight      2D gauss integration weights for chosen integration order
    [out] numGP_1D    Chosen 1D number of gaussian points
    [out] Telles      Boolean used in order to perform or not a Telles' transformation
    [out] relDist     Parameter D used for the determination of the number of points
    [out] idxRmin     Node index of nearest node on element. 
    """

    relDist,idxRmin = evalDecisionCriterion(elCoord,pCoord)
    Telles = False
    
    if relDist < 3.6:
        Telles = True
        
    numGP_1D = numberOfGaussPoints(relDist) # get number of gauss points depending on relative distance   
    weight = GP_dict[numGP_1D]['weight']# get 2D local coordinates, weights and total number of gaussian points for adaptive numGP

    return weight,numGP_1D,Telles,relDist,idxRmin

######## TELLES TRANSFORMATION (NEAR-SINGULAR INTEGRALS) ######################

@njit
def CompGrad(elementShape,grad):
    """
    Determine the point after the computation of the gradient according to the element shape.
    Optimized with njit.
    See for getting an idea about the determination of the gradient: https://math.stackexchange.com/questions/3226936/projected-gradient-descent
    
    [in]  elementShape    Shape of the element
    [in]  grad            Gradient previously computed
    
    [out] x1              Nearest position on the element with respect to the singularity
    """
    
    # Main idea : minimize (etaX-grad[0,0])^2 and (etaY-grad[0,1])^2
    # with the constraints : 
    #       - etaX and etaY are between -1 and +1 for quadrilaterals 
    #       - etaX and etaY are between 0 and +1 for triangles
    # Important to consider these constraints in order to stay on the considered element !)

    if elementShape == 'quadrilateral':
        if grad[0,0]<1 and grad[0,0]>-1:
            x1loc = grad[0,0]
        elif grad[0,0]>=1:
            x1loc = 1
        else:
            x1loc = -1
        
        if grad[0,1]<1 and grad[0,1]>-1:
            x2loc = grad[0,1]
        elif grad[0,1]>=1:
            x2loc = 1
        else:
            x2loc = -1
    else:
        if grad[0,0]<1 and grad[0,0]>0:
            x1loc = grad[0,0]
        elif grad[0,0]>=1:
            x1loc = 1
        else:
            x1loc = 0
        
        if grad[0,1]<1 and grad[0,1]>0:
            x2loc = grad[0,1]
        elif grad[0,1]>=1:
            x2loc = 1
        else:
            x2loc = 0
        
    x1 = np.array([[x1loc,x2loc]])
    
    return x1
    

def ProjectedGradient(conf,contMesh,eta0,alpha,elementType,elCoord,xs): 
    """
    Projected Gradient Descent based method used in order to find the nearest point on a given element
    of a given point xs. 
    
    [in]  conf            Dictionary including all model configuration parameters 
    [in]  eta0            Beginning point on the element to begin the Projected Gradient Descent method
    [in]  alpha           Step of the method     
    [in]  elementType     Type of element
    [in]  elCoord         Coordinates of the continuous element
    [in]  xs              (Global) Coordinates of a given singularity
    
    [out] x1              Nearest position on the element with respect to the singularity
    """
    
    # Computation of the shape functions and their derivatives at the beginning point 
    # and global coordinates of this point
    shapeFunc = get_N(contMesh['elementType'],eta0)  
    shapeFuncDeriv = get_dN(contMesh['elementType'],eta0)[0,:,:]
    xglob = np.matmul(shapeFunc[0,:,:],elCoord)

    # Computation of the initial gradient
    dNelCoord = np.matmul(shapeFuncDeriv,elCoord)*2*(xglob-xs)
    grad = eta0 - alpha*np.sum(dNelCoord,axis=1)
    
    # Local coordinates of the new point after one descent
    x1 = CompGrad(conf['elementShape'],grad)    
    x2 = np.zeros((1,2))
    d =  np.linalg.norm(eta0 - x1)

    # Find the optimal position (i.e. the nearest position). 
    # d represents the distance between two consecutive computed points.
    while d>10**(-8):
        x2[0,0] = x1[0,0]
        x2[0,1] = x1[0,1]
        
        shapeFunc = get_N(contMesh['elementType'],x1)
        shapeFuncDeriv = get_dN(contMesh['elementType'],x1)[0,:,:]
        xglob = np.matmul(shapeFunc[0,:,:],elCoord)        
        
        dNelCoord = np.matmul(shapeFuncDeriv,elCoord)*2*(xglob-xs)
        grad = x1 - alpha*np.sum(dNelCoord,axis=1)
        
        x1 = CompGrad(conf['elementShape'],grad)
              
        d=np.linalg.norm(x2-x1)

    return x1

def polynomTrafoGaussPoints(conf,contMesh,etaGP,D,elementType,idxRmin,pCoord,elCoord):
    """
    3rd grade polynomial transformation of local 2D gauss point coordinates to 
    condense gaussian points on element close to singularity.
    Taken from Telles1987
    04.21.2021 : Updated with the Projected Gradient Descent method. Method can be used for lossy problems (depending on geometries).
    Only tested for quad elements.
    
    Note: Doesn't work propperly yet, so doesn't get called. Otherwise functions 
    stored in shapeInt_dict need to be updated according to new gauss point coordinates
    >> precalculation in regular integration meaningless.
  
    [in]  conf            Dictionary including all model configuration parameters. 
    [in]  etaGP           2D local gauss point coordinates.
    [in]  D               Dimensionless minimum distance between collocation point and nearest node on element.
    [in]  elementType     Element type of continous geometry.
    [in]  idxRmin         Node index of nearest node on element.    
    [in]  pCoord          Current collocation point which represents the singularity here.
    [in]  elCoord         Global coordinates of the current element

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
    
    # Based on the previous code : instead of beginning at the center of the element (eta0 = 0,0)
    # one possible (and maybe good) choice is to begin at the corner which is the nearest of the singularity
    eta0 = np.array([evalContLocCoord(elementType)[idxRmin]])
    etaS = ProjectedGradient(conf,contMesh,eta0,0.21,elementType,elCoord,pCoord)
    
    # if triangular mesh used, necessary to take into account the mapping onto quadrilateral elements
    if conf['elementShape'] == 'triangular':
        etaS = mappingTriToQuad(etaS[0])
        
    # Telles transformation
    P = 1/(3*(1+2*R)**2)*(4*R*(1-R)+4*(1-etaS**2))
    q = etaS/((1+2*R)**3)*(1-4*R**2-etaS**2)
    gamma = np.cbrt(-q+np.sqrt(np.abs(q**2+P**3)))+np.cbrt(-q-np.sqrt(np.abs(q**2+P**3)))+etaS/(1+2*R)

    a = (1-R)/(1+3*gamma**2)
    b = -(3*gamma*(1-R))/(1+3*gamma**2)
    c = (R+3*gamma**2)/(1+3*gamma**2)
    d = -b
    etaGP_trans = a*etaGP**3+b*etaGP**2+c*etaGP+d
    Jdet2D = 3*a*etaGP**2+2*b*etaGP+c
    Jdet_trans = Jdet2D[:,0]*Jdet2D[:,1]
    
     #plot gaussian points before and after trafo
        #if .05<D and D <= 1.3: # visualize GP grid for small D
            #figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
            #axA.plot(etaGP[:,0],etaGP[:,1],'rx')
            #axA.plot(etaGP_trans[:,0],etaGP_trans[:,1],'bx')
            #axA.plot(etaS[0,0],etaS[0,1],'ko')
            #pyplot.show()

    return etaGP_trans,Jdet_trans

############ REGULAR AND SINGULAR NUMERICAL INTEGRATION (GAUSS) ###############

def integrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv):
    """
    Evaluates the integration kernel functions (Green's fundamental solution and 
    its normal derivative) for the BEM element matrices.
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
    J = np.matmul(shapeFuncDeriv,elCoord)
    nxVec_unit,Jdet = calcNvecJdet(J,conf['intExt'])
 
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

def integrationKernelLossy(conf,pCoord,elCoord,weightGP,D,Telles,isSingular,shapeFunc,intFunc,shapeFuncDeriv):
    """
    Evaluates the integration kernel functions (Green's fundamental solution and 
    its normal derivative) for the BEM element matrices when losses are taken into account.
    Note: The kernel is the same for the regular and singular integration routine.
    
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  elCoord           Real space coordinates of continous nodes on current element  
    [in]  weightGP          2D gauss integration weights for chosen integration order
    [in]  D                 Dimensionless minimum distance between collocation point and nearest node on element
    [in]  Telles            Boolean in order to perform or not a Telles transformation
    [in]  isSingular        Boolean used for the determination of the computation of a singular integral
    [in]  shapeFunc         Continuous shape function evaluated at gaussian points
    [in]  intFunc           Discontinous interpolation function evaluated at gaussian points
    [in]  shapeFuncDeriv    Derivative of continuous shape function evaluated at gaussian points
    
    [out] g_el_a            Single layer potential of gaussian points on current element for acoustic part
    [out] h_el_a            Double layer potential f gaussian points on current element for acoustic part
    [out] g_el_h            Single layer potential of gaussian points on current element for thermal part
    [out] h_el_h            Double layer potential f gaussian points on current element for thermal part
    [out] g_el_v            Single layer potential of gaussian points on current element for viscous part
    [out] h_el_v            Double layer potential f gaussian points on current element for viscous part
    [out] c_el              Integral free term of gaussian points on current element
    """        
    
    GPcoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element in real space
      
    # Jacobian determinant for isoparametric mapping
    # unit normal vector in gaussian points x
    J = np.matmul(shapeFuncDeriv,elCoord)
    nxVec_unit,Jdet = calcNvecJdet(J,conf['intExt'])
 
    # Green's function (fundamental solution) G and its derivative dG
    # as well as the first derivative of the Laplace Kernel dG0 
    # w.r.t. the normal vector nx (do Rego Silva p. 10)
    rVec = GPcoord[:,0,:]-pCoord # source point - receiver point (collocation or field point)
    r = np.linalg.norm(rVec,axis=1) # |x-y|
    drdnx = np.einsum("ij,ij->i",rVec/r[:,None],nxVec_unit)
    
    ### Acoustic part
    ik_ar = 1j*conf['k_a']*r
    G_a = 1./(4.*np.pi*r)*np.exp(ik_ar)
    dG_adnx = G_a*(ik_ar-1.)/r*drdnx
    
    # Main idea : the effect of losses are local which means that the resulting matrices are sparse
    # it's not necessary to compute integrals which are equal to 0
    # For simple geometries, we first consider the effects of losses only on the element, i.e. when we have a singularity.
    # When we're outside the element where the collocation point is we consider that regarding the huge complex thermal and
    # viscous wavenumbers the integrals are equal to 0.
    
    if (D<20*conf['delta_v']) or isSingular:
        ### Thermal part
        ik_hr = 1j*conf['k_h']*r
        G_h = 1./(4.*np.pi*r)*np.exp(ik_hr)
        dG_hdnx = G_h*(ik_hr-1.)/r*drdnx
    
        ### Viscous part
        ik_vr = 1j*conf['k_v']*r
        G_v = 1./(4.*np.pi*r)*np.exp(ik_vr)
        dG_vdnx = G_v*(ik_vr-1.)/r*drdnx
        
        # element matrices
        g_el_h = G_h[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
        h_el_h = dG_hdnx[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
        g_el_v = G_v[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
        h_el_v = dG_vdnx[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
        
    else:
            g_el_h = 0.
            h_el_h = 0.
            g_el_v = 0.
            h_el_v = 0.
         
    ### for integral free term (independant of the consideration of losses)
    G0 = 1./(4.*np.pi*r)
    dG0dnx = -G0*drdnx/r
    
    # element matrices
    g_el_a = G_a[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    h_el_a = dG_adnx[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]

    # integral free term determined indirectly through quasi static case (Kaltenbacher p. 91)
    c_el = dG0dnx*Jdet*weightGP
        
    return g_el_a,h_el_a,g_el_h,h_el_h,g_el_v,h_el_v,c_el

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
    weightGP,numGP_1D,Telles,D,idxRmin = getAdaptiveGaussianPoints(elCoord,pCoord,GP_dict)
    
    # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number
    shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
    
    # element matrices and integral free term
    g_el,h_el,c_el = integrationKernel(conf,pCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv)
    
    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),-np.sum(c_el) # summation over all gaussian points

def regularIntegrationLossy(contMesh,conf,pCoord,el,isSingular,GP_dict,shapeInt_dict):
    """
    (Near-Singular and) Regular numerical integration, using adaptive gauss legendre quadrature or Telles transformation,
    and final assembly of BEM element matrices when losses are considered.
    
    [in]  contMesh          Dictionary containing the continous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  pCoord            Real space coordinates of current collocation/fieldpoint
    [in]  el                Index of current element  
    [in]  isSingular        Boolean for the consideration or not of the singularity (necessary for integralKernelLossy)
    [in]  GP_dict           Dictionary containing all local 2D coordinates and 2D integration weights
    [in]  shapeInt_dict     Dictionary containing all evaluated shape function, interpolation function and shape function derivates 
    
    [out] g_el_a            Element single layer potential for acoustic part
    [out] h_el_a            Element double layer potential for acoustic part
    [out] g_el_h            Element single layer potential for thermal part
    [out] h_el_h            Element double layer potential for thermal part
    [out] g_el_v            Element single layer potential for viscous part
    [out] h_el_v            Element double layer potential for viscous part
    [out] c_el              Element integral free term
    [out] D
    """
    
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    elementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    # get 2D polynomial transformed local coordinates, weights and total number of gaussian points (number depending on colloc source point distance)
    weightGP,numGP_1D,Telles,D,idxRmin = getAdaptiveGaussianPoints(elCoord,pCoord,GP_dict)
    
    Telles = False # Can be used in order to not consider Telles and to keep the original integration routine
    # Could be useful when losses are considered and when the geometry presents particularities (very small gaps...)
    
    if Telles:
        # Get Telles transformed points
        etaGP = GP_dict[numGP_1D]['etaGP']
        etaGP_trans, Jdet_trans = polynomTrafoGaussPoints(conf,contMesh,etaGP,D,elementType,idxRmin,pCoord,elCoord)
        # Computed shape functions, their derivatives and interpolation functions at Telles transformed points
        if conf['elementShape'] == 'quadrilateral':
            shapeFuncDeriv = get_dN(contMesh['elementType'], etaGP_trans)         
            shapeFunc = get_N(contMesh['elementType'], etaGP_trans)
            intFunc = get_Ndisc(conf,conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaGP_trans)
        else:
            # if triangular mesh used, need to use the mapping
            shapeFuncDeriv = get_dN_mappedTriToQuad(contMesh['elementType'], etaGP_trans)
            etaGP_trans = mappingQuadToTri(etaGP_trans)
            shapeFunc = get_N(contMesh['elementType'], etaGP_trans)
            intFunc = get_Ndisc(conf,conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaGP_trans)
    else:   
        # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number      
        shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
   
    # element matrices and integral free term
    g_el_a,h_el_a,g_el_h,h_el_h,g_el_v,h_el_v,c_el = integrationKernelLossy(conf,pCoord,elCoord,weightGP,D,Telles,isSingular,shapeFunc,intFunc,shapeFuncDeriv)
    
    # one more determinant if Telles is used     
    if Telles:
        g_el_a = g_el_a*Jdet_trans[:,None]
        h_el_a = h_el_a*Jdet_trans[:,None]
        g_el_h = g_el_h*Jdet_trans[:,None]
        h_el_h = h_el_h*Jdet_trans[:,None]
        g_el_v = g_el_v*Jdet_trans[:,None]
        h_el_v = h_el_v*Jdet_trans[:,None]
        c_el = c_el*Jdet_trans
    
    return np.sum(g_el_a,axis=0),np.sum(h_el_a,axis=0),np.sum(g_el_h,axis=0),np.sum(h_el_h,axis=0),np.sum(g_el_v,axis=0),np.sum(h_el_v,axis=0),-np.sum(c_el),D # summation over all gaussian points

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
            intFunc = get_Ndisc(conf,conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaTri)
                       
            g_el_Tri,h_el_Tri,c_el_Tri = integrationKernel(conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv) 

            # element matrices
            g_el += g_el_Tri*JdetTri[:,None]
            h_el += h_el_Tri*JdetTri[:,None]

            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el += c_el_Tri*JdetTri

    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),-np.sum(c_el) # summation over all gaussian points

def singularIntegrationLossy(contMesh,conf,cpCoord,el,DOF,isSingular,singGP_dict):
    """
    Weakly singular numerical integration, using a polar transformation on triangles and 
    gauss legendre quadrature, and final assembly of BEM element matrices. 
    
    [in]  contMesh          Dictionary containing the continous geometrical mesh properties
    [in]  conf              Dictionary including all model configuration parameters  
    [in]  cpCoord           Real space coordinates of current collocation point
    [in]  el                Index of current element  
    [in]  DOF               The element's degree of free which represents the singularity
    [in]  isSingular        Boolean for the consideration or not of the singularity (necessary for integralKernelLossy)
    [in]  singGP_dict       Dictionary containing the local 2D coordinates and 2D integration weights according to chosen singular integration order
    
    [out] g_el_a            Element single layer potential for acoustic part
    [out] h_el_a            Element double layer potential for acoustic part
    [out] g_el_h            Element single layer potential for thermal part
    [out] h_el_h            Element double layer potential for thermal part
    [out] g_el_v            Element single layer potential for viscous part
    [out] h_el_v            Element double layer potential for viscous part
    [out] c_el              Element integral free term
    """

    etaCP_sing = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
    if conf['elementShape'] == 'triangular':
        etaCP_sing = mappingTriToQuad(etaCP_sing) # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTriangle
      
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
      
    etaGP,weightGP,numGP_2D = singGP_dict.values() # get 2D local coordinates, weights and total number of gaussian points for fix singNumGP 
    
    # initialize
    g_el_a = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    h_el_a = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    g_el_h = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    h_el_h = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    g_el_v = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    h_el_v = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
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
            intFunc = get_Ndisc(conf,conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaTri)
            
            g_el_a_Tri,h_el_a_Tri,g_el_h_Tri,h_el_h_Tri,g_el_v_Tri,h_el_v_Tri,c_el_Tri = integrationKernelLossy(conf,cpCoord,elCoord,weightGP,0,False,isSingular,shapeFunc,intFunc,shapeFuncDeriv)

            # element matrices for acoustic, thermal and viscous part
            g_el_a += g_el_a_Tri*JdetTri[:,None]
            h_el_a += h_el_a_Tri*JdetTri[:,None]
            g_el_h += g_el_h_Tri*JdetTri[:,None]
            h_el_h += h_el_h_Tri*JdetTri[:,None]
            g_el_v += g_el_v_Tri*JdetTri[:,None]
            h_el_v += h_el_v_Tri*JdetTri[:,None]

            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el += c_el_Tri*JdetTri

    return np.sum(g_el_a,axis=0),np.sum(h_el_a,axis=0),np.sum(g_el_h,axis=0),np.sum(h_el_h,axis=0),np.sum(g_el_v,axis=0),np.sum(h_el_v,axis=0),-np.sum(c_el) # summation over all gaussian points

@njit
def singularityCheck(elindices,cp,counter):
    """
    Checks if the current collocation point is part of the current element 
    (if its node index is equal to one of the DOFs of the element) 
    so that 3D Green Function becomes singular.
    
    [in]   elindices    Discontinous node indices of the current element
    [in]   cp           Node index of current collocation point
    [in]   counter      Counter used for determination of singularity
    
    [out]  isSingular   Boolean value to determine whether singularity was found or not
    [out]  DOF          The element's degree of free which represents the singularity
    [out]  counter      Updated counter if collocation point is on element
    """
      
    isSingular = False
    DOF = 0
    
    for node in range(len(elindices)): # check if collocation point is on element (is equal to one of the DOF of element) so that 3D Green Func is singular
        if cp == elindices[node]:
            isSingular = True
            DOF = node
            counter += 1
            
    return isSingular,DOF,counter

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
        
    GP_dict = getAllGaussianPoints() # 2D local coordinates, weights and total number of gaussian points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembly G, H matrices ...") 
    G = np.memmap('./matrices/G_lossless.mymemmap', dtype='complex64', mode='w+', shape=(numCollocFieldPoints,discMesh['numNodes'])) # single layer potential
    H = np.memmap('./matrices/H_lossless.mymemmap', dtype='complex64', mode='w+', shape=(numCollocFieldPoints,discMesh['numNodes'])) # double layer potential
    c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # integral free term (one for every cp)
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints): # collocation/field point loop
        
        singularityFound = False # for each collocation point there is only one singularity -> perform singularityCheck only until sing found
        pCoord = pointsCoord[pte,:] # collocation/field point coordinates
        counter = 0 # used for the determination of singularity
        
        for el in range(discMesh['numElements']): # element loop 

            # singularity check
            # this function is performed until a singularity is found  
            if performSing and singularityFound == False: 
                isSingular,DOF,counter = singularityCheck(discMesh['elements'][el,:],pte,counter) # for field point analysis only regular integration 
                if counter == discMesh['numNodPerEl']:
                    singularityFound = True # Number of singularity per element = number of nodes per element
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

def matrixAssemblyLossy(conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing):
    """
    Assembly of the global acoustic, thermal and viscous system matrices of the collocation BEM. 
    
    [in]  conf                  Dictionary including all model configuration parameters 
    [in]  discMesh              Dictionary containing the discontinous physical mesh properties
    [in]  contMesh              Dictionary containing the continous geometrical mesh properties
    [in]  numCollocFieldPoints  Total number of collocation points (boundary solution) or fieldpoints (fieldpoint solution)
    [in]  pointsCoord           Real space coordinates of all collocation/fieldpoints
    [in]  performSing           Boolean value to determine wether singular integration is needed or not (e.g. for points exclusively in the field)

    [out] G_a                   Single layer potential for acoustic part
    [out] H_a                   Double layer potential for acoustic part
    [out] G_h                   Single layer potential for thermal part
    [out] H_h                   Double layer potential for thermal part
    [out] G_v                   Single layer potential for viscous part
    [out] H_v                   Double layer potential for viscous part
    [out] c0                    Integral free term
    
    REMARK : as G_a and H_a are fully populated and can then be memory consuming, they are instead
    written in a directory "matrices" on the hard disk. This helps to not eat up all the available RAM.
    """
        
    GP_dict = getAllGaussianPoints() # 2D local coordinates, weights and total number of gaussian points
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elementType'],GP_dict) # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    print("Start assembly G, H matrices ...") 
    G_a = np.memmap('./matrices/G_a.mymemmap', dtype='complex64', mode='w+', shape=(numCollocFieldPoints,discMesh['numNodes'])) # single layer potential for acoustic part
    H_a = np.memmap('./matrices/H_a.mymemmap', dtype='complex64', mode='w+', shape=(numCollocFieldPoints,discMesh['numNodes'])) # double layer potential for acoustic part
    G_h = dok_matrix((numCollocFieldPoints,discMesh['numNodes']), dtype=np.complex64) # single layer potential for thermal part
    H_h = dok_matrix((numCollocFieldPoints,discMesh['numNodes']), dtype=np.complex64) # double layer potential for thermal part
    G_v = dok_matrix((numCollocFieldPoints,discMesh['numNodes']), dtype=np.complex64) # single layer potential for viscous part
    H_v = dok_matrix((numCollocFieldPoints,discMesh['numNodes']), dtype=np.complex64) # double layer potential for viscous part
    c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # integral free term (one for every cp)
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints): # collocation/field point loop
        
        singularityFound = False # for each collocation point there is only one singularity -> perform singularityCheck only until sing found
        pCoord = pointsCoord[pte,:] # collocation/field point coordinates   
        counter = 0 # used for the determination of singularity
        
        for el in range(discMesh['numElements']): # element loop
                   
            # singularity check
            # this function is performed until a singularity is found  
            if performSing and singularityFound == False: 
                isSingular,DOF,counter = singularityCheck(discMesh['elements'][el,:],pte,counter) # for field point analysis only regular integration 
                if counter == discMesh['numNodPerEl']:
                    singularityFound = True # Number of singularity per element = number of nodes per element
                    del counter
            else:
                isSingular = False
             
            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                g_el_a,h_el_a,g_el_h,h_el_h,g_el_v,h_el_v,c_el = singularIntegrationLossy(contMesh,conf,pCoord,el,DOF,isSingular,GP_dict[singNumGP_1D])
                countSing += 1
                D = +1 # just to avoid a computation
            else:
                # regular Gauss integration with adaptive GP number
                g_el_a,h_el_a,g_el_h,h_el_h,g_el_v,h_el_v,c_el,D = regularIntegrationLossy(contMesh,conf,pCoord,el,isSingular,GP_dict,shapeInt_dict)
                countReg += 1
            
            # fill matrices with element vectors
            if (D<20*conf['delta_v']) or isSingular: # just fill the useful part of the lossy matrices
                G_h[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = g_el_h
                H_h[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el_h
                G_v[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = g_el_v
                H_v[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el_v
            
            del g_el_h, h_el_h, g_el_v, h_el_v
            
            # the acoustic matrices are always fully populated
            G_a[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = g_el_a
            H_a[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el_a
            
            del g_el_a, h_el_a
            
            c0[0,pte] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            
            del c_el
            
        if conf['intExt'] == -1: c0[0,pte] += 1 # complementary for exterior problems        
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(np.round(c0[0,pte],8))
        print(outputMsgC0) # output message to check singularity
    
    # convert into sparse.csc_matrix format for direct solvers (scipy.sparse.linalg.spsolve)
    G_h = sparse.csc_matrix(G_h)
    G_v = sparse.csc_matrix(G_v)
        
    print("Performed singular integrations:", countSing)   
    print("Performed regular integrations:", countReg)
    
    return G_a,H_a,G_h,H_h,G_v,H_v,c0
