#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 10:22:03 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
import scipy.io as sio
from numba import njit
from shapeIntFunc import Ni, dNi, NiDisc, dNi_MappedTri
from localCoordinates import evalContLocCoord, evalDiscLocCoord
from matplotlib import pyplot

@njit
def singularityCheck(elindices,cp):
    """
    check if collocation point is on element (is equal to one of the DOF of element) 
    so that 3D Green Func is singular
    """
      
    isSingular = False
    DOF = 0
    
    for node in range(len(elindices)): # check if collocation point is on element (is equal to one of the DOF of element) so that 3D Green Func is singular
        if cp == elindices[node]:
            isSingular = True
            DOF = node
        
    return isSingular,DOF

#@njit 
def polarTrafoTri(etaCP,etaGP,numTri):
    """
    split quad elements into 4 triangles starting from the singularity
    perform a polar transformation of the gauss point coordinates to eliminate weak singularity (1/r cancels out with jacobian rho)
    back-transform into cartsian coordinates
    calculate jacobians of transformations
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

    # determinante for triangle transformation dEta1dEta2 = J dRhodTheta
    detQuadTri = rho # |dEta/dRho x dEta/dTheta|

    # determinante for backtransformation to quad. system dRhodTheta = J' dEta1dEta2
    detTriQuad = np.absolute(rhoMax/2*(thetaMax-thetaMin)/2) # |(dRho/dEta1,dTheta/dEta1)'x(dRho/dEta2,dTheta/dEta2)'|

    JdetTri = detQuadTri*detTriQuad
    
    return etaTri,JdetTri

@njit 
def mappingTriQuad(gamma):
    """
    mapping from iso triangle element into quad format, by projecting corner gamma1 = gamma2 = 0 onto side etaX = -1 
    purpose: Perform same singularity treatment (polartrafo) for quad and tri (Rego da Silva p. 23)
    """
    gammaX = gamma[0]
    gammaY = gamma[1]
        
    etaX = (gammaY-gammaX)/(gammaY+gammaX)
    etaY = 2*(gammaX+gammaY)-1
    eta = np.array([etaX,etaY])
    return eta

#@njit 
def mappingQuadTri(GP):
    """
    mapping (backtranformation) from iso quad format onto iso triangle element
    """

    GPx = GP[:,0]
    GPy = GP[:,1]
        
    gammaX = 0.25*(1+GPx)*(1-GPy)
    gammaY = 0.25*(1+GPx)*(1+GPy)
    gamma = np.array([gammaX,gammaY])
    
    return gamma.T


#@njit 
def evalDecisionCriterion(nodesPerElem,coordElemNodes,coordCollocPoint):
    """
    evaluate the center-point of the element
    determine the distance R between the collocation point and the center of the element
    determine the element length h via the distance of two adjacent element nodes
    remark: This works only if the nodes are numbered clockwise or anti-clockwise
    """
    #coordCenterElem = np.sum(coordElemNodes,axis=0)/nodesPerElem
    R = np.linalg.norm(coordElemNodes - coordCollocPoint,axis=1)
    idxRmin = np.argmin(R)
    Rmin = R[idxRmin]
    h1 = np.linalg.norm(coordElemNodes[1,:] - coordElemNodes[0,:])
    h2 = np.linalg.norm(coordElemNodes[2,:] - coordElemNodes[1,:])
    D1,D2 = 2*Rmin/h1, 2*Rmin/h2
    
    return np.min([D1,D2]),idxRmin

@njit 
def numberOfGaussPoints(D):
    """
    To do: handling for D <.05
    decide on number of Gauss points for integration on (non-sigular)
    boundary elements based on the relative distance D to the collocation
    point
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

def polynomTrafoGaussPoints(etaGP,eltype,idxRmin,D):
    """
    Doesn't work propperly yet!
    3rd grade polynomial transformation of gauss point coordinates 
    according to Telles87 to condense GPs near singularity 
    """
    
    assert D >.05, 'Warning: Relative distance is too small. Please use a finer mesh.'
    
    if D > 3.618:
        R = 1
    elif 1.3 < D and D <= 3.618:
        R = 0.893 + 0.0832*np.log(D)
    elif .05<D and D <= 1.3:
        R = 0.85 + 0.24*np.log(D)
    
    etaS = evalContLocCoord(eltype)[idxRmin]
    
    P = 1/(3*(1+2*R)**2)*(4*R*(1-R)+4*(1-etaS**2))
    q = etaS/(1+2*R)**3*(1-4*R**2-etaS**2)
    gamma = np.cbrt(-q+np.sqrt(q**2+P**3))-np.cbrt(q+np.sqrt(q**2+P**3))+etaS/(1+2*R)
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


def getAdaptiveTransformedGaussianPoints(numNodPerEl,eltype,elCoord,cpCoord,GP_dict):
    """
    determine appropiate number of gaussian points, calculate their local coordinates and integration weights, transform the coordinates.
    """
    relDist,idxRmin = evalDecisionCriterion(numNodPerEl,elCoord,cpCoord)
    numGP_1D = numberOfGaussPoints(relDist) # get number of gauss points depending on relative distance   
    etaGP,weight,numGP_2D = GP_dict[numGP_1D].values() # get 2D local coordinates, weights and total number of gaussian points for adaptive numGP
    #etaGP_trans,Jdet_trans = polynomTrafoGaussPoints(etaGP,eltype,idxRmin,relDist) # Telles trafo doesn't work propperly 

    return weight,numGP_1D,np.ones(numGP_2D)#etaGP_trans, Jdet_trans

def getAllGaussianPoints():
    """
    calculate local coordinates and integration weights for all possible gauss integration orders
    """
    
    GP_dict = {}
    
    for numGP_1D in [4,6,8,10,12,24,36]:
        GP1D,w1D = np.polynomial.legendre.leggauss(numGP_1D) # get 1D local gauss point coordinates and weights on standard interval -1,1
        etaGP = np.array(np.meshgrid(GP1D,GP1D)).T.reshape(-1,2) # matrix of local 2D gauss point coordinates as all combination of 1D coords
        w2D = np.array(np.meshgrid(w1D,w1D)).T.reshape(-1,2) # matrix of all weight combinations
        weight = w2D[:,0]*w2D[:,1] # array of integration weights
        
        GP_dict[numGP_1D]={'etaGP':etaGP,'weight':weight,'numGP_2D':numGP_1D**2}
    
    return GP_dict

def getAllShapeIntFunctions(conf,elType,GP_dict):
    """
    calculate shape function, interpolation function and shape function derivative (jacobian)
    for all possible gauss integration orders
    """
    
    shapeInt_dict = {}
    valList = list(GP_dict.values())
    numGP_keys = list(GP_dict.keys())
    etaGPs = [valList[idx]['etaGP'] for idx in range(len(valList))]
     
    for etaGP,numGP_key in zip(etaGPs,numGP_keys):
        
        #if np.array(GP_dict[numGP_key]['etaGP'] == etaGP).all(): print("passt fuer ",numGP_key)
    
        if conf['elementType'] == 'triangular':
            # mapping of gaussian quad coordinates from singular/regularIntegration() 
            # onto triangle (according to geometry nodes) for further integration
            # shape function derivate (dNi()) and jacobian change due to coordinate transformation
            shapeFuncDeriv = dNi_MappedTri(elType, etaGP) # shape function derivative for jacobian        
            etaGP = mappingQuadTri(etaGP) # overwrite eta with local quad gauss point coordinates mapped onto triangle element
        else:              
            shapeFuncDeriv = dNi(elType, etaGP)
        #if np.array(GP_dict[numGP_key]['etaGP'] == etaGP).all(): print("passt immernoch fuer ",numGP_key)  
        # shape function
        shapeFunc = Ni(elType, etaGP)
        
        # interpolation function 
        intFunc = NiDisc(conf['elementType'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaGP) 
        
        shapeInt_dict[numGP_key]={'shapeFunc':shapeFunc,'intFunc':intFunc,'shapeFuncDeriv':shapeFuncDeriv}
        
    return shapeInt_dict
    

def integrationRoutine(wNum,conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv):
    """
    integration kernel for singular and regular integration
    """
      
    GPcoord = np.matmul(shapeFunc,elCoord) # discontinous nodal coordinates of the mapped element
    
    # determinante (Wu p. 53)
    J = np.matmul(shapeFuncDeriv,elCoord)
    tvec1 = J[:,0,:] # tangential vector in cont nodes
    tvec2 = J[:,1,:]
    nvec = np.cross(tvec1,tvec2) # normal vector in cont nodes
    Jdet = np.linalg.norm(nvec,axis=1)
    nvec_unit = nvec/Jdet[:,None]*conf['intExt'] # unit normal vector
    
    # Green's function (fundamental solution)
    r_vec = GPcoord[:,0,:]-cpCoord
    r = np.linalg.norm(r_vec,axis=1)
    r_gradnGP = np.einsum("ij,ij->i",r_vec/r[:,None],nvec_unit) # do Rego Silva p. 10
    G = 1/(4*np.pi)*np.exp(1j*wNum*r)/r
    G_gradnGP = G*(1j*wNum-1/r)*r_gradnGP
    #sio.savemat('r.mat',{'r':r})
    #sio.savemat('r_gradnGP.mat',{'r_gradnGP':r_gradnGP})
    
    # element matrices
    g_el = G[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    h_el = G_gradnGP[:,None]*intFunc[:,0,:]*Jdet[:,None]*weightGP[:,None]
    
    # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
    c_el = 1/(4*np.pi*r**2)*r_gradnGP*Jdet*weightGP
    
    
    return g_el,h_el,c_el

def DTmatrix(wNum,conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv,lossy):
    J = np.matmul(shapeFuncDeriv,elCoord)
    tvec1 = J[:,0,:] # tangential vector in cont nodes
    tvec2 = J[:,1,:]
    nvec = np.cross(tvec1,tvec2) # normal vector in cont nodes
    n = len(J) 
    #DT elements
    if lossy:
        dNde1 = shapeFuncDeriv[:,[0],:]
        dNde2 = shapeFuncDeriv[:,[1],:]
        
        dNt1 = np.zeros((n,1,3),dtype=float)
        dNt2 = np.zeros((n,1,3),dtype=float)
        
        for ii in range(n):
            A_DT = [[tvec1[ii,0],tvec1[ii,1],tvec1[ii,2]],
                    [tvec2[ii,0],tvec2[ii,1],tvec2[ii,2]],
                    [nvec[ii,0],nvec[ii,1],nvec[ii,2]]]
            A_DT_inv = np.linalg.inv(A_DT)
        
            dNt1[ii,:,:] = np.matmul([dNde1[ii,:,:]],A_DT_inv)
            dNt2[ii,:,:] = np.matmul([dNde2[ii,:,:]],A_DT_inv)
    else: 
        dNt1 = np.zeros((n,1,3),dtype=float)
        dNt2 = np.zeros((n,1,3),dtype=float)
    return dNt1,dNt2

def regularIntegration(wNum,contMesh,conf,cpCoord,el,GP_dict,shapeInt_dict,lossy):
    """
    regular integration routine to evaluate system matrices 
    of isentropic collocation BEM
    """
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    
    # get 2D polynomial transformed local coordinates, weights and total number of gaussian points (number depending on colloc source point distance)
    weightGP,numGP_1D,Jdet_GPtrafo = getAdaptiveTransformedGaussianPoints(contMesh['numNodPerEl'],contMesh['elType'],elCoord,cpCoord,GP_dict)
    
    # get shape functions, interpolation functions and shape functions derivate depending on adaptive GP number      
    shapeFunc,intFunc,shapeFuncDeriv = shapeInt_dict[numGP_1D].values()
    
    g_el_GP,h_el_GP,c_el_GP = integrationRoutine(wNum,conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv)
    dNt1,dNt2 = DTmatrix(wNum,conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv,lossy)
    #print(np.shape(g_el_GP),np.shape(tvec1))
    # element matrices
    g_el = g_el_GP*Jdet_GPtrafo[:,None]
    h_el = h_el_GP*Jdet_GPtrafo[:,None]
    

    # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
    c_el = c_el_GP*Jdet_GPtrafo
    
    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),np.sum(c_el),np.sum(dNt1,axis=0),np.sum(dNt2,axis=0)
    
    
def singularIntegration(wNum,contMesh,conf,cpCoord,el,DOF,singGP_dict,lossy):
    """
    singular integration routine to evaluate system matrices 
    of isentropic collocation BEM
    """
    etaCP_sing = evalDiscLocCoord(conf['elementType'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
    if conf['elementType'] == 'triangular':
        etaCP_sing = mappingTriQuad(etaCP_sing) # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTri
        
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
      
    etaGP,weightGP,numGP_2D = singGP_dict.values() # get 2D local coordinates, weights and total number of gaussian points for fix singNumGP 
    
    # initialize
    g_el = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    h_el = np.zeros((numGP_2D,conf['numPhysNodes']),dtype=complex)
    c_el = np.zeros((numGP_2D,),dtype=float)
    numTri = 4 # number triangles on (quadrilaterial) element

    for tri in range(numTri): # triangle loop
            
            etaTri,JdetTri = polarTrafoTri(etaCP_sing,etaGP,tri) # polar transformation on triangle elements  
        
            if conf['elementType'] == 'triangular':
                shapeFuncDeriv = dNi_MappedTri(contMesh['elType'], etaTri) # shape function derivative for jacobian        
                etaTri = mappingQuadTri(etaTri) # overwrite eta with local quad gauss point coordinates mapped onto triangle element
            else:              
                shapeFuncDeriv = dNi(contMesh['elType'], etaTri)
            
            # shape function
            shapeFunc = Ni(contMesh['elType'], etaTri)
            
            # interpolation function 
            intFunc = NiDisc(conf['elementType'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],etaTri)
                
            g_el_Tri,h_el_Tri,c_el_Tri = integrationRoutine(wNum,conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv) 
            dNt1,dNt2 = DTmatrix(wNum,conf,cpCoord,elCoord,weightGP,shapeFunc,intFunc,shapeFuncDeriv,lossy)
            # element matrices
            g_el += g_el_Tri*JdetTri[:,None]
            h_el += h_el_Tri*JdetTri[:,None]

            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el -= -c_el_Tri*JdetTri

    return np.sum(g_el,axis=0),np.sum(h_el,axis=0),np.sum(c_el),np.sum(dNt1,axis=0),np.sum(dNt2,axis=0)

def matrixAssembly(wNum,conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing,lossy):
    """
    assemble system matrices H, G of collocation BEM
    """
        
    sk = 1j*conf['rho']*conf['c']*wNum # multiplication factor
    GP_dict = getAllGaussianPoints() # 
    shapeInt_dict = getAllShapeIntFunctions(conf,contMesh['elType'],GP_dict)
    singNumGP_1D = 36 # 1D integration order for singular integration
    
    ## INITIALIZE ##
    G = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # single layer potential
    H = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # double layer potential
    c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # intialize integral free term for every cp
    DT1 = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=float) # double layer potential
    DT2 = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=float) # double layer potential
    #countSing = 0 # counter to check total number of regular/singular integrations
    #countReg = 0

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
                g_el,h_el,c_el,dNde1,dNde2= singularIntegration(wNum,contMesh,conf,pCoord,el,DOF,GP_dict[singNumGP_1D],lossy)
                #countSing += 1
            else:
                # regular Gauss integration with adaptive GP number
                g_el,h_el,c_el,dNde1,dNde2 = regularIntegration(wNum,contMesh,conf,pCoord,el,GP_dict,shapeInt_dict,lossy)
                #countReg += 1
            
            # fill matrices with element vectors
            G[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = sk*g_el
            H[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el
            c0[0,pte] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            DT1[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = dNde1
            DT2[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = dNde2
        if conf['intExt'] == -1: c0[0,pte] = 1+c0[0,pte] # complementary for exterior problems
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(np.round(c0[0,pte],8))
        print(outputMsgC0) # output message to check singularity
    
    #print("Performed singular integrations:", countSing)   
    #print("Performed regular integrations:", countReg)
    
    return G,H,c0,DT1,DT2
