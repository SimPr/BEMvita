#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 10:22:03 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from shapeIntFunc import Ni, dNi, NiDisc, dNi_MappedTri
from localCoordinates import evalDiscLocCoord

def singularityCheck(discMesh,el,cp):
    """
    check if collocation point is on element (is equal to one of the DOF of element) 
    so that 3D Green Func is singular
    """

    elindices = discMesh['elements'][el,:] # physical node ids of the current element       
    isSingular = False
    DOF = 0
    
    for node in range(discMesh['numNodPerEl']): # check if collocation point is on element (is equal to one of the DOF of element) so that 3D Green Func is singular
        if cp == elindices[node]:
            isSingular = True
            DOF = node
        
    return isSingular,DOF

def evalDecisionCriterion(nodesPerElem,coordElemNodes,coordCollocPoint):
    """
    Evaluate the center-point of the element
    Determine the distance R between the collocation point and the center of the element
    Determine the element length h via the distance of two adjacent element nodes
    Remark: This works only if the nodes are numbered clockwise or anti-clockwise
    """
    coordCenterElem = np.sum(coordElemNodes,axis=0)/nodesPerElem
    R = np.linalg.norm(coordCenterElem - coordCollocPoint)
    h = np.linalg.norm(coordElemNodes[2,:] - coordElemNodes[1,:])
    D = 2*R/h
    
    return D

def numberOfGaussPoints(D):
    """
    Decide on number of Gauss points for integration on (non-sigular)
    boundary elements based on the relative distance D to the collocation
    point
    """
    #assert D >.05, 'Warning: Relative distance is too small. Please use a finer mesh.'
    
    if D > 20.:
        ngp = 4
    elif 12.<D and D<=20.:
        ngp = 6
    elif 7.<D and D<=12.:
        ngp = 8
    elif 3.6<D and D<=7:
        ngp = 10
    elif 1.2<D and D<=3.6:
        ngp = 12
    elif .4<D and D<=1.2:
        ngp = 24
    elif D<=.4:# .05<D and 
        ngp = 36
    return ngp

def polarTrafoTri(etaCP,etaGP,numTri):
    etaCPx,etaCPy = [*etaCP]
    etaGPx,etaGPy = [*etaGP]
    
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
    etaTri = etaCPx+rho*np.cos(theta) , etaCPy+rho*np.sin(theta)

    # determinante for triangle transformation dEta1dEta2 = J dRhodTheta
    detQuadTri = rho # |dEta/dRho x dEta/dTheta|

    # determinante for backtransformation to quad. system dRhodTheta = J' dEta1dEta2
    detTriQuad = np.absolute(rhoMax/2*(thetaMax-thetaMin)/2) # |(dRho/dEta1,dTheta/dEta1)'x(dRho/dEta2,dTheta/dEta2)'|

    JdetTri = detQuadTri*detTriQuad
    
    return np.array(etaTri),JdetTri

def mappingTriQuad(gamma):
    """
    Mapping from iso triangle element into quad format, by projecting corner gamma1 = gamma2 = 0 onto side etaX = -1 
    Purpose: Perform same integration routine/ singularity treatment for quad and tri (Rego da Silva p. 23)
    """
    
    gammaX,gammaY = [*gamma]
    etaX = 2*(gammaX+gammaY)-1
    etaY = (gammaY-gammaX)/(gammaY+gammaX)
    eta = np.array([etaX,etaY])
    return eta

def mappingQuadTri(GP):
    """
    Mapping (backtranformation) from iso quad format onto iso triangle element.
    """
    GPx,GPy = [*GP]
    gammaX = 0.25*(1+GPx)*(1-GPy)
    gammaY = 0.25*(1+GPx)*(1+GPy)
    gamma = np.array([gammaX,gammaY])
    return gamma

def regularIntegration(contMesh,discMesh,conf,cpCoord,el):
    """
    regular integration routine to evaluate system matrices 
    of isentropic collocation BEM
    """
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    relDist = evalDecisionCriterion(contMesh['numNodPerEl'],elCoord,cpCoord)
    numGP = numberOfGaussPoints(relDist) # get number of gauss points depending on relative distance
    GP,w = np.polynomial.legendre.leggauss(numGP) # get gauss points and weights on standard interval -1,1

    # initialize
    g_el = np.zeros((contMesh['numNodPerEl'],1),dtype=complex)
    h_el = np.zeros((contMesh['numNodPerEl'],1),dtype=complex)
    c_el = 0.

    for m in range(numGP): # gauss point loop m
        for n in range(numGP): # gauss point loop n
            
            eta = np.array([GP[n],GP[m]])
            
            if contMesh['elTypes'][0] in ['triangle','triangle6']:
                # mapping between triangle and iso quad element
                # coordinate transformation leads to change in shape function derivate
                shapeFuncDeriv = dNi_MappedTri(contMesh['elTypes'][0], eta) # shape function derivative for jacobian (since coord transform included, orginal GP coord has to be taken)           
                eta = mappingQuadTri(eta) # overwrite eta with local quad gauss point coordinates mapped onto triangle element
            else:              
                shapeFuncDeriv = dNi(contMesh['elTypes'][0], eta)
                
            shapeFunc = Ni(contMesh['elTypes'][0], eta) # shape function  
            weight = w[n]*w[m] # integration weight
            GPcoord = np.matmul(shapeFunc.T,elCoord) # discontinous nodal coordinates of the mapped element

            # determinante (Wu p. 53)
            J = np.matmul(shapeFuncDeriv.T,elCoord)
            tvec1 = J[0, :] # tangential vector in cont nodes
            tvec2 = J[1, :]
            nvec = np.cross(tvec1,tvec2) # normal vector in cont nodes
            Jdet = np.linalg.norm(nvec)
            nvec_unit = nvec/Jdet*conf['IntExt'] # unit normal vector

            # Green's function (fundamental solution)
            r_vec = GPcoord[0]-cpCoord
            r = np.linalg.norm(r_vec)
            r_gradnGP = np.dot(r_vec/r,nvec_unit) # do Rego Silva p. 10
            G = 1/(4*np.pi)*np.exp(1j*conf['k']*r)/r
            G_gradnGP = G*(1j*conf['k']-1/r)*r_gradnGP
            
            # interpolation function 
            intFunc = NiDisc(contMesh['elTypes'][0],conf['DiscAlpha'],eta) 
            
            # element matrices
            g_el += G*intFunc*Jdet*weight
            h_el += G_gradnGP*intFunc*Jdet*weight
            
            # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
            c_el += 1/(4*np.pi*r**2)*r_gradnGP*Jdet*weight

    return g_el,h_el,c_el

def singularIntegration(contMesh,discMesh,conf,cpCoord,el,DOF):
    """
    singular integration routine to evaluate system matrices 
    of isentropic collocation BEM
    """
    etaCP_sing = evalDiscLocCoord(contMesh['elTypes'][0],conf['DiscAlpha'])[DOF,:] # isoparametric space coord of singular collocation point
    if contMesh['elTypes'][0] in ['triangle','triangle6']:
        etaCP_sing = mappingTriQuad(etaCP_sing) # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTri
        
    elindices = contMesh['elements'][el,:] # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
    relDist = evalDecisionCriterion(contMesh['numNodPerEl'],elCoord,cpCoord)
    numGP = numberOfGaussPoints(relDist) # get number of gauss points depending on relative distance
    GP,w = np.polynomial.legendre.leggauss(numGP) # get gauss points and weights on standard interval -1,1

    # initialize
    g_el = np.zeros((contMesh['numNodPerEl'],1),dtype=complex)
    h_el = np.zeros((contMesh['numNodPerEl'],1),dtype=complex)
    c_el = 0.
    numTri = 4 # number triangles on (quadrilaterial) element

    for tri in range(numTri): # triangle loop
        for m in range(numGP): # gauss point loop m
            for n in range(numGP): # gauss point loop n
            
                etaGP = np.array([GP[n],GP[m]])
                etaTri,JdetTri = polarTrafoTri(etaCP_sing,etaGP,tri) # polar transformation on triangle elements  
            
                if contMesh['elTypes'][0] in ['triangle','triangle6']:
                    # mapping between triangle and iso quad element
                    # coordinate transformation leads to change in shape function derivate
                    
                    shapeFuncDeriv = dNi_MappedTri(contMesh['elTypes'][0], etaTri) # shape function derivative for jacobian (since coord transform included, orginal GP coord has to be taken)           
                    etaTri = mappingQuadTri(etaTri) # overwrite eta with local quad gauss point coordinates mapped onto triangle element
                else:
                    shapeFuncDeriv = dNi(contMesh['elTypes'][0], etaTri)
                    
                shapeFunc = Ni(contMesh['elTypes'][0], etaTri) # shape function                     
                weight = w[n]*w[m] # integration weight
                GPcoord = np.matmul(shapeFunc.T,elCoord) # discontinous nodal coordinates of the mapped element

                # determinante (Wu p. 53)
                J = np.matmul(shapeFuncDeriv.T,elCoord)
                tvec1 = J[0, :] # tangential vector in cont nodes
                tvec2 = J[1, :]
                nvec = np.cross(tvec1,tvec2) # normal vector in cont nodes
                Jdet = np.linalg.norm(nvec)
                nvec_unit = nvec/Jdet*conf['IntExt'] # unit normal vector
                
                # Green's function (fundamental solution)
                r_vec = GPcoord-cpCoord
                r = np.linalg.norm(r_vec)
                r_gradnGP = np.dot(r_vec/r,nvec_unit) # do Rego Silva p. 10
                G = 1/(4*np.pi)*np.exp(1j*conf['k']*r)/r
                G_gradnGP = G*(1j*conf['k']-1/r)*r_gradnGP
                
                # interpolation function 
                intFunc = NiDisc(contMesh['elTypes'][0],conf['DiscAlpha'],etaTri) 

                # element matrices
                g_el += G*intFunc*Jdet*weight*JdetTri
                h_el += G_gradnGP*intFunc*Jdet*weight*JdetTri

                # integral free term determined indirectly through quasi static problem (Kaltenbacher p. 91)
                c_el -= -1/(4*np.pi*r**2)*r_gradnGP*Jdet*weight*JdetTri

    return g_el,h_el,c_el

def matrixAssembly(conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing):
        
        sk = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor
        
        ## INITIALIZE ##
        G = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # single layer potential
        H = np.zeros((numCollocFieldPoints,discMesh['numNodes']),dtype=complex) # double layer potential
        c0 = np.zeros((1,numCollocFieldPoints),dtype=float) # intialize integral free term for every cp
        #countSing = 0 # counter to check total number of regular/singular integrations
        #countReg = 0
    
        ## MATRIX ASSEMBLY ##
        for pte in range(numCollocFieldPoints): # collocation/field point loop
            for el in range(discMesh['numElements']): # element loop
            
                pCoord = pointsCoord[pte,:] # collocation/field point coordinates
                
                # singularity check
                if performSing: isSingular,DOF = singularityCheck(discMesh,el,pte) # for field point analysis only regular integration
                else: isSingular = False
                        
                # ... choose then the relevant integration technique *tbd: near singularity treatment)
                if isSingular:
                    # singular integration via polar coordinate transformation
                    g_el,h_el,c_el = singularIntegration(contMesh,discMesh,conf,pCoord,el,DOF)
                    #countSing += 1
                else:
                    # regular Gauss integration
                    g_el,h_el,c_el = regularIntegration(contMesh,discMesh,conf,pCoord,el)
                    #countReg += 1
                
                # fill matrices with element vectors
                G[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = sk*g_el.T
                H[pte,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el.T
                c0[0,pte] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
                
            if conf['IntExt'] == -1: c0[0,pte] = 1+c0[0,pte] # complementary for exterior problems
            outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte+1) + '/' + str(numCollocFieldPoints) + '): c0 =' + str(np.round(c0[0,pte],8))
            print(outputMsgC0) # output message to check singularity
            
        return G,H,c0 #,countSing,countReg
