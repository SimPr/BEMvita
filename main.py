#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

from configurationData import config, matConfig, confFieldPoints
from readInput import readMesh, discMesh, evalLocCoord
from kernel import regularIntegration, singularIntegration, singularityCheck
from analytic import planeWave1Dduct
from plotResults import linePlot, contourPlot, gridPlotFP

import numpy as np


# PREPROCESSING #

testcase = 'ductQuadMesh.msh' #'LossyDuctLin.nas'
material = 'air'
evaluateFieldPoints = False
evaluateAnalytic = True
considerLosses = False

## FREQUENCY INDEPENDENT CONFIGURATION DATA ##
conf = config()


## READ INPUT ##

# import and check physical mesh, calc normals and tangentials ###
contMesh = readMesh(testcase,conf['IntExt']) # returns dic

# map to parameter space, convert to discontinous mesh ###
eta = evalLocCoord(conf['DiscAlpha'],conf['DiscElementOrder']) # isoparametric space coord for 4-node quadrangle
discMesh = discMesh(contMesh,eta) # returns dic

## INITIALIZE SOLUTION MATRIZES ##

# get model dimension by minimal/maximal coord of model boundary
bounds = [[discMesh['nodes'][:,i].min(),discMesh['nodes'][:,i].max()] for i in range(3)]
xMinMax,yMinMax,zMinMax = [*bounds]

# create grid of fielpoints
if evaluateFieldPoints:
    confFieldPoints(conf,xMinMax,yMinMax,zMinMax)
    p_fp_array = np.zeros((conf['numFP'],len(conf['freqList'])),dtype=complex)
    
# get boundary indices and unique x coord+according index (for BC/plotting/validation)
fBid = np.where(np.absolute(discMesh['nodes'][:,0]- xMinMax[0])<10**(-8))[0] # Node indices front of duct
eBid = np.where(np.absolute(discMesh['nodes'][:,0]- xMinMax[1])<10**(-8))[0] # Node indices end side of duct
rBid = np.where(np.absolute(discMesh['nodes'][:,1]- yMinMax[0])<10**(-8))[0] # Node indices left side of duct
lBid = np.where(np.absolute(discMesh['nodes'][:,1]- yMinMax[1])<10**(-8))[0] # Node indices right side of duct
bBid = np.where(np.absolute(discMesh['nodes'][:,2]- zMinMax[0])<10**(-8))[0] # Node indices bottom side of duct
tBid = np.where(np.absolute(discMesh['nodes'][:,2]- zMinMax[1])<10**(-8))[0] # Node indices top side of duct
evalx,tmpIdx = np.unique(np.round(discMesh['nodes'][rBid,0],6),return_index=True)
evalIdx = rBid[tmpIdx]
p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
p_analytic_array = np.zeros ((len(evalx),len(conf['freqList'])),dtype=complex)


for f in range(len(conf['freqList'])):
    
    ## MATERIAL PROPERTIES (PARTIALLY FREQUENCY DEPENDENT) ##
    matConfig(conf,material,f,considerLosses)
    
    ## INITIALIZE ##
    G = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) # single layer potential
    H = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) # double layer potential
    c0 = np.zeros((1,discMesh['numNodes']),dtype=float) # intialize integral free term for every cp
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0
    sk = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor

    ## MATRIX ASSEMBLY ##
    for cp in range(discMesh['numNodes']): # collocation point loop
        for el in range(discMesh['numElements']): # element loop
            
            # singularity check
            isSingular,DOF = singularityCheck(contMesh,el,cp)
                    
            # ... choose then the relevant integration technique *tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation
                g_el,h_el,c_el = singularIntegration(contMesh,discMesh,conf,cp,el,DOF,eta)
                countSing += 1
            else:
                # regular Gauss integration
                g_el,h_el,c_el = regularIntegration(contMesh,discMesh,conf,cp,el)
                countReg += 1
            
            # fill matrices with element vectors
            G[cp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = sk*g_el.T
            H[cp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el.T
            c0[0,cp] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            
        if conf['IntExt'] == -1: c0[0,cp] = 1+c0[0,cp] # complementary for exterior problems
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation point (' + str(cp+1) + '/' + str(discMesh['numNodes']) + '): c0 =' + str(np.round(c0[0,cp],8))
        print(outputMsgC0) # output message to check singularity
 
    H += np.diag(c0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)

    ## BOUNDARY CONDITIONS ##
    
    # initialize Robin Boundary boundary condition # 
    vs = np.zeros((discMesh['numNodes'],1),dtype=float) 
    Y = np.zeros((1,discMesh['numNodes']),dtype=float)
    
    # fill in vector entries
    vs[fBid] = conf['vBC_x0'] # column vector for velocity
    Y[0,eBid] = conf['YBC_xMax'] # alternative: np.concatenate((rBid,lBid,fBid,eBid,bBid,tBid)) tbd: freq dependent Y|nodewise discretization|discuss diff to COMSOL/OpenBEM sol due to neg Y
    Y = np.diag(Y[0]) # diagonal matriz for admittance

    ## SOLVER ##
    
    # BEM equation: (H-GY)p=Gvs
    b = np.matmul(G,vs) # multiplication otherwise elementwise, =- works
    A = H - np.matmul(G,Y)
    p = np.linalg.solve(A, b)

    ## FIELD POINT EVALUATION ## 

    if evaluateFieldPoints:
        
        # initialize
        g = np.zeros((conf['numFP'],discMesh['numNodes']),dtype=complex) # single layer potential
        h = np.zeros((conf['numFP'],discMesh['numNodes']),dtype=complex) # double layer potential

        # matriz assembly
        for fp in range(conf['numFP']): # field point loop
            for el in range(discMesh['numElements']): # element loop
                # Regular Gauss integration
                g_el,h_el,__ = regularIntegration(contMesh,discMesh,conf,conf['FPcoord'][fp,:],el)

                # fill matrices with element vectors
                g[fp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = sk*g_el.T
                h[fp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el.T
                
        # solver
        # BEM FP equation: p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
        p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p)    
        p_fp_array[:,f] = p_fp[:,0]


    ## CHECKS ##
    #row_sum = np.sum(H,axis=1) # Check for 0Hz: should be nearly 0 
    #p_abs = np.absolute(p) #Check: should be close to rho*c for Y=1/rho*c and 0 for standing wave at Y=0
    
    ## VALIDATION ##
    if evaluateAnalytic:
        p_analytic = planeWave1Dduct(conf,evalx)
        p_analytic_array[:,f] = p_analytic[:,0]

    ## SAVE RESULTS ##
    p_array[:,f] = p[:,0]  

    
# POSTPROCESSING #

linePlot(conf,evalx,evalIdx,p_array,p_analytic_array)
contourPlot(conf,f,evalx,evalIdx,np.linspace(0.0, 0.2, 10),p_array)
gridPlotFP(conf,f,p_fp_array,xMinMax,yMinMax,zMinMax)

#if __name__ == "__main__": # to call from terminal with arguments  (only possible if script is built of functions)
#    import sys
#    testcase = sys.argv[1]
#    main(testcase)

