#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
    frequency/boundary values (in config())
    testcase (l. 33)
    exportName (l. 34)
    evaluateFieldPoints/Analytic (ll. 36-37)
    config("tri"/"quad,"interior"/"exterior") (l. 41)
    fieldpoint sampling strategy  (ll. 56-58)
    domains for boundary conditions    (l. 63)
    coordinate direction for analytic/plotting (l. 66)
    disable/enable according plotting/export function (l. 172 ff.)      
    
"""

from configurationData import config, matConfig
from configurationFunctions import create3DCartesianFieldPointGrid, create3DSphericalFieldPointGrid, get3DCartesianBoundaryIndices, getUnique1DIndices
from readInput import readMesh, discMeshConversion
from kernel import regularIntegration, singularIntegration, singularityCheck
from analytic import planeWave1Dduct
from plotting import linePlotDuct, contourPlotDuct, gridPlotFPDuct, gridPlotFPSphere
from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues

import numpy as np


# PREPROCESSING #

testcase = 'sphereTriMeshLin_coarse.stl'
fieldpoints = 'sphereExtTriMesh.stl'
exportName = 'sphereTriLin_Ext'
material = 'air'
evaluateFieldPoints = True
evaluateAnalytic = False
exportResults = True
plotResults = False
considerLosses = False

## FREQUENCY INDEPENDENT CONFIGURATION DATA ##
conf = config("tri","exterior")


## READ INPUT ##

# import and check physical mesh, calc normals and tangentials
contMesh = readMesh(testcase,conf['IntExt']) # returns dic
fpMesh = readMesh(fieldpoints,conf['IntExt']) # returns dic

# convert to discontinous mesh  by mapping into parameter space
discMesh = discMeshConversion(contMesh,conf['DiscAlpha']) # returns dic

## INITIALIZE SOLUTION MATRIZES ##

# create grid of fielpoints (alternative: load FEM domain mesh)
if evaluateFieldPoints:
    #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
    #numFP, FPcoord = create3DCartesianFieldPointGrid(conf,discMesh['nodes']) # default zero plane: z
    #numFP, FPcoord = create3DSphericalFieldPointGrid(0.5,78,1,2,conf['IntExt']) # inputs: radius,numRadialPts,numTangentialPts,zeroPlane
    #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
    #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint']
    numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes']
    p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
    
# get indices for boundary conditions
veloIdx,admIdx = get3DCartesianBoundaryIndices('all','all',discMesh['nodes'])

# get unique x coord+according index for plotting/analytic validation
evalX, evalXIdx = getUnique1DIndices (0,'right',discMesh['nodes'])

# initialize solution arrays
p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
p_analytic_array = np.zeros ((len(evalX),len(conf['freqList'])),dtype=complex)

for f in range(len(conf['freqList'])): # frequency loop
    
    ## MATERIAL PROPERTIES (PARTIALLY FREQUENCY DEPENDENT) ##
    matConfig(conf,material,f,considerLosses)
    sk = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor
    
    ## INITIALIZE ##
    G = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) # single layer potential
    H = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) # double layer potential
    c0 = np.zeros((1,discMesh['numNodes']),dtype=float) # intialize integral free term for every cp
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0


    ## MATRIX ASSEMBLY ##
    for cp in range(discMesh['numNodes']): # collocation point loop
        for el in range(discMesh['numElements']): # element loop
        
            cpCoord = discMesh['nodes'][cp,:] # collocation point coordinates
            
            # singularity check
            isSingular,DOF = singularityCheck(discMesh,el,cp)
                    
            # ... choose then the relevant integration technique *tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation
                g_el,h_el,c_el = singularIntegration(contMesh,discMesh,conf,cpCoord,el,DOF)
                countSing += 1
            else:
                # regular Gauss integration
                g_el,h_el,c_el = regularIntegration(contMesh,discMesh,conf,cpCoord,el)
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
    vs[veloIdx] = conf['vBC_x0'] # column vector for velocity
    Y[0,admIdx] = conf['YBC_xMax'] # tbd: freq dependent Y| nodewise discretization | discuss diff to COMSOL/OpenBEM sol due to neg Y
    Y = np.diag(Y[0]) # diagonal matriz for admittance

    ## SOLVER ##
    
    # BEM equation: (H-GY)p = Gvs
    b = np.matmul(G,vs) # multiplication otherwise elementwise, =- works
    A = H - np.matmul(G,Y)
    p = np.linalg.solve(A,b)
    
    print("Calculation of acoustic pressure at physical nodes successful!")

    ## FIELD POINT EVALUATION ## 

    if evaluateFieldPoints:
        
        # initialize
        g = np.zeros((numFP,discMesh['numNodes']),dtype=complex) # single layer potential
        h = np.zeros((numFP,discMesh['numNodes']),dtype=complex) # double layer potential
        c0 = np.zeros((1,numFP),dtype=float) # intialize integral free term for every cp

        # matriz assembly
        for fp in range(numFP): # field point loop
            for el in range(discMesh['numElements']): # element loop
                
                # Regular Gauss integration
                g_el,h_el,c_el = regularIntegration(contMesh,discMesh,conf,FPcoord[fp,:],el)

                # fill matrices with element vectors
                g[fp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = sk*g_el.T
                h[fp,discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = h_el.T
                c0[0,fp] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            
            if conf['IntExt'] == -1: c0[0,fp] = 1+c0[0,fp] # complementary for exterior problems
            outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at field point (' + str(fp+1) + '/' + str(numFP) + '): c0 =' + str(np.round(c0[0,fp],8))
            print(outputMsgC0) # output message to check singularity
                
        # solver
        # BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
        p_fp = (np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p))/c0.T    
        p_fp_array[:,f] = p_fp[:,0]
        
        print("Calculation of acoustic pressure at field points successful!")

    ## CHECKS ##
    #row_sum = np.sum(H,axis=1) # Check for 0Hz: should be nearly 0 
    #p_abs = np.absolute(p) #Check: should be close to rho*c for Y=1/rho*c and 0 for standing wave at Y=0
    
    ## VALIDATION ##
    if evaluateAnalytic:
        p_analytic = planeWave1Dduct(conf,evalX)
        p_analytic_array[:,f] = p_analytic[:,0]
        
        print("Calculation of analytic solution successful!")

    ## SAVE RESULTS ##
    p_array[:,f] = p[:,0]  

    
# POSTPROCESSING #

if plotResults:
    # duct specific
    #linePlotDuct(conf,evalX,evalXIdx,FPcoord,p_array,p_analytic_array,p_fp_array,evaluateFieldPoints)
    #contourPlotDuct(conf,f,evalX,evalXIdx,np.linspace(0.0, 0.2, 10),p_array)
    #gridPlotFPDuct(conf,FPcoord,f,p_fp_array,discMesh['nodes'])
    # sphere specific
    gridPlotFPSphere(conf,FPcoord.T,f,p_fp_array,2,discMesh['nodes'])

# EXPORT #
if exportResults:
    #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName)
    vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName)
    #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName)

#if __name__ == "__main__": # to call from terminal with arguments  (only possible if script is built of functions)
#    import sys
#    testcase = sys.argv[1]
#    main(testcase)
