#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
    frequency/boundary values (in config())
    testcase
    exportName
    config("tri"/"quad,"interior"/"exterior")
    domains for boundary conditions
    evaluateFieldPoints, fieldpoint sampling strategy
    evaluateAnalytic, unique coordinate direction for analytic
    plotResults, unique coordinate direction for plotting, disable/enable according plotting function    
    exportResults, disable/enable according export function  
"""

from configurationData import config, matConfig
from configurationFunctions import create3DCartesianFieldPointGrid, create3DSphericalFieldPointGrid, get3DCartesianBoundaryIndices, getUnique1DIndices
from readInput import readMesh, discMeshConversion
from kernel import matrixAssembly
from analytic import planeWave1Dduct
from plotting import linePlotDuct, contourPlotDuct, gridPlotFPDuct,contour2DPlotFPDuct,contour3DPlotFPDuct, coordPlotFPSphere, valuePlotFPSphere, triSurf3DPlotFPSphere
from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues

import numpy as np


# PREPROCESSING #

testcase = 'ductQuadMeshLin.msh'
#fieldpoints = 'sphereExtTriMesh.stl'
exportName = 'duct'
material = 'air'
evaluateFieldPoints = True
evaluateAnalytic = True
exportResults = True
plotResults = True
considerLosses = False

## FREQUENCY INDEPENDENT CONFIGURATION DATA ##

conf = config("quad","interior")

## READ INPUT ##

# import and check physical mesh, calc normals and tangentials
contMesh = readMesh(testcase,conf['IntExt']) # returns dic
#fpMesh = readMesh(fieldpoints,conf['IntExt']) # returns dic

# convert to discontinous mesh by mapping into parameter space
discMesh = discMeshConversion(contMesh,conf['DiscAlpha']) # returns dic

## INITIALIZE SOLUTION MATRIZES ##
    
# get indices for boundary conditions
veloIdx,admIdx = get3DCartesianBoundaryIndices('front','end',discMesh['nodes'])

# initialize solution arrays
p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)


for f in range(len(conf['freqList'])): # frequency loop

    print("Calculation of acoustic pressure at physical nodes  "+ str(conf['freqList'][f])+" Hz started!")
    
    ## MATERIAL PROPERTIES (PARTIALLY FREQUENCY DEPENDENT) ##
    matConfig(conf,material,f,considerLosses)
    
    ## INITIALIZE  MATRIX ASSEMBLY ##
    G,H,C0 = matrixAssembly(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],True)

    ## BOUNDARY CONDITIONS ##
    
    # initialize Robin Boundary boundary condition # 
    vs = np.zeros((discMesh['numNodes'],1),dtype=float) 
    Y = np.zeros((1,discMesh['numNodes']),dtype=float)
    
    # fill in vector entries
    vs[veloIdx] = conf['vBC_x0'] # column vector for velocity
    Y[0,admIdx] = conf['YBC_xMax'] # tbd: freq dependent Y| nodewise discretization | discuss diff to COMSOL/OpenBEM sol due to neg Y
    Y = np.diag(Y[0]) # diagonal matrix for admittance

    ## SOLVER ##
    
    # BEM equation: (H-GY)p = Gvs
    H += np.diag(C0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
    b = np.matmul(G,vs) # multiplication (otherwise elementwise)
    A = H - np.matmul(G,Y)
    p = np.linalg.solve(A,b)
    
    ## SAVE RESULTS ##
    p_array[:,f] = p[:,0]
    
    ## CHECKS ##
    #row_sum = np.sum(H,axis=1) # Check for 0Hz: should be nearly 0 
    #p_abs = np.absolute(p) #Check: should be close to rho*c for Y=1/rho*c and 0 for standing wave at Y=0
    
    print("Calculation of acoustic pressure at physical nodes  "+ str(conf['freqList'][f])+" Hz successful!")
 

## FIELD POINT EVALUATION ## 

if evaluateFieldPoints: 
       
    # create grid of fielpoints (alternative: load FEM domain mesh)    
    # some manually created points
    #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
    # sampled cartesian/spherical grid
    #numFP, FPcoord = create3DCartesianFieldPointGrid(conf,discMesh['nodes']) # default zero plane: z
    #numFP, FPcoord = create3DSphericalFieldPointGrid(0.5,78,1,2,conf['IntExt']) # inputs: radius,numRadialPts,numTangentialPts,zeroPlane
    # use nodes of continous mesh or it prior calculated center nodes as field points
    #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
    numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint']
    # load extra mesh file for field points
    #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
    
    # initialize solution array
    p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
    
    for f in range(len(conf['freqList'])): # frequency loop
    
        print("Calculation of acoustic pressure at field pointst for "+ str(conf['freqList'][f])+" Hz started!")
    
        ## MATERIAL PROPERTIES (PARTIALLY FREQUENCY DEPENDENT) ##
        matConfig(conf,material,f,considerLosses)
                 
        # initialize + calculate matrix entries
        g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
                
        # solver
        # BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
        p_fp = (np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p))/c0.T 
        
        # save results
        p_fp_array[:,f] = p_fp[:,0]
        
        print("Calculation of acoustic pressure at field pointst for "+ str(conf['freqList'][f])+" Hz successful!")
else: p_fp_array = 0
   
    
## VALIDATION ##

if evaluateAnalytic:  

    # get unique coord+according index for analytic validation
    evalCoord, evalIdx = getUnique1DIndices (0,'right',discMesh['nodes']) # x coordinate
    
     # initialize solution array
    p_analytic_array = np.zeros ((len(evalCoord),len(conf['freqList'])),dtype=complex)

    for f in range(len(conf['freqList'])): # frequency loop
    
        print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
   
        ## MATERIAL PROPERTIES (PARTIALLY FREQUENCY DEPENDENT) ##
        matConfig(conf,material,f,considerLosses)
        
        p_analytic = planeWave1Dduct(conf,evalCoord)
        p_analytic_array[:,f] = p_analytic[:,0]
        
        print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
else: p_analytic_array = 0
    
# POSTPROCESSING #

if plotResults:
    
    # get unique coord+according index for plotting
    evalCoord, evalIdx = getUnique1DIndices (0,'right',discMesh['nodes']) # x coordinate
    
    # duct specific
    linePlotDuct(conf,evalCoord,evalIdx,FPcoord,p_array,p_analytic_array,p_fp_array)
    contourPlotDuct(conf,f,evalCoord,evalIdx,np.linspace(0.0, 0.2, 10),p_array)
    gridPlotFPDuct(conf,FPcoord,f,p_fp_array,discMesh['nodes'])
    contour2DPlotFPDuct(conf,FPcoord,f,p_fp_array,discMesh['nodes'])
    contour3DPlotFPDuct(conf,FPcoord,f,p_fp_array,discMesh['nodes'])
    
    # sphere specific
    #coordPlotFPSphere(conf,FPcoord.T,p_fp_array,2,discMesh['nodes'])
    #valuePlotFPSphere(conf,FPcoord.T,f,p_fp_array,2,discMesh['nodes'])
    #triSurf3DPlotFPSphere(conf,FPcoord.T,f,p_fp_array,2,discMesh['nodes'])

# EXPORT #

if exportResults:
    #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName)
    #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName)
    vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName)

#if __name__ == "__main__": # to call from terminal with arguments  (only possible if script is built of functions)
#    import sys
#    testcase = sys.argv[1]
#    main(testcase)
