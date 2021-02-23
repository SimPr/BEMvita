#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
    testcase, element type, domain
    plotMesh (True/False?)
    frequency/values for boundary conditions (in config())
    material
    location or tag name for boundary conditions, disable/enable according BC Idx function
    evaluateFieldPoints (True/False?), fieldpoint mesh file , disable/enable according fieldpoint sampling strategy
    exportResults (True/False?), export name, disable/enable according export function
    evaluateAnalytic (True/False?), unique coordinate direction for evaluation, disable/enable according analytic function
    plotResults (True/False?), unique coordinate direction for plotting, disable/enable according plotting function, constant plane in plot mesh    
"""
def BEM3D():
    
    from configurationData import config, matConfig
    from auxiliaryFunctions import createCartesianFieldPointGrid, createCartesianFieldPointLine, createSphericalFieldPointLine, getTaggedBoundaryIndices, getCartesianBoundaryIndices, getUnique1DIndices, samplePolarCoords
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    from analytic import planeWave1Dduct,pulsatingSphereRadiation
    from plotting import errorPlot, contMeshPlot, discMeshPlot, contMeshPlotDuct, discMeshPlotDuct, linePlotDuct, contourPlotDuct, gridPlotFPDuct,contour2DPlotFPDuct,contour3DPlotFPDuct, coordPlotFP, valuePlotFP, triSurf3DPlotFP
    from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry
    from errorMeasures import boundaryError
    
    import numpy as np
    
    # PREPROCESSING #
    
    # main options
    testcase = 'sphereTriMeshLin_coarse.stl'
    eltype =  'triLin' # element type triLin or quadLin
    domain = 'exterior' # calculation of interior or exterior problem
    plotMesh = True
    material = 'air'
    locationVeloBC, locationAdmBC = 'all', 'none' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    evaluateFieldPoints, fpGeometry = True, '....stl' # geometry not needed for manual sampling of FPs
    exportResults, exportName = False, '...'
    evaluateAnalytic = True
    anaCoord, anaLocation,   = 0, 'yMax' # coordinate direction and unique position for analytic evaluation
    evaluateError, plotError = True, False
    plotResults, plotCoord, plotLocation, constPlane = True, 0, 'yMax', 2
    radius = 0.5 # radius of sphere model (not needed for duct)
    maxRadius, numRadialPts, numTangentialPts = 20*radius, 40, 1 # properties for spherical FP sampling  
    
    # load frequency independend configuration data
    conf = config(eltype,domain)
    
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(testcase,conf['IntExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf['DiscAlpha']) # returns dic
    
    if plotMesh:
    
        contMeshPlot(contMesh,eltype,True,True,True,70,0.05) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,eltype,False,False,True,70,0.05) # inputs:...,nodeNumOn,discNodeNumOn,NormOn
        #contMeshPlotDuct(contMesh,eltype,True,False,True,0.07) # inputs: nodeNumOn,centerPteNumOn,NormOn
        #discMeshPlotDuct(contMesh,discMesh,eltype,True,False,True,0.12) # inputs:...,nodeNumOn,discNodeNumOn,NormOn
     
    # get indices for boundary conditions
    veloIdx,admIdx = getCartesianBoundaryIndices(locationVeloBC,locationAdmBC,discMesh['nodes'])
    #veloIdx,admIdx = getTaggedBoundaryIndices(tagNameVeloBC,tagNameAdmBC,discMesh)
    
    # initialize solution array
    p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
    
    # PROCESSING #
    
    for f in range(len(conf['freqList'])): # frequency loop
    
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
        # load material data (partially frequency dependend)
        matConfig(conf,material,f)
        
        # initialize, calculate and assemble global system matrices
        G,H,C0 = matrixAssembly(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],True)
        H += np.diag(C0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
        
        # initialize Robin boundary condition 
        vs = np.zeros((discMesh['numNodes'],1),dtype=float) 
        Y = np.zeros((1,discMesh['numNodes']),dtype=float)
        
        # fill in vector entries
        vs[veloIdx,0] = conf['vBC'] # column vector for velocity
        Y[0,admIdx] = conf['YBC'] 
        Y = np.diag(Y[0]) # diagonal matrix for admittance
        
        # solve BEM equation: (H-GY)p = Gvs
        b = np.matmul(G,vs) # multiplication (otherwise elementwise)
        A = H - np.matmul(G,Y)
        p = np.linalg.solve(A,b)
        
        # save results
        p_array[:,f] = p[:,0]
        
        # checks (duct specific)
        #row_sum = np.sum(H,axis=1) # should be nearly 0 for 0Hz
        #p_abs = np.absolute(p) # should be close to rho*c for Y=1/rho*c and 0 for standing wave at Y=0
        
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!")
       
        
    # ANALYTIC VALIDATION #
    
    if evaluateAnalytic:  
    
        # get unique coordinate and according index for analytic validation
        #evalCoord,evalIdx,numAnPts = getUnique1DIndices (anaCoord,anaLocation,discMesh['nodes'])
        theta,radii,numAnPts = samplePolarCoords(radius,maxRadius,numRadialPts,1,conf['IntExt'])
        
         # initialize solution array
        p_analytic_array = np.zeros ((numAnPts,len(conf['freqList'])),dtype=complex)
    
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load material data (partially frequency dependend)
            matConfig(conf,material,f)
            
            # calculate analytic acoustic sound pressure
            #p_analytic = planeWave1Dduct(conf,evalCoord)
            p_analytic = pulsatingSphereRadiation(conf,theta,radii,numAnPts,4)
            
            # save results
            p_analytic_array[:,f] = p_analytic[:,0]
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls
    
    # FIELD POINT EVALUATION # 
    
    if evaluateFieldPoints: 
           
        # create grid of fielpoints
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled cartesian/spherical grid
        #numFP, FPcoord = createCartesianFieldPointLine(evalCoord,anaCoord,discMesh['nodes'])
        #numFP, FPcoord = createCartesianFieldPointGrid(conf,discMesh['nodes']) # default zero plane: z
        numFP, FPcoord = createSphericalFieldPointLine(radius,maxRadius,numRadialPts,numTangentialPts,constPlane,conf['IntExt']) # inputs: sphereRadius,maxRadius,numRadialPts,numTangentialPts,constPlane
        
        # use nodes of continous mesh or it prior calculated center nodes as field points
        #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint']
        
        # load extra mesh file for field points
        #fpMesh = readMesh(fpGeometry,conf['IntExt'])
        #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        
        # initialize solution array
        p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
        
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load material data (partially frequency dependend)
            matConfig(conf,material,f)
                     
            # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
            g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
                    
            # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
            p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_array[:,f][:,None])
            if np.all(np.abs(c0) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                p_fp = p_fp/c0.T 
            else: print("Due to some points in complementary domain no division by c0!")
            
            # save results
            p_fp_array[:,f] = p_fp[:,0]
            
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
    
    else: p_fp_array, FPcoord = 0,0 # define solution array anyways to avoid errors in plotting calls
    
    if evaluateError:
        eps, epsRel = boundaryError(p_analytic_array,p_fp_array,2) #p_array[evalIdx,:]
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        if plotError: errorPlot(conf['freqList'],eps,epsRel)
    
        
    # POSTPROCESSING #
    
    if plotResults:
    
        # swap sign of real part to equal COMSOL solution
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
            
        # plotting calls (duct specific)
        if evaluateAnalytic==False:
            # get unique coordinate and according index for analytic validation
            evalCoord,evalIdx,numAnPts = getUnique1DIndices (anaCoord,anaLocation,discMesh['nodes'])
        #linePlotDuct(conf,evalCoord,evalIdx,FPcoord,p_array,p_analytic_array,p_fp_array)
        #contourPlotDuct(conf,f,evalCoord,evalIdx,20,p_array,discMesh['nodes'])
        #gridPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour2DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour3DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        
        # plotting calls (works for sphere and duct)    
        coordPlotFP(conf,FPcoord.T,constPlane)
        valuePlotFP(conf,FPcoord[:numRadialPts,:].T,f,p_fp_array[:numRadialPts,:],p_analytic_array,constPlane)
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.imag,constPlane,-45)
    
    # EXPORT #
    
    if exportResults:
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_discGeometry(discMesh,contMesh['elTypes'][0]) # export coordinates of discontinous geometry
        vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions
        
        
    return eps,epsRel,contMesh,discMesh,G,H,Y,vs,p_array,p_fp_array,p_analytic_array
        

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    import cProfile
    #testcase = sys.argv[1]
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats2')    
    BEM3D()