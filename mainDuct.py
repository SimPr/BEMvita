#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
in configDuct() and freqDependConfig():  
    testcase
    field point/analytic sampling/plotting parameters
    domain (interior/exterior?)
    integration properties (element type, polynomial approximation order, number nodes on discontinuous element)
    list of frequencies
    values and location for boundary conditions
    material properties
    error norm
in main():
    plotMesh (True/False?)
    evaluateFieldPoints (True/False?), fieldpoint mesh file , disable/enable according fieldpoint sampling strategy
    exportResults (True/False?), saveResults (True/False?), export name, disable/enable according export/save function
    evaluateAnalytic (True/False?), disable/enable according analytic function
    plotResults (True/False?), disable/enable according plotting function
    evaluate/plot error (True/False?)
    adapt export working directory
"""

def BEM3D():
   
##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    integrateSingular = True
    evaluateFieldPoints, fpGeometry = True, 'ductIntTriMesh_yPlane.stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = False, False, 'ductIntTriMesh_yPlane'
    evaluateAnalytic = True
    evaluateError, plotError = True, True
    plotMesh = True
    plotResults = True
  
    # main routine package / function imports
    from configFunctions import freqDependConfig, materialProps, configDuct, configFMM
    from auxiliaryFunctions import getTaggedBoundaryIndices, getCartesianBoundaryIndices, getUnique1DIndices
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    
    import numpy as np
    import os
    
    # create target directory if non existent
    if not os.path.exists("out"):
        os.mkdir("out")
        print("The sub-directory ./out is now created.")
    else:    
        print("The sub-directory ./out already exists.")
  
    # load frequency independend model configurations and material properties
    conf = configDuct()
    materialProps(conf)
    
    # import and check physical mesh, calc normals
    contMesh = readMesh(conf['testcase'],conf['intExt'])

    # convert to discontinuous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
    
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes']) # depending on useCoordOrTagBC in configDuct() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
    
    # get 1D coords and node Ids in direction evalCoord, which are unique in plane evalLocation (required for field point/analytic/plotting/error)
    evalCoords,evalIdx,numAnPts = getUnique1DIndices (conf['evalCoord'],conf['evalLocation'],discMesh['nodes']) 

##### PROCESSING: BOUNDARY SOLUTION ###########################################

    # initialize solution array
    p_array = np.zeros((discMesh['numNodes'], len(conf['freqList'])), dtype=complex)

    # 0: no FMM
    # 1: FMM
    # 2: compare FMM to normal BEM
    # 3: compare FMM to normal BEM inside every iteration (useful for debugging)
    fmm = 3

    if fmm in [2, 3]:
        p_array_fmm = p_array.copy()
    else:
        p_array_fmm = None

    if fmm in [0, 2]:
        for f in range(len(conf['freqList'])): # frequency loop
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")

            # load frequency dependend material and model properties
            freqDependConfig(conf,f)

            # initialize Robin boundary condition and fill in vector entries
            vs = np.zeros((discMesh['numNodes'],1),dtype=float)
            Y = np.zeros((1,discMesh['numNodes']),dtype=float)
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            Y[0,admIdx] = conf['YBC']
            Y = np.diag(Y[0]) # diagonal matrix for admittance

            # initialize, calculate and assemble global system matrices
            G,H,c0 = matrixAssembly(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)
            G = conf['sk']*G
            H += np.diag(c0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)

            # solve BEM equation: (H-GY)p = Gvs
            b = np.matmul(G,vs) # multiplication (otherwise elementwise)
            A = H - np.matmul(G,Y)

            p = np.linalg.solve(A,b)

            # save results
            p_array[:,f] = p[:,0]

            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!")

            # checks
            #row_sum = np.sum(H,axis=1) # should be nearly 0 for f=0Hz
            #p_abs = np.absolute(p) # should be close to rho*c for Y=1/rho*c and 0 for standing wave at Y=0

    def reportFmmError(index):
        if index is None:
            index = slice(None)
        rfmm = np.real(p_array_fmm[:, index])
        rbem = np.real(p_array[:, index])
        ifmm = np.imag(p_array_fmm[:, index])
        ibem = np.imag(p_array[:, index])

        ra = np.abs(rfmm - rbem)
        rr = np.abs(ra / rbem)

        ia = np.abs(ifmm - ibem)
        ir = np.abs(ia / ibem)

        print("Difference between conventional BEM and FMBEM:")
        print("Maximum Absolute Real Error: " + str(np.max(ra)))
        print("Average Absolute Real Error: " + str(np.average(ra)))
        print("Maximum Relative Real Error: " + str(np.max(rr)))
        print("Average Relative Real Error: " + str(np.average(rr)))
        print("Maximum Absolute Imaginary Error: " + str(np.max(ia)))
        print("Average Absolute Imaginary Error: " + str(np.average(ia)))
        print("Maximum Relative Imaginary Error: " + str(np.max(ir)))
        print("Average Relative Imaginary Error: " + str(np.average(ir)))

    if fmm in [1, 2, 3]:
        confFMM = configFMM()

        fullConf = {
            "conf": conf,
            "confFMM": confFMM,
        }

        from fmm.profiler import Profiler
        Profiler.init(fullConf)

        from fmm.numbaHelper import compileNonFmmSpecificFunctions
        compileNonFmmSpecificFunctions()

        from fmm.octree import Octree, OctreeParams

        freqDependConfig(conf, 0)
        octree = Profiler.run(lambda: Octree(conf, contMesh, discMesh, veloIdx, admIdx, lossy=False,
                                             params=OctreeParams(minLevel=confFMM["minLevel"],
                                                                 maxLevel=confFMM["maxLevel"],
                                                                 expansionOrder=confFMM["expansionOrder"],
                                                                 maxElementsPerCell=confFMM["maxElementsPerCell"],
                                                                 c0=confFMM["c0"]))
                              , sort='tottime', filename='octreeFMM.prof')
        for f in range(len(conf['freqList'])):  # frequency loop
            print("Calculation of acoustic pressure at physical nodes for " + str(conf['freqList'][f]) + " Hz started!")
            freqDependConfig(conf, f)

            if fmm == 3:
                # initialize Robin boundary condition and fill in vector entries
                vs = np.zeros((discMesh['numNodes'], 1), dtype=float)
                Y = np.zeros((1, discMesh['numNodes']), dtype=float)
                vs[veloIdx, 0] = conf['vBC']  # column vector for velocity
                Y[0, admIdx] = conf['YBC']
                Y = np.diag(Y[0])  # diagonal matrix for admittance

                # initialize, calculate and assemble global system matrices
                G, H, c0 = Profiler.run(lambda: matrixAssembly(conf, discMesh, contMesh, discMesh['numNodes'], discMesh['nodes'], integrateSingular), sort='tottime', filename='matrices.prof')
                Gsk = conf['sk'] * G
                H += np.diag(
                    c0[0])  # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)

                # solve BEM equation: (H-GY)p = Gvs
                b = np.matmul(Gsk, vs)
                A = H - np.matmul(Gsk, Y)

                # save results
                p_array[:, f] = Profiler.run(lambda: np.linalg.solve(A, b)[:, 0], sort='tottime', filename='solve.prof')

                octree._A = A
                octree._rhs = b

            Profiler.run(octree.setup, sort='tottime', filename='setupFMM.prof')
            Profiler.run(octree.solve, sort='tottime', filename='solveFMM.prof')
            if fmm == 3:
                p_array_fmm[:, f] = octree.x
                reportFmmError(f)
            elif fmm == 2:
                p_array_fmm[:, f] = octree.x
            else:
                p_array[:, f] = octree.x
            print("Calculation of acoustic pressure at physical nodes for " + str(
                conf['freqList'][f]) + " Hz successful!")

    if fmm == 2:
        reportFmmError(None)
        p_array = p_array_fmm

    if fmm in [2, 3]:
        exit()

##### PROCESSING: FIELD POINT EVALUATION ###################################### 
       
    if evaluateFieldPoints:
        
        from auxiliaryFunctions import shiftIntoSameOrigin, createCartesianFieldPointGrid, createCartesianFieldPointLine
           
        # create or load field points
         
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled cartesian field point line/grid
        #numFP, FPcoord = createCartesianFieldPointLine(conf,evalCoords,conf['evalCoord'],discMesh['nodes']) # same 1D coords as analytical, remaining dimensions middle position
        #numFP, FPcoord = createCartesianFieldPointGrid(conf,discMesh['nodes']) # default zero plane: z
        
        # use nodes of continuous mesh or it prior calculated center nodes as field points
        #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continuous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint'] # use continuous element center points as fieldpoints to visualize boundary solution
        
        # load extra mesh file for field points
        fpMesh = readMesh(fpGeometry,conf['intExt'])
        fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        
        # initialize solution array
        p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
        
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
                     
            # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
            g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
            g = conf['sk']*g
            
            # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
            p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_array[:,f][:,None])
            if np.all(np.abs(c0) > 1e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                p_fp = p_fp/c0.T 
            else: print("Due to some points in complementary domain no division by c0!")
            
            # save results
            try: p_fp_array[:,f] = p_fp[:,0]
            except IndexError: p_fp_array[:,f] = p_fp
            
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
    
    else: p_fp_array, FPcoord = 0,0 # define solution array anyways to avoid errors in plotting calls        

##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    if evaluateAnalytic:
        
        from analytic import planeWave1Dduct
    
        # initialize solution array
        p_analytic_array = np.zeros ((numAnPts,len(conf['freqList'])),dtype=complex)
    
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            
            # calculate analytic acoustic sound pressure
            p_analytic = planeWave1Dduct(conf,evalCoords)
            
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0]
            except IndexError: p_analytic_array[:,f] = p_analytic
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        
        from errorMeasures import discreteErrorNorm
        from plotting import errorFreqPlot
        
        #eps, epsRel = discreteErrorNorm(p_analytic_array,p_fp_array,conf['errorNorm'])
        eps, epsRel = discreteErrorNorm(p_analytic_array,p_array[evalIdx,:],conf['errorNorm'])
        
        print("Absolute and relative L"+str(conf['errorNorm'])+"-error for the acoustic pressure at "+str(conf['freqList'])+" Hz wrt magnitude: "+ str(eps)+" Pa, "+str(epsRel)+" %") 
            
        if plotError: errorFreqPlot(conf['freqList'],eps,epsRel)   
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
        
        from plotting import contMeshPlot, discMeshPlot
    
        contMeshPlot(contMesh,conf['elementShape'],True,True,True,-45,0.15) # inputs: ...,nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,True,False,-45,0.2) # inputs:...,nodeNumOn,discNodeNumOn,NormOn,TangOn
        
        
    if plotResults:
        
        from plotting import coord2DPlot,coord3DPlot,contMeshPlot
        from plotting import line2DPlotFP,linePlotDuct,multiFreq1DAbsPlot,multiFreq1DPlot,contourPlotDuct
        from plotting import gridPlotFPDuct,triSurf3DPlotFP,contour2DPlotFPDuct,contour3DPlotFPDuct
 
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        # plotting calls
        # coordinate visualization
        coord2DPlot(FPcoord.T,conf['constCoord'])
        coord3DPlot(FPcoord)
        contMeshPlot(fpMesh,"triangular",False,False,False,-45,0.2) 
        # line results    
        #line2DPlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'])
        #linePlotDuct(conf,evalCoords,evalIdx,FPcoord,p_array,p_analytic_array,p_fp_array)
        #linePlotDuct(conf,evalCoords,evalIdx,FPcoord,0,p_analytic_array,p_fp_array)
        linePlotDuct(conf,evalCoords,evalIdx,0,p_array,p_analytic_array,0)
        #multiFreq1DPlot(conf['freqList'],FPcoord[:,0],evalCoords,"x","[m]",p_array[evalIdx,:],p_analytic_array,p_fp_array,"acoustic pressure","[Pa]")
        multiFreq1DPlot(conf['freqList'],FPcoord[:,0],evalCoords,"x","[m]",p_array[evalIdx,:],p_analytic_array,p_fp_array,"Acoustic pressure","[Pa]")
        contourPlotDuct(conf,f,evalCoords,evalIdx,20,p_array,discMesh['nodes'])
        # grid results
        #gridPlotFPDuct(conf,FPcoord,f,p_fp_array)
        triSurf3DPlotFP(conf['freqList'][f],FPcoord.T,p_fp_array[:,f],"acoustic pressure","[Pa]",conf['constCoord'],-45)
        #contour2DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour3DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        
##### POSTPROCESSING: EXPORT ##################################################
      
    if saveResults:    
        
        from scipy.io import savemat
          
        #wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
 
        #np.save("./out/"+exportName+".npy", wd_dict)
        savemat ("./out/"+exportName+".mat",wd_dict)
        
        print("Saving work space variables to ./out successfull!") 
    
    if exportResults:
        
        from vtkExport import vtkExport_discNodesNodalCoord, vtkExport_ContNodesBoundaryValues, vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
 
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continuous nodes of testcase geometry
        vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continuous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        #vtkExport_CellBoundaryValues(contMesh,p_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continuous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinuous geometry
        vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        vtkExport_discNodesNodalCoord(discMesh,conf) # export normals and tangentials in discontinuous nodes as vector quantities  
        
        print("Export of .vtk files to ./out successfull!") 
            
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    #import cProfile
    BEM3D()
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
