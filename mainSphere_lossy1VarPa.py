#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Simone Preuss <simone.preuss@tum.de>
"""

#@profile
def BEM3D():
    """
    Assemble the viscothermal fully condensed BEM, solve for the acoustic pressure
    evaluate the error comparing to analytical models and visualize the results.

    """
       
##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    addIncidentPressure = False
    avoidDenseInversion = True
    calcLosslessPressure = False
    safeMatrices = False
    safeResults = False
        
    integrateSingular = True    
    evaluateFieldPoints, fpGeometry = False, "sphereExtTriMesh.stl" # optionally use additional mesh file as field points
    exportResults, exportName = False, "testSphere"
    evaluateAnalytic = True
    evaluateError, plotError = True, False
    plotMesh = False
    plotResults = True
  
    # main routine package / function imports
    from configFunctions import freqDependConfig, viscothermalFreqDependConfig, materialProps, viscothermalMaterialProps, configSphere, configFMM
    from auxiliaryFunctions import getTaggedBoundaryIndices, getCartesianBoundaryIndices, evalProcessTimeAndPeakMemory
    from readInput import readMesh, discMeshConversion, addTangentialsToDiscMesh
    from kernel import matrixAssembly, assembleViscothermalMatrices, tangentialDerivativeMatrices, assembleViscothermalSystem1VarPa, solveSystem, reconstructUnknowns
    from localCoordinates import separateNodalCoordinates
    
    import numpy as np
    from scipy.sparse import lil_matrix, save_npz, load_npz
    import sys
    import os
    
    # create target directory if non existent
    if not os.path.exists("out"):
        os.mkdir("out")
        print("The sub-directory ./out is now created.")
    else:    
        print("The sub-directory ./out already exists.")
  
    # load frequency independend model configurations and material properties
    conf = configSphere()
    materialProps(conf)
    viscothermalMaterialProps(conf)
    
    # import and check physical mesh, calc normals
    contMesh = readMesh(conf["testcase"],conf["intExt"])
    
    # convert to discontinuous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
    addTangentialsToDiscMesh(conf,contMesh,discMesh)   
   
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf["locationVeloBC"],conf["locationAdmBC"],discMesh["nodes"]) # depending on useCoordOrTagBC in configSphere() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf["tagNameVeloBC"],conf["tagNameAdmBC"],discMesh)
    
##### PROCESSING: BOUNDARY SOLUTION ###########################################

    ## testcase specific excitation ##
    vb_n = lil_matrix((discMesh["numNodes"],1),dtype=float)
    vb_t1 = lil_matrix((discMesh["numNodes"],1),dtype=float)
    vb_t2 = lil_matrix((discMesh["numNodes"],1),dtype=float)
    # excitation of in z-axis oscillating sphere
    __,__,nz,__,__,t1z,__,__,t2z = separateNodalCoordinates(discMesh)        
    vb_n[veloIdx] = nz[veloIdx]*conf["vBC"]
    vb_t1[veloIdx] = t1z[veloIdx]*conf["vBC"]
    vb_t2[veloIdx] = t2z[veloIdx]*conf["vBC"]
    if addIncidentPressure:
        p_inc = lil_matrix((discMesh["numNodes"],1),dtype=complex)
        p_inc[:,0] = np.arange(1,discMesh["numNodes"]+1)
        p_inc = p_inc.tocsc()
    else: p_inc = 0
    vb_n,vb_t1,vb_t2 = vb_n.tocsc(),vb_t1.tocsc(),vb_t2.tocsc()        
    del __,nz,t1z,t2z
    ## testcase specific excitation ##
    
    # initialize solution array
    p_a_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)

    if evaluateFieldPoints:
        dp_a_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    else:
        dp_a_array = None

    if calcLosslessPressure:
        p_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    else:
        p_array = None

    confFMM = configFMM()
    fullConf = {
        "conf": conf,
        "confFMM": confFMM,
    }

    fmm = confFMM['mode']

    if fmm in [2, 3]:
        p_a_array_fmm = p_a_array.copy()
    else:
        p_a_array_fmm = None

    if fmm in [0, 2]:
        for f in range(len(conf["freqList"])): # frequency loop

            print("Calculation of viscothermal acoustic pressure at physical nodes for "+ str(conf["freqList"][f])+" Hz started!")

            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            viscothermalFreqDependConfig(conf,f)

            # initialize, calculate and assemble global system matrices
            G_a,G_h,G_v,H_a,H_h,H_v,C0 = assembleViscothermalMatrices(conf,discMesh,contMesh,discMesh["numNodes"],discMesh["nodes"],integrateSingular)
            DT1,DT2 = tangentialDerivativeMatrices(conf,contMesh,discMesh)
            #evalProcessTimeAndPeakMemory("kernel","assembleViscothermalSystem1VarPa",(conf,discMesh['numNodes'],G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,False),30)
            #evalProcessTimeAndPeakMemory("kernel","assembleViscothermalSystem1VarPa",(conf,discMesh['numNodes'],G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,True),30)
            #sys.exit()
            avoidDenseInversion = True
            S, rhs = assembleViscothermalSystem1VarPa(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,avoidDenseInversion)

            if safeMatrices:
                np.save('./out/G_a.npy', G_a)
                np.save('./out/H_a.npy', H_a)
                np.save('./out/C0.npy', C0)
                save_npz('./out/G_h.npz', G_h)
                save_npz('./out/G_v.npz', G_v)
                save_npz('./out/H_h.npz', H_h)
                save_npz('./out/H_v.npz', H_v)
                save_npz('./out/DT1.npz', DT1)
                save_npz('./out/DT2.npz', DT2)
                np.save('./out/vb_n.npy', vb_n)
                np.save('./out/vb_t1.npy', vb_t1)
                np.save('./out/vb_t2.npy', vb_t2)
                if addIncidentPressure:
                    save_npz('./out/p_inc.npz', p_inc)
                np.save('./out/S.npy', S)
                np.save('./out/rhs.npy', rhs)

                print("Saving matrices to ./out successfull!")

            if not evaluateFieldPoints: del G_a,H_a
            del C0,G_h,G_v,H_h,H_v,DT1,DT2

            # solve system of equations for x and reconstruct condesed DOFs
            p_a_array[:,f:f+1] = solveSystem(S,rhs,1)
            del S,rhs

            if evaluateFieldPoints:
                G_ainvH_a = np.linalg.solve(G_a,H_a) # dense direct solver
                del G_a,H_a
                dp_a_array[:,f:f+1] = G_ainvH_a.dot(p_a_array[:,f:f+1])

            print("Calculation of viscothermal acoustic pressure at physical nodes for "+ str(conf["freqList"][f])+" Hz successful!")

            if calcLosslessPressure:
                print("Calculation of lossless acoustic pressure at physical nodes for "+ str(conf["freqList"][f])+" Hz started!")
                G,H,c0 = matrixAssembly(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)
                p_array[:,f:f+1] = np.linalg.solve(H+np.diag(c0[0]),conf['sk']*G @ vb_n)
                del G,H,c0
                print("Calculation of lossless acoustic pressure at physical nodes for "+ str(conf["freqList"][f])+" Hz successful!")

    def reportFmmError(index):
        if index is None:
            index = slice(None)
        rfmm = np.real(p_a_array_fmm[:, index])
        rbem = np.real(p_a_array[:, index])
        ifmm = np.imag(p_a_array_fmm[:, index])
        ibem = np.imag(p_a_array[:, index])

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
        
        from errorMeasures import discreteErrorNorm
        eps_p_a, epsRel_p_a = discreteErrorNorm(np.hstack((rbem,ibem)),np.hstack((rfmm,ifmm)),2) # compare boundary solution to analytical solution       
        print("Absolute and relative L2-error for the [real,imag] acoustic pressure at 100 Hz:"+ str(eps_p_a)+" Pa, "+str(epsRel_p_a/100)) 


    if fmm in [1, 2, 3]:
        from fmm.profiler import Profiler
        Profiler.init(fullConf)

        from fmm.numbaHelper import doReportNumbaCompilationTimes, compileNonFmmSpecificFunctions
        doReportNumbaCompilationTimes(confFMM['reportNumbaCompilationTimes'])
        compileNonFmmSpecificFunctions()

        from fmm.octree import Octree
        from fmm.kernel import assembleViscothermalMatricesFMM, assembleViscothermalSystem1VarPaFMM

        freqDependConfig(conf, 0)
        viscothermalFreqDependConfig(conf, 0)

        octree = Profiler.run(lambda: Octree(conf, contMesh, discMesh, veloIdx, admIdx, confFMM, lossy=True), sort='tottime', filename='octreeFMM.prof')
        for f in range(len(conf['freqList'])):  # frequency loop
            print("Calculation of acoustic pressure at physical nodes for " + str(conf['freqList'][f]) + " Hz started!")
            freqDependConfig(conf, f)
            viscothermalFreqDependConfig(conf, f)

            DT1, DT2 = tangentialDerivativeMatrices(conf, contMesh, discMesh)

            if fmm == 3:
                _G_a, _G_h, _G_v, _H_a, _H_h, _H_v, _C0 = Profiler.run(
                    lambda: assembleViscothermalMatrices(conf, discMesh, contMesh, discMesh["numNodes"], discMesh["nodes"], integrateSingular), sort='tottime',
                    filename='matrices.prof')

                avoidDenseInversion = True
                _S, _rhs = Profiler.run(
                    lambda: assembleViscothermalSystem1VarPa(conf, discMesh, _G_a, _G_h, _G_v, _H_a, _H_h, _H_v, _C0, DT1, DT2, vb_n, vb_t1, vb_t2, p_inc,
                                                             addIncidentPressure, avoidDenseInversion), sort='tottime', filename='system.prof')
                p_a_array[:, f] = Profiler.run(lambda: solveSystem(_S, _rhs, 1)[:, 0], sort='tottime', filename='solve.prof')

                octree._G_a = _G_a
                octree._H_a = _H_a
                octree._S = _S
                octree._rhs = _rhs

            G_h, G_v, H_h, H_v, C0 = Profiler.run(lambda:assembleViscothermalMatricesFMM(conf, discMesh, contMesh, discMesh["numNodes"], discMesh["nodes"], integrateSingular),
                                                  sort='tottime', filename='matricesFMM.prof')

            lhsFactor, rhsFactor, phi_a = Profiler.run(lambda:assembleViscothermalSystem1VarPaFMM(conf, discMesh, G_h, G_v, H_h, H_v, C0, DT1, DT2, vb_n, vb_t1, vb_t2),
                                                       sort='tottime', filename='systemFMM.prof')

            Profiler.run(lambda: octree.setupLossy(lhsFactor, rhsFactor, phi_a), sort='tottime', filename='setupFMM.prof')
            Profiler.run(octree.solve, sort='tottime', filename='solveFMM.prof')

            if fmm == 3:
                p_a_array_fmm[:, f] = octree.x
                reportFmmError(f)
            elif fmm == 2:
                p_a_array_fmm[:, f] = octree.x
            else:
                p_a_array[:, f] = octree.x
            print("Calculation of acoustic pressure at physical nodes for " + str(conf['freqList'][f]) + " Hz successful!")

    if fmm == 2:
        reportFmmError(None)
        #p_a_array = p_a_array_fmm

    del vb_n,vb_t1,vb_t2 # delete remaining BC variables outside of frequency loop
    
    if safeResults:
        np.save('./out/p_a_array.npy', p_a_array)

    if confFMM['stopAfterBEM']:
        sys.exit()
    
##### PROCESSING: FIELD POINT EVALUATION ###################################### 
    
    if evaluateFieldPoints: 
        
        from auxiliaryFunctions import createPolarFieldPointsInCartesianCoords, shiftIntoSameOrigin
           
        # create or load field points
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([..., ...., ....]).reshape(-1,3)
        
        # sample polar line/grid for constant 3rd coordinate
        #numFP, FPcoord = createPolarFieldPointsInCartesianCoords(conf,0.05*conf["radius"])
        
        # use nodes of continuous mesh or its prior calculated center nodes as field points
        #numFP, FPcoord = contMesh["numNodes"], contMesh["nodes"] # use continuous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh["numElements"],contMesh["elcenterpoint"] # use continuous element center points as fieldpoints to visualize boundary solution (centerpoints only correct for linear geometrical elements)
        
        # load extra mesh file for field points
        fpMesh = readMesh(fpGeometry,conf["intExt"])
        fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        numFP, FPcoord = fpMesh["numNodes"], np.hstack((fpMesh["nodes"][:,0:1],fpMesh["nodes"][:,2:3],fpMesh["nodes"][:,1:2]))*2.5 
        
        # initialize solution array
        p_a_fp_array = np.zeros((numFP,len(conf["freqList"])),dtype=complex)  
        
        for f in range(len(conf["freqList"])): # frequency loop
        
            print("Calculation of viscothermal acoustic pressure at field points for "+ str(conf["freqList"][f])+" Hz started!")
            
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            viscothermalFreqDependConfig(conf,f)
            
            # initialize, calculate and assemble global system matrices
            g_a,g_h,g_v,h_a,h_h,h_v,c0 = assembleViscothermalMatrices(conf,discMesh,contMesh,numFP,FPcoord,performSing=False)
            
            # solve BEM FP equation: c(fp)*x(fp) = g^T(fp)*dx/dn(cp) - h^T(fp)*x(cp)
            p_a_fp = g_a.dot(dp_a_array[:,f:f+1]) - h_a.dot(p_a_array[:,f:f+1])
            if addIncidentPressure:
                p_a_fp -= p_inc
            if np.all(np.abs(c0) > 1e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                p_a_fp /= c0[:,None]
            else: print("Due to some points in complementary domain no division by c0!")
            del c0,g_a,g_h,g_v,h_a,h_h,h_v
            
            # save frequency specific fieldpoint results                   
            p_a_fp_array[:,f:f+1] = p_a_fp    
            del p_a_fp
        
            print("Calculation of viscothermal acoustic pressure at field points for "+ str(conf["freqList"][f])+" Hz successful!")
        
        if safeResults:
            np.save('./out/p_a_fp_array.npy', p_a_fp_array)
            
            print("Saving field points results to ./out successfull!")
        
##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    if evaluateAnalytic: 
        
        from analytic import viscousOscillatingSphere
        from localCoordinates import mappingCartesianToSpherical
    
        # Sample points with polar coordinates for analytic validation
        __,theta,__,numAnPts = mappingCartesianToSpherical(discMesh['nodes'])
        
        # initialize solution array
        p_a_analytic_array = np.zeros((numAnPts,len(conf["freqList"])),dtype=complex)
    
        for f in range(len(conf["freqList"])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf["freqList"][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            viscothermalFreqDependConfig(conf,f)
            
            # calculate analytic solution
            p_a_analytic_array[:,f:f+1],__,__ = viscousOscillatingSphere(conf,discMesh,theta)
            
            print("Calculation of analytic solution for "+ str(conf["freqList"][f])+" Hz successful!") 
            
        if safeResults:
            np.save('./out/p_a_analytic_array.npy', p_a_analytic_array)
            
            print("Saving analytical results to ./out successfull!")
       
##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        
        from errorMeasures import discreteErrorNorm
        from plotting import errorFreqPlot
        from localCoordinates import mapping3DVecFromGlobalToNodal
            
        
        eps_p_a, epsRel_p_a = discreteErrorNorm(np.hstack((p_a_analytic_array.real,p_a_analytic_array.imag)),np.hstack((p_a_array.real,p_a_array.imag)),conf["errorNorm"]) # compare boundary solution to analytical solution       
        print("Absolute and relative L"+str(conf['errorNorm'])+"-error for the [real,imag] acoustic pressure at "+str(conf['freqList'])+" Hz:"+ str(eps_p_a)+" Pa, "+str(epsRel_p_a)+" %") 
        
        if plotError: 
            errorFreqPlot(conf["freqList"],eps_p_a,epsRel_p_a)
            
        if fmm in [2, 3]: 
            eps_p_a, epsRel_p_a = discreteErrorNorm(np.hstack((p_a_array.real,p_a_array.imag)),np.hstack((p_a_array_fmm.real,p_a_array_fmm.imag)),conf["errorNorm"]) # compare boundary solution to analytical solution       
            print("Absolute and relative FMM L"+str(conf['errorNorm'])+"-error for the [real,imag] acoustic pressure at "+str(conf['freqList'])+" Hz:"+ str(eps_p_a)+" Pa, "+str(epsRel_p_a)+" %") 
            
            if plotError: 
                errorFreqPlot(conf["freqList"],eps_p_a,epsRel_p_a)
            
       
    
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
        
        from plotting import contMeshPlot, discMeshPlot
    
        contMeshPlot(contMesh,conf['elementShape'],True,False,True,-25,0.4) # inputs: ...,nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,True,True,-25,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn,TangOn
       
    if plotResults:
        
        from plotting import coord2DPlot,coord3DPlot,contMeshPlot
        from plotting import multiFreq1DAbsPlot,multiFreq1DPlot,quiver2DPlot,quiver3DPlot
        from plotting import singleValueFreqPlot,line2DPlotFP,triSurf3DPlotFP

        if not evaluateAnalytic:  
            from localCoordinates import mappingCartesianToSpherical
            __,theta,__,__ = mappingCartesianToSpherical(discMesh['nodes'])
        
        # plotting calls       
        # surface points
        # coordinate visualization
        #coord2DPlot(discMesh['nodes'].T,constPlane=1)
        #coord3DPlot(discMesh['nodes'])
        # absolute values
        multiFreq1DAbsPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",p_a_array,p_a_analytic_array,0,"acoustic pressure","[Pa]")
        if fmm in [2, 3]:
            multiFreq1DAbsPlot(conf['freqList'],np.rad2deg(theta),np.rad2deg(theta),"theta","[deg]",p_a_array,p_a_analytic_array,p_a_array_fmm,"FMM acoustic pressure","[Pa]")
        # real, imaginary and absolute values
        #multiFreq1DPlot(conf['freqList'][f],0,np.rad2deg(theta),"theta","[deg]",p_a_array[:,f],p_a_analytic_array[:,f],0,"Acoustic pressure","[Pa]")
        #singleValueFreqPlot(conf["freqList"][:,None],np.mean(np.abs(p_a_array), axis=0)[:,None],0)
        
        # field points
        if evaluateFieldPoints:
            # coordinate visualization
            coord2DPlot(FPcoord.T,conf['constCoord'])
            coord3DPlot(FPcoord)
            #contMeshPlot(fpMesh,"triangular",False,False,False,-25,0.4)
            # line results
            #line2DPlotFP(conf,FPcoord.T,f,p_a_fp_array,0,conf['constCoord'])
            #multiFreq1DPlot(conf['freqList'],FPcoord[:,0].T,0,"x","[m]",0,0,p_a_fp_array,"Acoustic pressure","[Pa]")
            # grid results
            triSurf3DPlotFP(conf['freqList'][f],FPcoord.T,p_a_fp_array[:,f],"p_a","[Pa]",conf['constCoord'],-45)   

        #sys.exit()

##### POSTPROCESSING: EXPORT ##################################################
    
    if exportResults:
        
        from vtkExport import vtkExport_discNodesNodalCoord, vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
 
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continuous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continuous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_CellBoundaryValues(contMesh,p_a_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continuous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinuous geometry
        #vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        vtkExport_discNodesNodalCoord(discMesh,conf) # export normals and tangentials in discontinuous nodes as vector quantities  
        
        print("Export of .vtk files to ./out successfull!") 
                
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    from plotting import multipage
    from matplotlib.pyplot import ion, ioff

    #import cProfile
    ion()
    BEM3D()
    ioff()
    multipage("figures.pdf")
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename="BEMpyStats.prof") # to Profiler.run speed of code (visualize with conda snakeviz or pip tuna)
