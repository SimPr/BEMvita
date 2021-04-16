#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
in configDuct() and freqDependConfig():  
    testcase
    field point/analytic sampling parameters
    domain (interior/exterior?)
    integration properties (element type, polynomial approximation order, number nodes on discontinous element)
    list of frequencies
    values and location for boundary conditions
    material properties
in main():
    plotMesh (True/False?)y
    evaluateFieldPoints (True/False?), fieldpoint mesh file , disable/enable according fieldpoint sampling strategy
    exportResults (True/False?), saveResults (True/False?), export name, disable/enable according export/save function
    evaluateAnalytic (True/False?), disable/enable according analytic function
    plotResults (True/False?), disable/enable according plotting function, constant plane in plot mesh
    adapt export working directory   
"""
def BEM3D():
    
    from configFunctions import configDuct, freqDependConfig
    from auxiliaryFunctions import transformIntoSameOrigin, createCartesianFieldPointGrid, createCartesianFieldPointLine, getTaggedBoundaryIndices, getCartesianBoundaryIndices, getUnique1DIndices
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    from analytic import planeWave1Dduct
    from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, contMeshPlotDuct, discMeshPlotDuct, linePlotDuct, contourPlotDuct, gridPlotFPDuct, contour2DPlotFPDuct,contour3DPlotFPDuct, coordPlotFP, valuePlotFP, triSurf3DPlotFP,plot2ComplexMatrices
    from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
    from errorMeasures import boundaryError
    
    import numpy as np
    from scipy.io import savemat
    
##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    evaluateFieldPoints, fpGeometry = True, 'ductIntTriMesh_yPlane.stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = False, False, 'testDuct'
    evaluateAnalytic = True
    evaluateError, plotError = True, False
    plotMesh = False
    plotResults, constPlane = True, 2 # constant coordinate for 2D plots of 3D model
    IntSing = False #Singular intergation 
    plotMatrices,absOn = True, False
    
    
    # load frequency independend configuration data
    conf = configDuct()
    
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
         
    # get indices for boundary conditions
    veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes'])
    #veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
    
    # get 1D coords and node Ids in direction evalCoord, which are unique in plane evalLocation (required for field point/analytic/plotting/error)
    evalCoords,evalIdx,numAnPts = getUnique1DIndices (conf['evalCoord'],conf['evalLocation'],discMesh['nodes']) 
    
    
##### PROCESSING: BOUNDARY SOLUTION ###########################################
    #with loss or without loss
    answer = input("with loss y or n: ")

    # initialize solution array
    p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
    
    if answer == "n":
        for f in range(len(conf['freqList'])): # frequency loop
    
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
        
    
            # initialize, calculate and assemble global system matrices
            G,H,C0,DT1,DT2 = matrixAssembly(conf['k'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],True,False)
            H += np.diag(C0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
            
            #plot matrice
            if plotMatrices:
                 plot2ComplexMatrices(H,G,'H','G',absOn)
                 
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
            savemat('p_noloss.mat',{'p':p})
            # save results
            p_array[:,f] = p[:,0]
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!")   
            
    elif answer == "y":
        for f in range(len(conf['freqList'])): # frequency loop
    
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
        # load frequency dependend material and model properties
            freqDependConfig(conf,f)
        
    
        # initialize, calculate and assemble global system matrices
           # Acoustic matrix
            B_a,A_a,C0_a,DT1,DT2  = matrixAssembly(conf['k_a'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing,False)
            A_a += np.diag(C0_a[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
            
            # Thermal matrix
            B_h,A_h,C0_h,DT1,DT2  = matrixAssembly(conf['k_h'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing,False)
            A_h += np.diag(C0_h[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
            
            # Viscous matrix
            B_v,A_v,C0_v,DT1,DT2  = matrixAssembly(conf['k_v'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing,True)
            A_v += np.diag(C0_v[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
            
            #plot matrix 
            if plotMatrices:
                 plot2ComplexMatrices(A_a,B_a,'A_a','B_a',absOn)
                 plot2ComplexMatrices(A_h,B_h,'A_h','B_h',absOn)
                 plot2ComplexMatrices(A_v,B_v,'A_v','B_v',absOn)
                 
            #Normal, tangential1 tangential2 vector 
            N,T1,T2 = discMesh['nodalnvec'],discMesh['nodaltvec1'],discMesh['nodaltvec2']
            #N,T1,T2 = contMesh['elnodalnvec'],contMesh['elnodaltvec1'],contMesh['elnodaltvec2']
            #derivative shapefucnction t1 and t2
            #D_t1 = np.ones((discMesh['numNodes'],discMesh['numNodes']),dtype=float) 
            #D_t2 = np.ones((discMesh['numNodes'],discMesh['numNodes']),dtype=float) 
            savemat('N.mat',{'N':N})
            savemat('T1.mat',{'T1':T1})
            savemat('T2.mat',{'T2':T2})
            # initialize Nueman boundary condition 
            vs = np.zeros((discMesh['numNodes'],1),dtype=float)
            #p_i = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=float) # incident pressure 
            Y = np.zeros((1,discMesh['numNodes']),dtype=float)
            Y[0,admIdx] = conf['YBC'] 
            
            # fill in vector entries
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            vs_t1 = vs*T1[:,[2]]
            vs_t2 = vs*T2[:,[2]]
            vs_n = vs*N[:,[2]]
            Y = np.diag(Y[0]) # diagonal matrix for admittance
        
            ###Matrix assembly 
            # A constant multiplication
            c1 = conf['tau_a']/conf['tau_h']
            c2 = conf['phi_a']-(c1*conf['phi_h'])
            
            #Row1 
            A1_1 = (conf['phi_a']*np.linalg.inv(B_a)*(A_a))+(conf['phi_h']*np.linalg.inv(B_h)*A_h*c1)
            A1_2 = np.diag(N[:,0])
            A1_3 = np.diag(N[:,1])
            A1_4 = np.diag(N[:,2])
            A1 = np.hstack((A1_1,A1_2,A1_3,A1_4))
            
            #Row2 - null divergence 
            A2_1 = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=float) 
            A2_2 = (N[:,[0]]*np.linalg.inv(B_v)*A_v)+(T1[:,[0]]*DT1)+(T2[:,[0]]*DT2)
            A2_3 = (N[:,[1]]*np.linalg.inv(B_v)*A_v)+(T1[:,[1]]*DT1)+(T2[:,[1]]*DT2)
            A2_4 = (N[:,[2]]*np.linalg.inv(B_v)*A_v)+(T1[:,[2]]*DT1)+(T2[:,[2]]*DT2)
            A2 = np.hstack((A2_1,A2_2,A2_3,A2_4))
            
            #Row3
            A3_1 = c2*DT1 #no slip
            A3_2 = np.diag(T1[:,0])
            A3_3 = np.diag(T1[:,1])
            A3_4 = np.diag(T1[:,2])
            A3 = np.hstack((A3_1,A3_2,A3_3,A3_4))
          
            #Row4
            A4_1 = c2*DT2 #no slip
            A4_2 = np.diag(T2[:,0])
            A4_3 = np.diag(T2[:,1])
            A4_4 = np.diag(T2[:,2])
            A4 = np.hstack((A4_1,A4_2,A4_3,A4_4))
            
            # solve BEM equation: Ap=B
            A = np.row_stack((A1,A2,A3,A4))
            B = np.row_stack((vs_n,np.zeros((discMesh['numNodes'],1),dtype=float),vs_t1,vs_t2))
            p = np.linalg.solve(A,B)
            
            # save results
            p_array[:,f] = p[0:discMesh['numNodes'],0]
            v_vx = p[discMesh['numNodes']+1:2*discMesh['numNodes'],0]
            v_vy = p[2*discMesh['numNodes']+1:3*discMesh['numNodes'],0]
            v_vz = p[3*discMesh['numNodes']+1:4*discMesh['numNodes'],0]

##### PROCESSING: FIELD POINT EVALUATION ###################################### 
       
    if evaluateFieldPoints: 
           
        # create or load field points
         
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled cartesian field point line/grid
        numFP, FPcoord = createCartesianFieldPointLine(evalCoords,conf['evalCoord'],discMesh['nodes']) # same 1D coords as analytical, remaining dimensions middle position
        #numFP, FPcoord = createCartesianFieldPointGrid(conf,discMesh['nodes']) # default zero plane: z
        
        # use nodes of continous mesh or it prior calculated center nodes as field points
        #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint'] # use continous element center points as fieldpoints to visualize boundary solution
        
        # load extra mesh file for field points
        #fpMesh = readMesh(fpGeometry,conf['intExt'])
        #fpMesh = transformIntoSameOrigin(fpMesh,contMesh)
        #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        
        # initialize solution array
        p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
        
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            if answer == "n":         
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                g,h,c0,DT1,DT2 = matrixAssembly(conf['k'],conf,discMesh,contMesh,numFP,FPcoord,False,False)
                    
                # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
                p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_array[:,f][:,None])
                if np.all(np.abs(c0) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                    p_fp = p_fp/c0.T 
                else: print("Due to some points in complementary domain no division by c0!")
            
                # save results
                try: p_fp_array[:,f] = p_fp[:,0]
                except IndexError: p_fp_array[:,f] = p_fp
            
                print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
            elif answer == "y":
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                B_a,A_a,c0_a,DT1,DT2 = matrixAssembly(conf['k_a'],conf,discMesh,contMesh,numFP,FPcoord,False,False)
                #A_h,B_h,c0_h,DT1,DT2 = matrixAssembly(conf['k_h'],conf,discMesh,contMesh,numFP,FPcoord,False,False) 
                #A_v,B_v,c0_v,DT1,DT2 = matrixAssembly(conf['k_v'],conf,discMesh,contMesh,numFP,FPcoord,False,True)
                
                # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
                #print(np.shape(np.matmul(A_a,Y)))
                #print(np.shape(np.matmul(B_a,p_array[:,f][:,None])))
                #print(np.shape(np.matmul(A_a,vs)))
                p_fp = np.matmul(B_a,vs)+np.matmul(A_a,p_array[:,f][:,None])
                if np.all(np.abs(c0_a) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                    p_fp = p_fp/c0_a.T 
                else: print("Due to some points in complementary domain no division by c0!")
            
                # save results
                try: p_fp_array[:,f] = p_fp[:,0]
                except IndexError: p_fp_array[:,f] = p_fp
            
                print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
    else: p_fp_array, FPcoord = 0,0 # define solution array anyways to avoid errors in plotting calls        

##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    if evaluateAnalytic:  
    
        # initialize solution array
        p_analytic_array = np.zeros ((numAnPts,len(conf['freqList'])),dtype=complex)
        #p_analytic_array = np.zeros ((1,len(conf['freqList'])),dtype=float)
    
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
        
        #eps, epsRel = boundaryError(p_analytic_array,p_fp_array,2)
        eps, epsRel = boundaryError(p_analytic_array,p_array[evalIdx,:],2)
        #eps, epsRel = boundaryError(p_analytic_array,np.mean(np.absolute(p_array), axis=0)[None,:],2)
        
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: errorFreqPlot(conf['freqList'],eps,epsRel)   
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementType'],True,False,False,70,0.07) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementType'],False,True,True,70,0.07) # inputs:...,nodeNumOn,discNodeNumOn,NormOn
        #contMeshPlotDuct(contMesh,conf['elementType'],True,False,True,0.07) # inputs: nodeNumOn,centerPteNumOn,NormOn
        #discMeshPlotDuct(contMesh,discMesh,conf['elementType'],True,False,True,0.12) # inputs:...,nodeNumOn,discNodeNumOn,NormOn
   
    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        # plotting calls
        #coordPlotFP(conf,FPcoord.T,constPlane)
        #valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,constPlane)
        linePlotDuct(conf,evalCoords,evalIdx,FPcoord,p_array,p_analytic_array,p_fp_array)
        #linePlotDuct(conf,evalCoords,evalIdx,0,p_array,p_analytic_array,0)
        contourPlotDuct(conf,f,evalCoords,evalIdx,20,p_array,discMesh['nodes'])
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.imag,constPlane,-45)
        gridPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour2DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour3DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array)
        
        
##### POSTPROCESSING: EXPORT ##################################################
    
    #wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
   
    if saveResults:    
        #np.save(exportName+".npy", wd_dict)
        savemat (exportName+".mat",wd_dict)
    
    if exportResults:
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
        vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        #vtkExport_CellBoundaryValues(contMesh,p_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinous geometry
        vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    #import cProfile
    BEM3D()
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
