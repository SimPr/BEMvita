#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
in configSphere() and freqDependConfig():  
    testcase
    field point sampling parameters
    domain (interior/exterior?)
    integration properties (element type, polynomial approximation order, number nodes on discontinous element)
    list of frequencies
    values and location for boundary conditions
    material properties
in main():
    plotMesh (True/False?)
    evaluateFieldPoints (True/False?), fieldpoint mesh file , disable/enable according fieldpoint sampling strategy
    exportResults (True/False?), saveResults (True/False?), export name, disable/enable according export/save function
    evaluateAnalytic (True/False?) disable/enable according analytic function
    plotResults (True/False?), disable/enable according plotting function, constant plane in plot mesh
    adapt export working directory   
"""
def BEM3D():
    from configFunctions import configSphere, freqDependConfig
    from auxiliaryFunctions import transformIntoSameOrigin, createSphericalFieldPointLine, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    from analytic import pulsatingSphereRadiation, pulsatingSphereSurf_abs, SphereFirstOrder
    from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP,plot2ComplexMatrices
    from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
    from errorMeasures import boundaryError
    
    import numpy as np
    from scipy.io import savemat
    
##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    evaluateFieldPoints, fpGeometry = True, '....stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = False, False, 'testSphere'
    evaluateAnalytic = True
    evaluateError, plotError = True, True
    plotMesh = False
    plotResults, constPlane = True, 2 # constant coordinate for 2D plots of 3D model
    IntSing = False #Singular intergation 
    plotMatrices,absOn = False, False
  
    # load frequency independend configuration data
    conf = configSphere()
    
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
         
    # get indices for boundary conditions
    veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes'])
    #veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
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
            print(p)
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
            B_h,A_h,C0_h,DT1,DT2   = matrixAssembly(conf['k_h'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing,False)
            A_h += np.diag(C0_h[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
            
            # Viscous matrix
            B_v,A_v,C0_v,DT1,DT2   = matrixAssembly(conf['k_v'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing,True)
            A_v += np.diag(C0_v[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
           
            #plot matrix 
            if plotMatrices:
                plot2ComplexMatrices(A_a,B_a,'A_a','B_a',absOn)
                plot2ComplexMatrices(A_h,B_h,'A_h','B_h',absOn)
                plot2ComplexMatrices(A_v,B_v,'A_v','B_v',absOn)
                 
            #Normal, tangential1 tangential2 vector 
            N,T1,T2 = discMesh['nodalnvec'],discMesh['nodaltvec1'],discMesh['nodaltvec2']
            
            #derivative shapefucnction t1 and t2
            #D_t1 = np.ones((discMesh['numNodes'],discMesh['numNodes']),dtype=float) 
            #D_t2 = np.ones((discMesh['numNodes'],discMesh['numNodes']),dtype=float) 
            
            # initialize Nueman boundary condition 
            vs = np.zeros((discMesh['numNodes'],1),dtype=float) 
            #p_i = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=float) # incident pressure 
            Y = np.zeros((1,discMesh['numNodes']),dtype=float)
            
            # fill in vector entries
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            vs_t1 = vs*T1[:,[2]]
            vs_t2 = vs*T2[:,[2]]
            vs_n = vs*N[:,[2]]
            Y = np.diag(Y) # diagonal matrix for admittance
            
            ###Matrix assembly 
            # A constant multiplication
            c1 = conf['tau_a']/conf['tau_h']
            c2 = conf['phi_a']-(conf['phi_h']*c1)
            
            #Row1 
            A1_1 = (conf['phi_a']*np.linalg.inv(B_a)*A_a)-(conf['phi_h']*np.linalg.inv(B_h)*A_h*c1)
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
            
            print(p)
            # save results
            p_array[:,f] = p[0:discMesh['numNodes'],0]
            v_vx = p[discMesh['numNodes']:2*discMesh['numNodes'],0]
            v_vy = p[2*discMesh['numNodes']:3*discMesh['numNodes'],0]
            v_vz = p[3*discMesh['numNodes']:4*discMesh['numNodes'],0]

       
##### PROCESSING: FIELD POINT EVALUATION ###################################### 
    
    if evaluateFieldPoints: 
           
        # create or load field points
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled spherical line
        numFP, FPcoord = createSphericalFieldPointLine(conf,constPlane,0.05*conf['radius'])
        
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
            if answer == 'n':         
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
            elif answer == 'y':
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                B_aFP,A_aFP,c0_aFP,DT1,DT2 = matrixAssembly(conf['k_a'],conf,discMesh,contMesh,numFP,FPcoord,False,False)
                #B_vFP,A_vFP,c0_vFP,DT1,DT2 = matrixAssembly(conf['k_v'],conf,discMesh,contMesh,numFP,FPcoord,False,False)
                #B_hFP,A_hFP,c0_hFP,DT1,DT2 = matrixAssembly(conf['k_h'],conf,discMesh,contMesh,numFP,FPcoord,False,False)
        
                #For fieldpoint evaluation
                BAv = np.linalg.inv(B_v)*A_v
                BAa = np.linalg.inv(B_a)*A_a
                BAh = np.linalg.inv(B_h)*A_h
                dvxdn = BAv*v_vx
                dvydn = BAv*v_vy
                dvzdn = BAv*v_vz
                
                #Thermal pressure and acoustic velocity on the boundary
                pas = p_array[:,f][:,None]
                phs =(-pas)*c2
                va=(BAa)*pas
                vh=(BAh)*phs
                
                #Local components of the viscous velocity on the boundary
                v_n = N[:,[0]]*v_vx + N[:,[1]]*v_vy + N[:,[2]]*v_vz
                v_t1= T1[:,[0]]*v_vx + T1[:,[1]]*v_vy + T1[:,[2]]*v_vz
                v_t2= T2[:,[0]]*v_vx + T2[:,[1]]*v_vy + T2[:,[2]]*v_vz
                vt_sum = np.sqrt(v_t1**2 + v_t2**2)
                
                # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
                p_fp = np.matmul(A_aFP,pas)+ np.matmul(B_aFP,vs)
                #p_hfp = np.matmul(A,phs)- np.matmul(B,vh)
                #vxFP =A*v_vx- np.matmul(B,dvxdn)
                #vyFP =A*v_vy- np.matmul(B,dvydn)
                #vzFP =A*v_vz- np.matmul(B,dvzdn)
                if np.all(np.abs(c0_aFP) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                    p_fp = p_fp/c0_aFP.T 
                    #p_hfp = p_hfp/c0.T 
                    #vxFP = vxFP/c0.T
                    #vyFP = vyFP/c0.T
                    #vzFP = vzFP/c0.T
                else: print("Due to some points in complementary domain no division by c0!")
            
                # save results
                try: p_fp_array[:,f] = p_fp[:,0]
                except IndexError: p_fp_array[:,f] = p_fp
            
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
    
    else: p_fp_array, FPcoord = 0,0 # define solution array anyways to avoid errors in plotting calls        

##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    if evaluateAnalytic:  
        
        numFP, FPcoord = createSphericalFieldPointLine(conf,constPlane,0.05*conf['radius'])
    
        # get unique coordinate and according index for analytic validation
        theta,radii,numAnPts = samplePolarCoords(conf,0.05*conf['radius'])
        
        # initialize solution array
        p_analytic_array = np.zeros ((numAnPts,len(conf['freqList'])),dtype=complex)
        #p_analytic_array = np.zeros ((1,len(conf['freqList'])),dtype=float)
    
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            if answer == "n": 
                # calculate analytic acoustic sound pressure
                p_analytic = pulsatingSphereRadiation(conf,theta,radii,numAnPts,4)
                #p_analytic, v_r, v_theta, v_rA, v_thetaA, v_rV, v_thetaV = SphereFirstOrder(elCoord,conf,numAnPts,radii,theta,False)
                #p_analytic = pulsatingSphereSurf_abs(conf)
            elif answer == "y":
                p_analytic, v_r = SphereFirstOrder(FPcoord,conf,numAnPts,radii,theta,True)
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0]
            except IndexError: p_analytic_array[:,f] = p_analytic
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        
        eps, epsRel = boundaryError(p_analytic_array,p_fp_array,2)
        #eps, epsRel = boundaryError(p_analytic_array,p_array[evalIdx,:],2)
        #eps, epsRel = boundaryError(p_analytic_array,np.mean(np.absolute(p_array), axis=0)[None,:],2)
        
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: errorFreqPlot(conf['freqList'],eps,epsRel)   
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementType'],True,False,True,240,70,0.25) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementType'],False,True,True,240,70,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn

    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        # plotting calls   
        coordPlotFP(conf,FPcoord.T,constPlane)
        valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,constPlane)
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.imag,constPlane,-45)
        #singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array)
        
##### POSTPROCESSING: EXPORT ##################################################
    if answer == "n":
        wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
    elif answer == "y":
        wd_dict = {"B_a": B_a, "A_a": A_a,"vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
    if saveResults:    
        #np.save(exportName+".npy", wd_dict)
        savemat (exportName+".mat",wd_dict)
    
    if exportResults:
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_CellBoundaryValues(contMesh,p_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinous geometry
        #vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        
    return wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    #import cProfile
    BEM3D()
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
