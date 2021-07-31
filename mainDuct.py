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
    integration properties (element type, polynomial approximation order, number nodes on discontinous element)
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
    exportResults, saveResults, exportName = True, False, 'ductIntTriMesh_yPlane'
    evaluateAnalytic = True
    evaluateError, plotError = True, True
    plotMesh = True
    plotResults = True
  
    # package / function imports
    from configFunctions import freqDependConfig, configDuct
    from auxiliaryFunctions import shiftIntoSameOrigin, createCartesianFieldPointGrid, createCartesianFieldPointLine, getTaggedBoundaryIndices, getCartesianBoundaryIndices, getUnique1DIndices
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    from lossy import addConfig,DTmatrix,lossyassembly,plotsurface
    if evaluateAnalytic: from analytic import planeWave1Dduct
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, contMeshPlotDuct, discMeshPlotDuct, linePlotDuct, contourPlotDuct, gridPlotFPDuct, contour2DPlotFPDuct,contour3DPlotFPDuct, coordPlotFP, valuePlotFP, triSurf3DPlotFP
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry, vtkExport_V_velocity,vtkExport_Locvector,vtkExport_DiscBoundaryValues,vtkExport_velocity_duct
    if evaluateError: from errorMeasures import discreteErrorNorm
    
    import numpy as np
    from scipy.io import savemat
  
    # load frequency independend model configurations
    conf = configDuct()
    
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
         
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes']) # depending on useCoordOrTagBC in configDuct() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
    
    # get 1D coords and node Ids in direction evalCoord, which are unique in plane evalLocation (required for field point/analytic/plotting/error)
    evalCoords,evalIdx,numAnPts = getUnique1DIndices (conf['evalCoord'],conf['evalLocation'],discMesh['nodes']) 
    
##### PROCESSING: BOUNDARY SOLUTION ###########################################
    #with loss or without loss
    answer = input("with loss y or n: ")
    
    # initialize solution array
    p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
    
    if answer == 'n':
    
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
            G,H,c0 = matrixAssembly(conf['k'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)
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
    elif answer == 'y':
        
        for f in range(len(conf['freqList'])): # frequency loop
    
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
            vs = np.zeros((discMesh['numNodes'],1),dtype=float) 
            Y = np.zeros((1,discMesh['numNodes']),dtype=float)
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            Y[0,admIdx] = 1./(conf['rho']*conf['c'])
            Y = np.diag(Y[0]) # diagonal matrix for admittance
        
            # Additional variable for lossy computation
            freqDependConfig(conf,f)
            conf = addConfig(conf)
            DT1,DT2 = DTmatrix(conf,discMesh,contMesh)
            
            ###calculate and assemble global system matrices
            A,BAv,BAa,BAh = lossyassembly(conf,discMesh,contMesh,veloIdx,admIdx)
            
            #Normal, tangential1 tangential2 vector 
            N,T1,T2 = discMesh['nodalnvec'],discMesh['nodaltvec1'],discMesh['nodaltvec2']  
            # Velocity in local coordinates
            vs = np.zeros((discMesh['numNodes'],1),dtype=float)
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            
            #Duct along the x-axis
            vs_n = np.zeros((discMesh['numNodes'],1),dtype=float)
            vs_n[veloIdx,0] = conf['vBC']
            vs_t1= np.zeros((discMesh['numNodes'],1),dtype=float)*0
            vs_t2= np.zeros((discMesh['numNodes'],1),dtype=float)*0
            
            #Duct along the x-axis
            #vs_n = N[:,[0]]*vs*conf['intExt']
            #vs_t1= T1[:,[0]]*vs*conf['intExt']
            #vs_t2= T2[:,[0]]*vs*conf['intExt']
            b = np.row_stack((vs_n,np.zeros((discMesh['numNodes'],1),dtype=float),vs_t1,vs_t2))
            
            p = np.linalg.solve(A,b)
            
            #Defined p results 
            nodes = discMesh['nodes']
            size = np.shape(nodes)[0] 
            
            p_a = p[0:size]
            p_array[:,f] = p_a.flatten()
            
            #Thermal pressure
            p_h = -p_a*conf['tau_a']/conf['tau_h']
            p_h[:,f] = p_h.flatten()
            
            #Velocity 
            v_x = p[size:size*2]
            v_y = p[size*2:size*3]
            v_z = p[size*3:size*4]
            
            #local velocity vectors
            vecn = N[:,[0]]*v_x + N[:,[1]]*v_y + N[:,[2]]*v_z
            vecn = vecn.flatten()
            vect1= T1[:,[0]]*v_x + T1[:,[1]]*v_y + T1[:,[2]]*v_z
            vect1 = vect1.flatten()
            vect2= T2[:,[0]]*v_x + T2[:,[1]]*v_y + T2[:,[2]]*v_z
            vect2 = vect2.flatten()
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!") 
        
##### PROCESSING: FIELD POINT EVALUATION ###################################### 
       
    if evaluateFieldPoints: 
           
        # create or load field points
         
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled cartesian field point line/grid
        numFP, FPcoord = createCartesianFieldPointLine(conf,evalCoords,conf['evalCoord'],discMesh['nodes']) # same 1D coords as analytical, remaining dimensions middle position
        #numFP, FPcoord = createCartesianFieldPointGrid(conf,discMesh['nodes']) # default zero plane: z
        
        # use nodes of continous mesh or it prior calculated center nodes as field points
        #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint'] # use continous element center points as fieldpoints to visualize boundary solution
        
        # load extra mesh file for field points
        #fpMesh = readMesh(fpGeometry,conf['intExt'])
        #fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        
        # initialize solution array
        p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
        
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            if answer == 'y':
                k = conf['k_a']
                c = conf['c']
                rho = conf['rho']
                sk = -1j*rho*c*k
                vs = BAa*p_a
                g,h,c0 = matrixAssembly(k,conf,discMesh,contMesh,numFP,FPcoord,integrateSingular)
                p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_a)
                #p_fp = np.matmul(h,p_a)+ np.matmul(g,vs)
                p_fp = p_fp/c0.T
            elif answer == 'n':
                k = conf['k']
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                g,h,c0 = matrixAssembly(k,conf,discMesh,contMesh,numFP,FPcoord,integrateSingular)
                g = conf['sk']*g
                      
                # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
                p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_array[:,f][:,None])
                if np.all(np.abs(c0) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                    p_fp = p_fp/c0.T 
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
    
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            
            # calculate analytic acoustic sound pressure
            p_analytic = planeWave1Dduct(answer,conf,evalCoords)
            
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0]
            except IndexError: p_analytic_array[:,f] = p_analytic
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        
        #eps, epsRel = discreteErrorNorm(p_analytic_array,p_fp_array,conf['errorNorm'])
        eps, epsRel = discreteErrorNorm(p_analytic_array,p_array[evalIdx,:],conf['errorNorm'])
        
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: errorFreqPlot(conf['freqList'],eps,epsRel)   
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementShape'],True,True,True,70,0.07) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,True,70,0.07) # inputs:...,nodeNumOn,discNodeNumOn,NormOn
        #contMeshPlotDuct(contMesh,conf['elementShape'],True,False,True,0.07) # inputs: nodeNumOn,centerPteNumOn,NormOn
        #discMeshPlotDuct(contMesh,discMesh,conf['elementShape'],True,False,True,0.12) # inputs:...,nodeNumOn,discNodeNumOn,NormOn
   
    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        #Save separate results as mat file
        savemat('p_a.mat',{'p_a':p_a}) 
        savemat('p_fp_array.mat',{'p_fp_array':p_fp_array}) 
        savemat('p_analytic_array.mat',{'p_analytic_array':p_analytic_array})  
        savemat('p_h.mat',{'p_h':p_h}) 
        savemat('v_v.mat',{'v_x':v_x,
                           'v_y': v_y,
                           'v_z': v_z
                           })  
        savemat('eval.mat',{'evalCoords':evalCoords,
                           'evalIdx': evalIdx
                           })  
        
        # plotting calls
        coordPlotFP(conf,FPcoord.T,conf['constCoord'])
        #valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'])
        #linePlotDuct(conf,evalCoords,evalIdx,FPcoord,p_array,p_analytic_array,p_fp_array)
        linePlotDuct(conf,evalCoords,evalIdx,FPcoord,0,p_analytic_array,p_fp_array)
        linePlotDuct(conf,evalCoords,evalIdx,0,p_array,p_analytic_array,0)
        linePlotDuct(conf,evalCoords,evalIdx,0,p_h,0,0)
        contourPlotDuct(conf,f,evalCoords,evalIdx,20,p_array,discMesh['nodes'])
        triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.imag,conf['constCoord'],-45)
        #gridPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour2DPlotFPDuct(conf,FPcoord,f,p_fp_array)
        #contour3DPlotFPDuct(conf,FPcoord,f,p_fp_array)
       
        
        
##### POSTPROCESSING: EXPORT ##################################################
    
    #wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
   
    #if saveResults:    
        #np.save(exportName+".npy", wd_dict)
        #savemat (exportName+".mat",wd_dict)
    
    if exportResults:
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_CellBoundaryValues(contMesh,p_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinous geometry
        #vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        vtkExport_V_velocity(discMesh,conf,vecn, vect1, vect2,N,T1,T2)
        vtkExport_velocity_duct(discMesh,vs_n,vs_t1,vs_t2,'BC',conf,N,T1,T2)
        vtkExport_Locvector(discMesh,conf,N,T1,T2)
        vtkExport_DiscBoundaryValues(conf,discMesh,p_a,'Acoustic_Pressure')
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    #import cProfile
    BEM3D()
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
