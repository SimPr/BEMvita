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
    plotMesh (True/False?)
    evaluateFieldPoints (True/False?), fieldpoint mesh file , disable/enable according fieldpoint sampling strategy
    exportResults (True/False?), saveResults (True/False?), export name, disable/enable according export/save function
    evaluateAnalytic (True/False?), disable/enable according analytic function
    plotResults (True/False?), disable/enable according plotting function, constant plane in plot mesh
    adapt export working directory   
"""
    
##### PREPROCESSING ###########################################################

def mainlossyDuct():
    
    from configFunctions import configDuct, freqDependConfig
    from auxiliaryFunctions import transformIntoSameOrigin, createCartesianFieldPointGrid, createCartesianFieldPointLine, getTaggedBoundaryIndices, getCartesianBoundaryIndices, getUnique1DIndices
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    from analytic import planeWave1Dduct
    from errorMeasures import boundaryError
    
    import numpy as np
    from scipy.io import savemat
    
    ##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    evaluateFieldPoints, fpGeometry = False, 'ductIntTriMesh_yPlane.stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = False, False, 'testDuct'
    evaluateAnalytic = True
    evaluateError = True
    IntSing = False #Singular intergation 
    
    print('lossy integration')
    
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

    # initialize solution array
    p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
    
    for f in range(len(conf['freqList'])): # frequency loop
    
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
        # load frequency dependend material and model properties
        freqDependConfig(conf,f)
        
        # initialize, calculate and assemble global system matrices
      
        # Acoustic matrix
        G_a,H_a,C0_a  = matrixAssembly(conf['k_a'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing)
        H_a += np.diag(C0_a[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
        
        # Thermal matrix
        G_h,H_h,C0_h  = matrixAssembly(conf['k_h'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing)
        H_h += np.diag(C0_h[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
       
        # Viscous matrix
        #G_v,H_v,C0_v  = matrixAssembly(conf['k_v'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],IntSing)
        #H_a += np.diag(C0_a[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
        
        #print(np.shape(G),np.shape(H),np.shape(tvec1)) 
        
        #shape function derivative in tangential component 
        #normal and tangential vectors in cartesian 
      
        # initialize Robin boundary condition 
        vs = np.zeros((discMesh['numNodes'],1),dtype=float) 
        Y = np.zeros((1,discMesh['numNodes']),dtype=float)
    
        # fill in vector entries
        vs[veloIdx,0] = conf['vBC'] # column vector for velocity
        Y[0,admIdx] = conf['YBC'] 
        Y = np.diag(Y[0]) # diagonal matrix for admittance
        
        # solve BEM equation: (H-GY)p = Gvs
       # b = np.matmul(G_a,vs) # multiplication (otherwise elementwise)
        #A = H_a - np.matmul(G,Y)
       # p = np.linalg.solve(A,b)
        
        # save results
       # p_array[:,f] = p[:,0]
        
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!")     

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
                     
            # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
            g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
                    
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
        
        
        return
            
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