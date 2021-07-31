#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020
@author: Simone Preuss <simone.preuss@tum.de>

Major changes to be made depending on application:
in configSphere() and freqDependConfig():  
    testcase
    field point sampling and plotting parameters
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
    evaluateAnalytic (True/False?) disable/enable according analytic function
    plotResults (True/False?), disable/enable according plotting function
    evaluate/plot error (True/False?)
    adapt export working directory   
"""

def BEM3D():
       
##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    integrateSingular = True
    evaluateFieldPoints, fpGeometry = True , 'A.stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = True, False, 'testSphere'
    evaluateAnalytic = True
    evaluateError, plotError = True,True
    plotMesh = True
    plotResults = True
  
    # package / function imports
    from configFunctions import freqDependConfig, configSphere
    from auxiliaryFunctions import shiftIntoSameOrigin, createSphericalFieldPoints, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly
    from lossy import addConfig,DTmatrix,lossyassembly,plotsurface,SphereFirstOrder,Errorsphere
    if evaluateAnalytic: from analytic import pulsatingSphereRadiation, pulsatingSphereSurf_abs
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry,vtkExport_velocity,vtkExport_V_velocity,vtkExport_Locvector,vtkExport_velocity,vtkExport_DiscBoundaryValues
    if evaluateError: from errorMeasures import discreteErrorNorm
    
    import numpy as np
    from scipy.io import savemat
  
    # load frequency independend model configurations
    conf = configSphere()
    
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
         
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes']) # depending on useCoordOrTagBC in configSphere() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
    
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
            p_a = p_array[:,f] 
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
            Y = np.diag(Y[0]) # diagonal matrix for admittance, lossy case Y = 0
            
            # Additional variable for lossy computation
            freqDependConfig(conf,f)
            conf = addConfig(conf)
            DT1,DT2 = DTmatrix(conf,discMesh,contMesh) #DT > shape- numNodes x numNodes
            
            ###calculate and assemble global system matrices
            A,BAv,BAa,BAh = lossyassembly(conf,discMesh,contMesh,veloIdx,admIdx) #Shape A,BA_ - 4*numNodes x 4*numNodes, b - 4*numNodes x numNodes
            
            #Normal, tangential1 tangential2 vector 
            N,T1,T2 = discMesh['nodalnvec'],discMesh['nodaltvec1'],discMesh['nodaltvec2']  
            # Velocity in local coordinates
            vs_n = np.zeros((discMesh['numNodes'],1),dtype=float)
            #vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            
            #Free sphere wave 
            #vs_n1 = N*conf['vBC']*conf['intExt']
            #vs_t11 = T1*0*conf['intExt']
            #vs_t21 = N*0*conf['intExt']
            #vs_n = np.ones((discMesh['numNodes'],1),dtype=float)*conf['vBC']*conf['intExt']
            #vs_t1= np.zeros((discMesh['numNodes'],1),dtype=float)*0
            #vs_t2= np.zeros((discMesh['numNodes'],1),dtype=float)*0
            
            
            #Sphere oscillating along the z-axis
            vs_n = N[:,[2]]*conf['vBC']*conf['intExt']
            vs_t1= T1[:,[2]]*conf['vBC']*conf['intExt']
            vs_t2= T2[:,[2]]*conf['vBC']*conf['intExt']
            b = np.row_stack((vs_n,np.zeros((discMesh['numNodes'],1),dtype=float),vs_t1,vs_t2))
            
            p = np.linalg.solve(A,b) #Shape p - 4*numNodes x 4*numNodes
            
            #Defined p results
            nodes = discMesh['nodes']
            size = np.shape(nodes)[0] 
            
            #Acoustic pressure
            p_a = p[0:size]
            p_array[:,f] = p_a.flatten()
            
            #Thermal pressure
            p_h = -p_a*conf['tau_a']/conf['tau_h']
            
            #Velocity
            v_x = p[size:size*2]
            v_y = p[size*2:size*3]
            v_z = p[size*3:size*4]
            
            p_AN,v_nvAN, v_tvAN = SphereFirstOrder(conf,discMesh['numNodes'],np.arccos(nodes[:,2]/conf['radius']))
            print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!") 
        # checks
        #rowSum_H = np.sum(H,axis=1) # should be nearly 0 for f=0Hz
        #rowSum_E = np.sum(E,axis=1) # should be nearly 0 for f=0Hz
        
##### PROCESSING: FIELD POINT EVALUATION ###################################### 
    
    if evaluateFieldPoints: 
           
        # create or load field points
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled spherical line/grid
        numFP, FPcoord = createSphericalFieldPoints(conf,0.05*conf['radius'])
        # use nodes of continous mesh or it prior calculated center nodes as field points
        #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint'] # use continous element center points as fieldpoints to visualize boundary solution
        
        # load extra mesh file for field points
        #fpMesh = readMesh(fpGeometry,conf['intExt'])
        #fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        savemat('FPcoord.mat',{'FPcoord':FPcoord}) 
        # initialize solution array
        p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
        
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            if answer == 'y':
                #k = conf['k_a']
                #c = conf['c']
                #rho = conf['rho']
                #sk = -1j*rho*c*k
                k = conf['k']
                sk = conf['sk']
                vs = vs
                g,h,c0 = matrixAssembly(k,conf,discMesh,contMesh,numFP,FPcoord,integrateSingular)      
                g = sk*g
                p_fp = np.matmul(h,p_a)+ np.matmul(g,vs)
                p_fp = p_fp/c0.T
            elif answer == 'n':
                k = conf['k']
                sk = conf['sk']
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                g,h,c0 = matrixAssembly(k,conf,discMesh,contMesh,numFP,FPcoord,integrateSingular)
                g = sk*g
            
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
    
        numFP, FPcoord = createSphericalFieldPoints(conf,0.05*conf['radius'])
        # get unique coordinate and according index for analytic validation
        theta,radii,numAnPts = samplePolarCoords(conf,0.05*conf['radius'])
        
        # initialize solution array
        p_analytic_array = np.zeros ((numAnPts,len(conf['freqList'])),dtype=complex)
        #p_analytic_array = np.zeros ((1,len(conf['freqList'])),dtype=float)
    
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            if answer == 'y':
                k = conf['k_a']
            elif answer == 'n':
                k = conf['k']
            # calculate analytic acoustic sound pressure
            p_analytic = pulsatingSphereRadiation(answer,k,conf,theta,radii,numAnPts,4)
            #p_analytic = pulsatingSphereSurf_abs(conf)
            #p_analytic,_,_= SphereFirstOrder(conf,numAnPts,np.arccos(1/radii))
            #p_analytic = p_analytic*np.exp(1j*k*(radii-radii[0])) 
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0]
            except IndexError: p_analytic_array[:,f] = p_analytic
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
            
           
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        eps, epsRel = discreteErrorNorm(p_analytic_array,p_fp_array,conf['errorNorm']) # compare fieldpoint and analytic solution (e.g. sphere radiation on line)
        #eps2, epsRel2 = discreteErrorNorm(p_array[:,f],p_AN,conf['errorNorm'])
        #eps, epsRel = discreteErrorNorm(p_analytic_array,p_array[evalIdx,:],conf['errorNorm']) # compare boundary and analytic solution (e.g. unique coords on duct side)
        #eps, epsRel = discreteErrorNorm(p_analytic_array,np.mean(np.absolute(p_array), axis=0)[None,:],conf['errorNorm']) # compare mean value of boundary solution to analytical solution (e.g. surface pressure on sphere)
        
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: 
            errorFreqPlot(conf['freqList'],eps,epsRel)  
    vecn,vect1,vect2,vect_s = Errorsphere(discMesh,size,p_a,v_x,v_y,v_z,p_AN,v_nvAN,v_tvAN)
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementShape'],True,False,True,70,0.25) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,True,70,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn

    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        #Save data as separate mat files
        savemat('p_AN.mat',{'p_AN':p_AN})
        savemat('p_a.mat',{'p_a':p_a})
        savemat('p_fp_array.mat',{'p_fp_array':p_fp_array}) 
        savemat('p_analytic_array.mat',{'p_analytic_array':p_analytic_array})  
        savemat('p_h.mat',{'p_h':p_h}) 
        savemat('v_v.mat',{'v_x':v_x,
                           'v_y': v_y,
                           'v_z': v_z
                           })  
        
        # plotting calls   
        #coordPlotFP(conf,FPcoord.T,conf['constCoord'])
        valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'])
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.imag,conf['constCoord'],-45)
        singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array.T)
        plotsurface(discMesh,p_a,conf,p_fp_array,p_AN, v_nvAN, v_tvAN,vecn,vect_s)
##### POSTPROCESSING: EXPORT ##################################################
    
    #wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
   
    #if saveResults:    
        #np.save(exportName+".npy", wd_dict)
        #savemat (exportName+".mat",wd_dict)
    
    if exportResults:
        vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,'Acoustic_pressure') # export fieldpoint results in continous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,'Exterior') # export fieldpoint results in continous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_DiscBoundaryValues(conf,discMesh,p_a,'Acoustic_pressure_disc')
        vtkExport_CellBoundaryValues(contMesh,p_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinous geometry
        #vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        #vtkExport_velocity(discMesh,vs_n1,vs_t11,vs_t21,'BC',conf,N,T1,T2)# export BC velocity
        vtkExport_velocity(discMesh,vs_n,vs_t1,vs_t2,'BC',conf,N,T1,T2)# export BC velocity
        vtkExport_V_velocity(discMesh,conf,vecn,vect1,vect2,N,T1,T2)
        vtkExport_Locvector(discMesh,conf,N,T1,T2)
        
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    #import cProfile
    BEM3D()
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
