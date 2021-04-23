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
    Lossy = False
    integrateSingular = True
    evaluateFieldPoints, fpGeometry = False , '....stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = False, True, 'testSphere'
    evaluateAnalytic = False
    evaluateError, plotError = False, False
    plotMesh = True
    plotResults = False
    plotSurface = True
    plotSurface2 = False
  
    # package / function imports
    from configFunctions import materialProp, freqDependConfig, configSphere
    from auxiliaryFunctions import shiftIntoSameOrigin, createSphericalFieldPoints, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly, matrixAssemblyLossy
    from lossymatrices import DT1_DT2_matrices, get_globalvectors, corresponding_matrix, unity_vector, transGlobtoLoc
    if evaluateAnalytic: from analytic import pulsatingSphereRadiation, pulsatingSphereSurf_abs
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
    if evaluateError: from errorMeasures import discreteErrorNorm
    
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.io import savemat
    #import timeit
    # To check the time. See : https://stackoverflow.com/questions/5622976/how-do-you-calculate-program-run-time-in-python
    #start = timeit.default_timer()

    #stop = timeit.default_timer()
    #print('Time: ', stop - start)  

  
    # load frequency independend model configurations
    conf = configSphere()
    
    # add material properties (lossless and lossy parameters) to conf
    materialProp(conf,Lossy)
        
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
         
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes']) # depending on useCoordOrTagBC in configSphere() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
    
##### PROCESSING: BOUNDARY SOLUTION ###########################################
    
    # initialize solution array
    p_array = np.zeros((discMesh['numNodes'],len(conf['freqList'])),dtype=complex)
    
    for f in range(len(conf['freqList'])): # frequency loop
    
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
        # add frequency dependend variables to conf (with or without lossy parameters)
        freqDependConfig(conf,f,Lossy)
        
        if Lossy:
            # initialize, calculate and assemble global system lossy matrices
            G_a,H_a,G_h,H_h,G_v,H_v,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)
            H_a += np.diag(c0[0]) # add the integral free term
            H_h += np.diag(c0[0]) # add the integral free term
            H_v += np.diag(c0[0]) # add the integral free term
            
            # inverse of matrices
            G_ainv = np.linalg.inv(G_a)
            G_hinv = np.linalg.inv(G_h)
            G_vinv = np.linalg.inv(G_v)
                    
            # Vectors
            nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = get_globalvectors(discMesh) # global coordinates in global coordinates of each nodal vector
            unity = unity_vector(np.shape(nx)[0]) # vector unity. Size : n*1 
            
            # useful matrices and coefficients
            G_vinvH_v = np.matmul(G_vinv,H_v)
            Diag_nx = corresponding_matrix(nx)
            Diag_ny = corresponding_matrix(ny)
            Diag_nz = corresponding_matrix(nz)
            Diag_t1x = corresponding_matrix(t1x)
            Diag_t1y = corresponding_matrix(t1y)
            Diag_t1z = corresponding_matrix(t1z)
            Diag_t2x = corresponding_matrix(t2x)
            Diag_t2y = corresponding_matrix(t2y)
            Diag_t2z = corresponding_matrix(t2z)
            phi_a = conf['phi_a']
            phi_h = conf['phi_h']
            tau_a = conf['tau_a']
            tau_h = conf['tau_h']
            
            # tangential matrices
            DT1,DT2 = DT1_DT2_matrices(conf, contMesh, discMesh)
                        
            # equation about the divergence
            div_pa = np.zeros(np.shape(G_a)) # the acoustic pressure is not present in the divergence equation
            div_vx = (nx*unity).T*G_vinvH_v + (t1x*unity).T*DT1 + (t2x*unity).T*DT2
            div_vy = (ny*unity).T*G_vinvH_v + (t1y*unity).T*DT1 + (t2y*unity).T*DT2
            div_vz = (nz*unity).T*G_vinvH_v + (t1z*unity).T*DT1 + (t2z*unity).T*DT2

            div_eq = np.hstack((div_pa,div_vx,div_vy,div_vz))
            
            # no slip condition in t1 direction
            vboundt1_pa = (phi_a - tau_a/tau_h*phi_h)*DT1
            vboundt1_vx = Diag_t1x
            vboundt1_vy = Diag_t1y
            vboundt1_vz = Diag_t1z
            
            vboundt1 = np.hstack((vboundt1_pa,vboundt1_vx,vboundt1_vy,vboundt1_vz))
            
            # no slip condition in t2 direction
            vboundt2_pa = (phi_a - tau_a/tau_h*phi_h)*DT2
            vboundt2_vx = Diag_t2x
            vboundt2_vy = Diag_t2y
            vboundt2_vz = Diag_t2z

            vboundt2 = np.hstack((vboundt2_pa,vboundt2_vx,vboundt2_vy,vboundt2_vz))
            
            # No slip condition in n direction
            vboundn_pa = phi_a * np.matmul(G_ainv,H_a) - phi_h*tau_a/tau_h*np.matmul(G_hinv,H_h)
            vboundn_vx = Diag_nx
            vboundn_vy = Diag_ny
            vboundn_vz = Diag_nz
            
            vboundn = np.hstack((vboundn_pa,vboundn_vx,vboundn_vy,vboundn_vz))
            
            # Final matrix
            A = np.vstack((div_eq,vboundt1,vboundt2,vboundn))
            
            # Boundary Condition
            vz = 10**(-2)*np.ones(np.shape(G_a)[0]) # sphere oscillating as a whole along z axis
            vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,0,0,vz) # corresponding vectors in local system
            div_bound = np.zeros(np.shape(G_a)[0])
            
            b = np.vstack((div_bound[:,None],vect1[:,None],vect2[:,None],vecn[:,None]))
            sol = np.linalg.solve(A,b)

        else:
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
        #rowSum_H = np.sum(H,axis=1) # should be nearly 0 for f=0Hz
        #rowSum_E = np.sum(E,axis=1) # should be nearly 0 for f=0Hz
        
##### PROCESSING: FIELD POINT EVALUATION ######################################

    if plotSurface:
        # parameter for the plot
        size = np.shape(G_a)[0]
        nodes = discMesh['nodes']
        
        # computation of theta with the help of cartesian coordinates
        theta = np.arccos(nodes[:,2]/np.sqrt(nodes[:,0]**2+nodes[:,1]**2+nodes[:,2]**2))*180/np.pi
        
        # extract acoustic pressure and global viscous velocity
        p_a = np.squeeze(sol[0:size,:],axis=1)
        v_x = np.squeeze(sol[size:size*2,:],axis=1)
        v_y = np.squeeze(sol[size*2:size*3,:],axis=1)
        v_z = np.squeeze(sol[size*3:size*4,:],axis=1)
        
        # computation of the local viscous vectors
        vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,v_x,v_y,v_z)
       
        # plot of acoustic pressure
        plt.figure(0)
        plt.scatter(theta,np.real(p_a))
        plt.xlabel('Angle, deg.')
        plt.ylabel('Acoustic pressure, Pa')
        
        # plot of tangential viscous velocity
        plt.figure(1)
        plt.scatter(theta,np.linalg.norm(vect1[:,None]+vect2[:,None],axis=1))
        plt.xlabel('Angle, deg.')
        plt.ylabel('Tangential viscous velocity, m/s')
        
        # plot of normal viscous velocity
        plt.figure(2)
        plt.scatter(theta,np.linalg.norm(vecn[:,None],axis=1))
        plt.xlabel('Angle, deg.')
        plt.ylabel('Normal viscous velocity, m/s')

        
    # if plotSurface2:
    #     p_a = np.squeeze(sol[0:216,:],axis=1)
    #     theta = np.arange(0,180,10)
    #     numFP = len(theta)
    #     p_fp_array = np.zeros((numFP,1),dtype=complex)
    #     x = 1*np.cos(theta)
    #     y = 1*np.sin(theta)
    #     z = np.zeros((np.shape(theta)[0],))
    #     FPcoord = np.hstack((x[:,None],y[:,None],z[:,None]))
    #     freqDependConfig(conf,f,Lossy)
    #     g_a,h_a,g_h,h_h,g_v,h_v,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,numFP,FPcoord,True)
    #     p_fp = np.matmul(np.matmul(g_a,np.matmul(G_ainv,H_a))-h_a,p_a[:,None]) #np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_array[:,f][:,None])
    #     p_fp = p_fp/c0.T 
    #     p_fp_array[:,0] = p_fp[:,0]
        
    #     return theta,p_fp[:,0],p_fp_array
        
    if evaluateFieldPoints: 
           
        # create or load field points
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled spherical line/grid
        #numFP, FPcoord = createSphericalFieldPoints(conf,0.05*conf['radius'])
        
        # use nodes of continous mesh or it prior calculated center nodes as field points
        #numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint'] # use continous element center points as fieldpoints to visualize boundary solution
        #numFP, FPcoord = discMesh['numNodPerEl'], discMesh['nodes']
        
        # load extra mesh file for field points
        #fpMesh = readMesh(fpGeometry,conf['intExt'])
        #fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        
        # initialize solution array
        p_fp_array = np.zeros((numFP,len(conf['freqList'])),dtype=complex)
        
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f,Lossy)
                     
            # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
            g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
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
    
        # get unique coordinate and according index for analytic validation
        theta,radii,numAnPts = samplePolarCoords(conf,0.05*conf['radius'])
        
        # initialize solution array
        p_analytic_array = np.zeros ((numAnPts,len(conf['freqList'])),dtype=complex)
        #p_analytic_array = np.zeros ((1,len(conf['freqList'])),dtype=float)
    
        for f in range(len(conf['freqList'])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f,Lossy)
            
            # calculate analytic acoustic sound pressure
            #p_analytic = pulsatingSphereRadiation(conf,theta,radii,numAnPts,4)
            p_analytic = pulsatingSphereSurf_abs(conf)
            
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0]
            except IndexError: p_analytic_array[:,f] = p_analytic
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        
        #eps, epsRel = discreteErrorNorm(p_analytic_array,p_fp_array,conf['errorNorm']) # compare fieldpoint and analytic solution (e.g. sphere radiation on line)
        eps, epsRel = discreteErrorNorm(p_analytic_array,p_array[0,:],conf['errorNorm']) # compare boundary and analytic solution (e.g. unique coords on duct side)
        #eps, epsRel = discreteErrorNorm(p_analytic_array,np.mean(np.absolute(p_array), axis=0)[None,:],conf['errorNorm']) # compare mean value of boundary solution to analytical solution (e.g. surface pressure on sphere)
        
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: errorFreqPlot(conf['freqList'],eps,epsRel)   
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementShape'],True,False,False,True,70,0.25) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,True,70,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn

    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        # plotting calls   
        coordPlotFP(conf,FPcoord.T,conf['constCoord'])
        #valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'])
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.real,conf['constCoord'],-45)
        #singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array.T)
        
##### POSTPROCESSING: EXPORT ##################################################
    
    wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
   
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
        
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    #import cProfile
    BEM3D()
    #testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
