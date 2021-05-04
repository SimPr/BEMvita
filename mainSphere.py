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
    Lossy = True
    integrateSingular = True
    evaluateFieldPoints, fpGeometry = False , '....stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = False, False, 'testSphere'
    evaluateAnalytic = False
    evaluateError, plotError = False, False
    plotMesh = False
    plotResults = False
    plotSurface = True
  
    # package / function imports
    from configFunctions import materialProp, freqDependConfig, configSphere
    from auxiliaryFunctions import shiftIntoSameOrigin, createSphericalFieldPoints, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords, delete_rows_csr
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly, matrixAssemblyLossy
    from lossymatrices import DT1_DT2_matrices, get_globalvectors, corresponding_matrix, transGlobtoLoc
    if evaluateAnalytic: from analytic import pulsatingSphereRadiation, pulsatingSphereSurf_abs
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
    if evaluateError: from errorMeasures import discreteErrorNorm
    
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    import scipy.sparse.linalg
    from scipy.io import savemat
    from scipy import sparse
    from scipy.sparse import diags, dok_matrix
    from scipy.linalg import lstsq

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
  
    if Lossy:
        # Create target Directory if don't exist
        dirName = 'matrices'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
            print("The directory" , dirName ,  "is now created.")
        else:    
            print("The directory" , dirName ,  "already exists.")
  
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
            H_h += diags(c0[0],0) # add the integral free term
            H_v += diags(c0[0],0) # add the integral free term
                        
            # size parameter
            s = np.shape(G_a)
            
            # lossy coefficients
            phi_a = conf['phi_a']
            phi_h = conf['phi_h']
            tau_a = conf['tau_a']
            tau_h = conf['tau_h']
            
            # initialize matrix for equations
            A = np.memmap('./matrices/A.mymemmap', dtype='complex', mode='w+', shape=(4*s[0],4*s[1]))
            
            # velocity for oscillating sphere boundary condition
            v0 = 10**(-2)
            
            # inverse of matrix
            # try to avoid to compute inverse of matrix directly, this is too expensive (when matrices are huge)
            # here the product G_v^(-1)*H_v,G_a^(-1)*H_a and G_h^(-1)*H_h needs to be computed. 
            # Instead the solution of G*X=H is computed with dedicated iterative solvers
            G_vinvH_v = scipy.sparse.linalg.spsolve(G_v,H_v)
            G_hinvH_h = scipy.sparse.linalg.spsolve(G_h,H_h)
            G_ainvH_a = lstsq(G_a,H_a)[0]
            
            # delete useless matrices
            del G_a,H_a,G_h,H_h,G_v,H_v
                                      
            # vectors
            nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = get_globalvectors(discMesh) # global coordinates of each nodal vector

            # corresponding diagonal matrices of previously computed vectors
            Diag_nx = corresponding_matrix(nx)
            Diag_ny = corresponding_matrix(ny)
            Diag_nz = corresponding_matrix(nz)
            Diag_t1x = corresponding_matrix(t1x)
            Diag_t1y = corresponding_matrix(t1y)
            Diag_t1z = corresponding_matrix(t1z)
            Diag_t2x = corresponding_matrix(t2x)
            Diag_t2y = corresponding_matrix(t2y)
            Diag_t2z = corresponding_matrix(t2z)
            
            # tangential matrices
            DT1, DT2 = DT1_DT2_matrices(conf, contMesh, discMesh)

            ### assembly of matrix for equation
            for j in range(s[0]):
                # divergence equation for unknown v_vx
                A[j,1*s[0]:2*s[0]] = G_vinvH_v[j,:].toarray()*nx[j] + DT1[j,:].toarray()*t1x[j] + DT2[j,:].toarray()*t2x[j]
                # divergence equation for unknown v_vy
                A[j,2*s[0]:3*s[0]] = G_vinvH_v[j,:].toarray()*ny[j] + DT1[j,:].toarray()*t1y[j] + DT2[j,:].toarray()*t2y[j]
                # divergence equation for unknown v_vz
                A[j,3*s[0]:4*s[0]] = G_vinvH_v[j,:].toarray()*nz[j] + DT1[j,:].toarray()*t1z[j] + DT2[j,:].toarray()*t2z[j]
                # no slip condition for unknown p_a
                A[3*s[0]+j,0:s[0]] = phi_a*G_ainvH_a[j,:] - phi_h*tau_a/tau_h*G_hinvH_h[j,:].toarray()
                                
            # delete useless matrix
            del G_vinvH_v,G_hinvH_h,G_ainvH_a

            # no slip condition in t1 direction for unknown p_a
            for j,h in zip(*DT1.nonzero()):
                    A[s[0]+j,h] = (phi_a - tau_a/tau_h*phi_h)*DT1[j,h]
            
            # delete useless matrix
            del DT1
            
            # no slip condition in t2 direction for unknown p_a
            for j,h in zip(*DT2.nonzero()):
                    A[2*s[0]+j,h] = (phi_a - tau_a/tau_h*phi_h)*DT2[j,h]

            # delete useless matrix
            del DT2
    
            for j,h in zip(*Diag_t1x.nonzero()):
                        # no slip condition in t1 direction for unknown v_vx                           
                        A[s[0]+j,1*s[0]+h] = Diag_t1x[j,h]
                        # no slip condition in t1 direction for unknown v_vy
                        A[s[0]+j,2*s[0]+h] = Diag_t1y[j,h]
                        # no slip condition in t1 direction for unknown v_vz
                        A[s[0]+j,3*s[0]+h] = Diag_t1z[j,h]
                        
                        # no slip condition in t2 direction for unknown v_vx
                        A[2*s[0]+j,1*s[0]+h] = Diag_t2x[j,h]
                        # no slip condition in t2 direction for unknown v_vy
                        A[2*s[0]+j,2*s[0]+h] = Diag_t2y[j,h]
                        # no slip condition in t2 direction for unknown v_vz
                        A[2*s[0]+j,3*s[0]+h] = Diag_t2z[j,h]
                        
                        # no slip condition in n direction for unknown v_vx
                        A[3*s[0]+j,1*s[0]+h] = Diag_nx[j,h]
                        # no slip condition in n direction for unknown v_vy
                        A[3*s[0]+j,2*s[0]+h] = Diag_ny[j,h]
                        # no slip condition in n direction for unknown v_vz
                        A[3*s[0]+j,3*s[0]+h] = Diag_nz[j,h]
            
            # delete useless matrices
            del Diag_t1x, Diag_t1y, Diag_t1z, Diag_t2x, Diag_t2y, Diag_t2z, Diag_nx, Diag_ny, Diag_nz
                            
            # convert format for scipy solver
            A = sparse.csc_matrix(A)
                    
            # boundary condition for oscillating sphere
            b = np.memmap('./matrices/b.mymemmap', dtype='complex', mode='w+', shape=(4*s[0],1))
            b[s[0]:2*s[0],0] = v0*t1z
            b[2*s[0]:3*s[0],0] = v0*t2z
            b[3*s[0]:4*s[0],0] = v0*nz

            # solve BEM lossy equations
            sol = scipy.sparse.linalg.spsolve(A,b)
            
            # delete useless matrices
            del A,b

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
        
        # FOR LOSSY PROBLEM: Other formulation by blocks
        # for i in range(4):
            #if i==0:
                # A[0:s[0],1*s[0]:2*s[0]] = G_vinvH_v.multiply(nx[:,None]) + DT1.multiply(t1x[:,None]) + DT2.multiply(t2x[:,None])
                # A[0:s[0],2*s[0]:3*s[0]] = G_vinvH_v.multiply(ny[:,None]) + DT1.multiply(t1y[:,None]) + DT2.multiply(t2y[:,None])
                # A[0:s[0],3*s[0]:4*s[0]] = G_vinvH_v.multiply(nz[:,None]) + DT1.multiply(t1z[:,None]) + DT2.multiply(t2z[:,None])
            #elif i==1:                                                       
                #A[i*s[0]:(i+1)*s[0],0:s[0]] = (phi_a - tau_a/tau_h*phi_h)*DT1
                # A[i*s[0]:(i+1)*s[0],1*s[0]:2*s[0]] = Diag_t1x
                # A[i*s[0]:(i+1)*s[0],2*s[0]:3*s[0]] = Diag_t1y
                # A[i*s[0]:(i+1)*s[0],3*s[0]:4*s[0]] = Diag_t1z   
           #elif i==2:                                        
                # A[i*s[0]:(i+1)*s[0],0:s[0]] = (phi_a - tau_a/tau_h*phi_h)*DT2
                # A[i*s[0]:(i+1)*s[0],s[0]:2*s[0]] = Diag_t2x
                # A[i*s[0]:(i+1)*s[0],2*s[0]:3*s[0]] = Diag_t2y
                # A[i*s[0]:(i+1)*s[0],3*s[0]:4*s[0]] = Diag_t2z
           #else:   
            # A[3*s[0]:4*s[0],0:s[0]] = (phi_a - phi_h*tau_a/tau_h)*G_ainvH_a
            # A[i*s[0]:(i+1)*s[0],s[0]:2*s[0]] = Diag_nx 
            # A[i*s[0]:(i+1)*s[0],2*s[0]:3*s[0]] = Diag_ny
            # A[i*s[0]:(i+1)*s[0],3*s[0]:4*s[0]] = Diag_nz
        
##### PROCESSING: FIELD POINT EVALUATION ######################################

    if plotSurface:
        # parameter for the plot
        nodes = discMesh['nodes']
        size = np.shape(nodes)[0]
        
        
        # computation of theta with the help of cartesian coordinates
        theta = np.arccos(nodes[:,2]/np.sqrt(nodes[:,0]**2+nodes[:,1]**2+nodes[:,2]**2))*180/np.pi

        # extract acoustic pressure and global viscous velocity
        p_a = sol[0:size]
        v_x = sol[size:size*2]
        v_y = sol[size*2:size*3]
        v_z = sol[size*3:size*4]

        # computation of the local viscous vectors
        vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,v_x,v_y,v_z)

        # plot of acoustic pressure
        plt.figure(0)
        plt.scatter(theta,np.abs(p_a))
        plt.xlabel('Angle, deg.')
        plt.ylabel('Acoustic pressure, Pa')
        
        # plot of tangential viscous velocity
        plt.figure(1)
        plt.scatter(theta,np.abs(np.sqrt(vect1[:,None]**2+vect2[:,None]**2)))
        plt.xlabel('Angle, deg.')
        plt.ylabel('Tangential viscous velocity, m/s')
    
        # plot of normal viscous velocity
        plt.figure(2)
        plt.scatter(theta,np.abs(vecn[:,None]))
        plt.xlabel('Angle, deg.')
        plt.ylabel('Normal viscous velocity, m/s')
        
        
    if evaluateFieldPoints: 
           
        # create or load field points
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([0+0.01,0+0.01,0+0.01,1-0.01,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled spherical line/grid
        numFP, FPcoord = createSphericalFieldPoints(conf,0.05*conf['radius'])
        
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
    
    else: p_fp_array, FPcoord = np.array([[0]]),np.array([[0]]) # define solution array anyways to avoid errors in plotting calls        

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
            p_analytic = pulsatingSphereRadiation(conf,theta,radii,numAnPts,4)
            #p_analytic = pulsatingSphereSurf_abs(conf)
            
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0]
            except IndexError: p_analytic_array[:,f] = p_analytic
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: p_analytic_array = 0 # define solution array anyways to avoid errors in plotting calls   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:
        
        eps, epsRel = discreteErrorNorm(p_analytic_array,p_fp_array,conf['errorNorm']) # compare fieldpoint and analytic solution (e.g. sphere radiation on line)
        #eps, epsRel = discreteErrorNorm(p_analytic_array,p_array[0,:],conf['errorNorm']) # compare boundary and analytic solution (e.g. unique coords on duct side)
        #eps, epsRel = discreteErrorNorm(p_analytic_array,np.mean(np.absolute(p_array), axis=0)[None,:],conf['errorNorm']) # compare mean value of boundary solution to analytical solution (e.g. surface pressure on sphere)
        
        print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: errorFreqPlot(conf['freqList'],eps,epsRel)   
        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementShape'],True,False,False,True,70,0.25) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,False,True,70,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn

    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        # plotting calls   
        #coordPlotFP(conf,FPcoord.T,conf['constCoord'])
        valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'])
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.real,conf['constCoord'],-45)
        #singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array.T)
        
##### POSTPROCESSING: EXPORT ##################################################
      
    if saveResults:   
        wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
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
