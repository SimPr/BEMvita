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
    
    # main options (rest in configFunctions.py)
    integrateSingular = True
    lossy = True
    iterativeSolvers = False
    evaluateFieldPoints, fpGeometry = False , '....stl' # optionally use additional mesh file as field points
    exportResults, saveResults, exportName = True, False, 'testSphere'
    evaluateAnalytic = True
    evaluateError, plotError = False, True
    plotMesh = False
    plotResults = True
    plotSurface = True
  
    # package / function imports
    from configFunctions import materialProp, freqDependConfig, configSphere
    from auxiliaryFunctions import shiftIntoSameOrigin, createSphericalFieldPoints, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords, pointsSurfaceSphere
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly, matrixAssemblyLossy
    from lossymatrices import DT1_DT2_matrices, get_globalvectors, corresponding_matrix, transGlobtoLoc
    if evaluateAnalytic: from analytic import pulsatingSphereRadiation, pulsatingSphereSurf_abs, oscillatingSphere
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP, plotResultsSurfaceLossy, plotResultsSurfaceLossless
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry, vtkExport_nodalVec, vtkExport_BC
    if evaluateError: from errorMeasures import discreteErrorNorm
    
    import os
    import numpy as np
    import scipy.sparse.linalg
    from scipy.io import savemat
    from scipy import sparse
    from scipy.sparse import diags, dok_matrix
    from scipy.linalg import lstsq
    from scipy.sparse.linalg import cgs
    from timeit import default_timer as timer 

    # load frequency independend model configurations
    conf = configSphere()
    
    # add material properties (lossless and lossy parameters) to conf
    materialProp(conf,lossy)
        
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
         
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes']) # depending on useCoordOrTagBC in configSphere() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
  
    # store the lossy matrices on the hard disk
    if lossy:
        # Create target Directory if non existent
        dirName = 'matrices'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
            print("The directory" , dirName ,  "is now created.")
        else:    
            print("The directory" , dirName ,  "already exists.")
                         
  
##### PROCESSING: BOUNDARY SOLUTION ###########################################

    # number of discontinuous nodes
    numNodes = discMesh['numNodes']
    
    # number of frequencies under study
    numFreq = len(conf['freqList'])
    
    # initialize pressure array    
    p_array = dok_matrix((numNodes,numFreq),dtype=np.complex64) # acoustic pressure
    
    if lossy: #if losses are considered
        # intiliaze thermal pressure and global velocity arrays
        ph_array = dok_matrix((numNodes,numFreq),dtype=np.complex64) # thermal pressure
        vx_array = dok_matrix((numNodes,numFreq),dtype=np.complex64) # global velocity in x direction
        vy_array = dok_matrix((numNodes,numFreq),dtype=np.complex64) # global velocity in y direction
        vz_array = dok_matrix((numNodes,numFreq),dtype=np.complex64) # global velocity in z direction
        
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
    
    for f in range(numFreq): # frequency loop
    
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
        # add frequency dependend variables to conf (with or without lossy parameters)
        freqDependConfig(conf,f,lossy)
       
        if lossy:
            # initialize, calculate and assemble global system lossy matrices
            G_a,H_a,G_h,H_h,G_v,H_v,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)                        
            H_a += diags(c0[0],0) # add the integral free term
            H_h += diags(c0[0],0) # add the integral free term
            H_v += diags(c0[0],0) # add the integral free term
            
            # size parameter
            s = np.shape(G_a)
            
            # lossy coefficients
            phi_a = conf['phi_a']
            phi_h = conf['phi_h']
            tau_a = conf['tau_a']
            tau_h = conf['tau_h']
            
            # parameter
            coef = phi_a - tau_a/tau_h*phi_h
            coef1 = phi_h*tau_a/tau_h
            
            # initialize matrices for equations and write it on the hard disk
            A = np.memmap('./matrices/A.mymemmap', dtype='complex64', mode='w+', shape=(4*s[0],4*s[1]))
            if iterativeSolvers:
                G_ainvH_a = np.memmap('./matrices/G_ainvH_a.mymemmap', dtype='complex64', mode='w+', shape=(s[0],s[1]))
                G_vinvH_v = np.memmap('./matrices/G_vinvH_v.mymemmap', dtype='complex64', mode='w+', shape=(s[0],s[1]))
                G_hinvH_h = np.memmap('./matrices/G_hinvH_h.mymemmap', dtype='complex64', mode='w+', shape=(s[0],s[1]))
            
            # velocity for oscillating sphere boundary condition
            v0 = 10**(-2)
                                                 
            # tangential matrices
            DT1, DT2 = DT1_DT2_matrices(conf, contMesh, discMesh)
            
            # Use direct solvers to compute the inverses
            if not iterativeSolvers:
                # computation of the inverse of matrices. try to avoid to compute inverse of matrix directly, 
                # this is too expensive (when matrices are huge)
                G_hinvH_h = scipy.sparse.linalg.spsolve(G_h,H_h)
                # delete useless matrices
                del G_h, H_h
                G_vinvH_v = scipy.sparse.linalg.spsolve(G_v,H_v)
                # delete useless matrices
                del G_v, H_v
                G_ainvH_a = lstsq(G_a,H_a,cond=None,overwrite_a=True,overwrite_b=True,check_finite=False,lapack_driver='gelss')[0]
                # delete useless matrices
                del G_a, H_a
            
            ### assembly of matrix for equation
            if iterativeSolvers:
                for j in range(s[0]):                
                    # Use iterative solvers to compute the inverses
                        # computation of the inverse of matrices. try to avoid to compute inverse of matrix directly, 
                        # this is too expensive (when matrices are huge)
                        G_ainvH_a[:,j] = cgs(G_a,H_a[:,j],x0=None,tol=1e-4)[0]
                        G_vinvH_v[:,j] = cgs(G_v,H_v[:,j].toarray(),x0=None,tol=1e-4)[0]
                        G_hinvH_h[:,j] = cgs(G_h,H_h[:,j].toarray(),x0=None,tol=1e-4)[0]
                        
                        # divergence equation for unknown v_vx
                        A[0*s[0]:1*s[0],j+s[0]] = G_vinvH_v[:,j]*nx + DT1.toarray()[:,j]*t1x + DT2.toarray()[:,j]*t2x
                        # divergence equation for unknown v_vy
                        A[0*s[0]:1*s[0],j+2*s[0]] = G_vinvH_v[:,j]*ny + DT1.toarray()[:,j]*t1y + DT2.toarray()[:,j]*t2y
                        # divergence equation for unknown v_vz
                        A[0*s[0]:1*s[0],j+3*s[0]] = G_vinvH_v[:,j]*nz + DT1.toarray()[:,j]*t1z + DT2.toarray()[:,j]*t2z
                        # no slip condition for unknown p_a
                        A[3*s[0]:4*s[0],j] = phi_a*G_ainvH_a[:,j] - phi_h*tau_a/tau_h*G_hinvH_h[:,j]    
  
                del G_a,H_a,G_h,H_h,G_v,H_v
            else:
                for j,h in zip(*(G_vinvH_v+DT1+DT2).nonzero()):
                        # divergence equation for unknown v_vx                   
                        A[j,s[0]+h] = G_vinvH_v[j,h]*nx[j] + DT1[j,h]*t1x[j] + DT2[j,h]*t2x[j]
                        # divergence equation for unknown v_vy
                        A[j,2*s[0]+h] = G_vinvH_v[j,h]*ny[j] + DT1[j,h]*t1y[j] + DT2[j,h]*t2y[j]
                        # divergence equation for unknown v_vz
                        A[j,3*s[0]+h] = G_vinvH_v[j,h]*nz[j] + DT1[j,h]*t1z[j] + DT2[j,h]*t2z[j]
                        
                        # no slip condition in t1 direction for unknown p_a
                        A[s[0]+j,h] = coef*DT1[j,h]
                        A[2*s[0]+j,h] = coef*DT2[j,h]
                        
                        # no slip condition for unknown p_a -> second part
                        A[3*s[0]+j,h] = - coef1*G_hinvH_h[j,h]
                        
                        if j==h: 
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
                
                del Diag_t1x, Diag_t1y, Diag_t1z, Diag_t2x, Diag_t2y, Diag_t2z, Diag_nx, Diag_ny, Diag_nz
                del DT1, DT2
                del G_vinvH_v,G_hinvH_h
                
                for j in range(s[0]):
                        # no slip condition for unknown p_a
                        A[3*s[0]+j,0:s[0]] += phi_a*G_ainvH_a[j,:]
    
                # delete useless matrices    
                del G_ainvH_a
                              
            # Initialize boundary vector. It is written on the hard disk
            b = np.memmap('./matrices/b.mymemmap', dtype='complex', mode='w+', shape=(4*s[0],1))
            
            # Boundary condition for oscillating sphere
            b[s[0]:2*s[0],0] = v0*t1z
            b[2*s[0]:3*s[0],0] = v0*t2z
            b[3*s[0]:4*s[0],0] = v0*nz
            
            # solve BEM lossy equations
            # convert format for scipy solver 
            sol = scipy.sparse.linalg.spsolve(sparse.csr_matrix(A),b)

            # delete useless matrices
            del A,b
                
            # extract acoustic pressure and global viscous velocity for each frequency
            p_array[:,f] = sol[0:numNodes]
            vx_array[:,f] = sol[numNodes:numNodes*2]
            vy_array[:,f] = sol[numNodes*2:numNodes*3]
            vz_array[:,f] = sol[numNodes*3:numNodes*4]
            
            # delete useless vector
            del sol
            
            # compute thermal pressure
            ph_array[:,f] = -tau_a/tau_h*p_array[:,f]
            
            # convert sparse matrices into numpy array (for post processing)
            p_array = p_array.toarray()
            ph_array = ph_array.toarray()
            vx_array = vx_array.toarray()
            vy_array = vy_array.toarray()
            vz_array = vz_array.toarray()

        else:
            # initialize Robin boundary condition and fill in vector entries
            vs = np.zeros((numNodes,1),dtype=float) 
            Y = np.zeros((1,numNodes),dtype=float)
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            Y[0,admIdx] = conf['YBC'] 
            Y = np.diag(Y[0]) # diagonal matrix for admittance
        
            # initialize, calculate and assemble global system matrices
            G,H,c0 = matrixAssembly(conf,discMesh,contMesh,numNodes,discMesh['nodes'],integrateSingular)
            G = conf['sk']*G
            H += np.diag(c0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)

            # solve BEM equation: (H-GY)p = Gvs
            b = np.matmul(G,vs) # multiplication (otherwise elementwise)
            A = H - np.matmul(G,Y)  
    
            p = np.linalg.solve(A,b)
        
            # save results
            p_array[:,f] = p[:,0]
            
            # convert matrix
            p_array = p_array.toarray()
            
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
        #numFP, FPcoord = discMesh['numNodPerEl'], discMesh['nodes']
        
        # load extra mesh file for field points
        #fpMesh = readMesh(fpGeometry,conf['intExt'])
        #fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        #numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
        
        # initialize solution array
        p_fp_array = np.zeros((numFP,numFreq),dtype=complex)
        
        for f in range(numFreq): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f,lossy)
             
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

        if plotSurface and lossy: # plotting on the surface only in the case of losses
            # get theta angle corresponding to surface nodes and 'ideal' radius
            theta, radii = pointsSurfaceSphere(conf,discMesh)
            numPts = np.shape(theta)[0]
        else:
            # get unique coordinate and according index for analytic validation
            theta,radii,numAnPts = samplePolarCoords(conf,0.05*conf['radius'])
            
        # initialize solution array
        if plotSurface and lossy: # plotting on the surface only in case of losses
            p_analytic_array = np.zeros((numPts,numFreq),dtype=complex)
            ph_analytic_array = np.zeros((numPts,numFreq),dtype=complex)
            v_t_analytic_array = np.zeros((numPts,numFreq),dtype=complex)
            v_n_analytic_array = np.zeros((numPts,numFreq),dtype=complex)
        else:
            p_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
            
        #p_analytic_array = np.zeros ((numNodes,numFreq),dtype=float)
        #p_analytic_array = np.zeros((1,numFreq),dtype=float)    
    
        for f in range(numFreq): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f,lossy)
            
            # calculate analytic acoustic sound pressure
            if plotSurface and lossy:
                p_analytic,v_t_analytic,v_n_analytic = oscillatingSphere(conf,discMesh,v0,theta,radii,plotSurface,lossy)
                ph_analytic = -(tau_a/tau_h)*p_analytic
            else:
                p_analytic = pulsatingSphereRadiation(conf,theta,radii,numAnPts,4)
                
            #p_analytic = pulsatingSphereSurf_abs(conf)
            
            # save results
            try: p_analytic_array[:,f] = p_analytic[:,0] 
            except IndexError: p_analytic_array[:,f] = p_analytic 
            if plotSurface and lossy:
                try: ph_analytic_array[:,f] = ph_analytic[:,0] 
                except IndexError: ph_analytic_array[:,f] = ph_analytic                
                try: v_t_analytic_array[:,f] = v_t_analytic[:,0]
                except IndexError: v_t_analytic_array[:,f] = v_t_analytic
                try: v_n_analytic_array[:,f] = v_n_analytic[:,0]
                except IndexError: v_n_analytic_array[:,f] = v_n_analytic
                
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: # define solution array anyways to avoid errors in plotting calls 
        p_analytic_array = 0, 
        ph_analytic_array = 0, 
        v_t_analytic_array = 0, 
        v_n_analytic_array = 0   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:        
        if lossy:
            # acoustic pressure
            eps, epsRel = discreteErrorNorm(p_analytic_array,p_array,conf['errorNorm']) # compare boundary and analytic solution (e.g. unique coords on duct side)
            print("Absolute and relative L2 error for the acoustic pressure: "+ str(eps)+", "+str(epsRel)) 
            
            # tangential and norma viscous velocity
            vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,vx_array[:,f],vy_array[:,f],vz_array[:,f])
            eps_v_t, epsRel_v_t = discreteErrorNorm(np.abs(v_t_analytic_array),np.abs(np.sqrt(vect1[:,None]**2+vect2[:,None]**2)),conf['errorNorm'])
            print("Absolute and relative L2 error for the tangential viscous velocity (magnitude): "+ str(eps_v_t)+", "+str(epsRel_v_t)) 

            eps_v_n, epsRel_v_n = discreteErrorNorm(np.abs(v_n_analytic_array),np.abs(vecn[:,None]),conf['errorNorm'])
            print("Absolute and relative L2 error for the normal viscous velocity (magnitude): "+ str(eps_v_n)+", "+str(epsRel_v_n)) 
        else:
            #eps, epsRel = discreteErrorNorm(p_analytic_array,p_fp_array,conf['errorNorm']) # compare fieldpoint and analytic solution (e.g. sphere radiation on line)
            eps, epsRel = discreteErrorNorm(p_analytic_array,p_array,conf['errorNorm']) # compare boundary and analytic solution (e.g. unique coords on duct side)
            #eps, epsRel = discreteErrorNorm(p_analytic_array,np.mean(np.absolute(p_array), axis=0)[None,:],conf['errorNorm']) # compare mean value of boundary solution to analytical solution (e.g. surface pressure on sphere)
            print("Absolute and relative L2 error for the acoustic pressure: "+ str(eps)+", "+str(epsRel)) 
        
        if plotError: 
            errorFreqPlot(conf['freqList'],eps,epsRel,'acoustic pressure')
            if lossy:
                errorFreqPlot(conf['freqList'],eps_v_t,epsRel_v_t, 'tangential viscous velocity')
                errorFreqPlot(conf['freqList'],eps_v_n,epsRel_v_n, 'normal viscous velocity')


        
##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
    
        contMeshPlot(contMesh,conf['elementShape'],True,False,False,True,70,0.25) # inputs: nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,False,True,70,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn

    if plotResults:
    
        # swap sign of real part to equal COMSOL solution (not sure if this is valid)
        #p_array = -np.conjugate(p_array)
        #p_fp_array = -np.conjugate(p_fp_array)
        
        # plotting calls
        
        if not lossy: # for the moment we assume that these functions are only needed for the lossless case
            coordPlotFP(conf,FPcoord.T,conf['constCoord'])
            valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'])
            #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.real,conf['constCoord'],-45)
            #singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array.T)
        
        if plotSurface:
            # computation of theta with the help of cartesian coordinates
            theta_surf,r = pointsSurfaceSphere(conf,discMesh)
            
            if lossy:
                plotResultsSurfaceLossy(conf, theta_surf, f, p_array, ph_array, vx_array, vy_array, vz_array, p_analytic_array, ph_analytic_array, v_t_analytic_array, v_n_analytic_array, nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z)
            else:
                plotResultsSurfaceLossless(f, theta_surf, p_array)

##### POSTPROCESSING: EXPORT ##################################################
      
    if saveResults:   
        wd_dict = {"G": G, "H": H, "Y": Y, "vs": vs, "conf": conf,"p": p_array,"p_analytic":p_analytic_array,"p_fp":p_fp_array,"eps":eps,"epsRel":epsRel}
        #np.save(exportName+".npy", wd_dict)
        savemat (exportName+".mat",wd_dict)
    
    if exportResults:
        
        # Create target Directory if non-existent
        dirName = 'out'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
            print("The directory" , dirName ,  "is now created.")
        else:    
            print("The directory" , dirName ,  "already exists.")
            
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_CellBoundaryValues(contMesh,p_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinous geometry
        if lossy:
            vtkExport_nodalVec(discMesh,conf,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z) # export nodal vectors for discontinuous nodes
            vtkExport_BC(discMesh,conf,v0,nz,t1z,t2z) # export BCs for oscillating sphere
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
