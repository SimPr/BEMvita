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
    
    ######## Options for the simulation (rest in configFunctions.py) ##########
    # consideration of losses
    lossy = True
    
    # save matrices
    saveMatrices = True
    
    # type of the problem
    fourUnknowns = False # if True: Original formulation of the SFD-BEM is used (4 unknowns: Pressure + viscous velocity)
                         # if False: Alternative condensed formulation
                         
    if not fourUnknowns: # if the condensed formulation is used, choose if the velocity is computed or not
        computeVelocityOnSurface = True
    
    # integral option
    integrateSingular = True

    
    ######### Options for the post-processing and the plots ###################        
    # evaluation at field points
    evaluateFieldPoints, fpGeometry = True , 'SphereExtMesh_fine_roundBL.stl' # optionally use additional mesh file as field points

    # choice of points for the evaluation at field points
    if evaluateFieldPoints: # only ONE parameter is possible
        ManualPoints = False
        SurfacePoints = True
        SphericalPoints = False # sampled spherical line/grid -> the constant coordinate is chosen in configFunction
        CurrentMeshPoints = False
        AdditionalMeshPoints = False
    
    if lossy: # only useful if SphericalPoints is chosen
        plotVelocity = True # choose if you want to plot the velocity or not when losses are considered
                            # Remark: This is useful if one wants to check the lossy acoustic pressure in the far field (avoid an useless plot because the velocity will be equal to 0)
    else:
        plotVelocity = False
        
    # evaluation of analytical solution    
    evaluateAnalytic = True
    
    # evaluation and plot of the error
    if SurfacePoints == True:
        evaluateError, plotError = True, False
    else:
        evaluateError, plotError = False, False       
    
    # plotting functions
    plotMesh = False
    plotResults = True
    
    # export of the solution
    exportResults, saveResults, exportName = True, False, 'testSphere'


    ######### Packages used for the simulation ################################        
    from configFunctions import materialProp, freqDependConfig, configSphere
    from auxiliaryFunctions import shiftIntoSameOrigin, createSphericalFieldPoints, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords, pointsSurfaceSphere, transformationCartesianToSpherical, product_sparse_dense
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssembly, matrixAssemblyLossy
    from lossymatrices import DT1_DT2_matrices, get_globalvectors, corresponding_matrix, transGlobtoLoc
    from saveResults import saveAnalyticresults
    if evaluateAnalytic: from analytic import pulsatingSphereRadiation, pulsatingSphereSurf_abs, oscillatingSphere
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP, plotResultsSurfaceLossy, plotResultsSurfaceLossless, valuePlotFP_velocity
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry, vtkExport_nodalVec, vtkExport_BC,vtkExport_viscous_velocity, vtkExport_DiscBoundaryValues, vtkExport_ContNodesBoundaryValues_velocity
    if evaluateError: from errorMeasures import discreteErrorNorm
    
    import os
    import numpy as np
    import scipy.sparse.linalg
    from scipy.io import savemat
    from scipy import sparse
    from scipy.sparse import diags, dok_matrix
    from scipy.linalg import lstsq
    from scipy.sparse.linalg import cgs, gmres
    from scipy import linalg


    ######### Load properties used for the simulation #########################       
    # load frequency independend model configurations
    conf = configSphere()
    
    # add material properties (lossless and lossy parameters) to conf
    materialProp(conf,lossy)
        
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf,conf['testcase'],conf['intExt'])
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns disc
    
    # store the lossy matrices and solution on the hard disk
    if lossy:
        # Create target Directory if non existent
        dirName = 'matrices'
        dirName2 = 'solution'
        if not os.path.exists(dirName):
            os.mkdir(dirName)
            print("The directory" , dirName ,  "is now created.")
        else:    
            print("The directory" , dirName ,  "already exists.")
        
        if not os.path.exists(dirName2):
            os.mkdir(dirName2)
            print("The directory" , dirName2 ,  "is now created.")
        else:    
            print("The directory" , dirName2 ,  "already exists.")                        
  
##### PROCESSING: BOUNDARY SOLUTION ###########################################

    # number of discontinuous nodes
    numNodes = discMesh['numNodes']
    
    # number of frequencies under study
    numFreq = len(conf['freqList'])
    
    # initialize pressure array    
    p_array = np.memmap('./solution/acoustic_pressure.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numFreq)) # acoustic pressure
    
    if lossy: #if losses are considered
        # intiliaze thermal pressure and global velocity arrays
        ph_array = np.memmap('./solution/thermal_pressure.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numFreq)) # thermal pressure
        
        if computeVelocityOnSurface or fourUnknowns:
            vx_array = np.memmap('./solution/v_x.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numFreq)) # global velocity in x direction
            vy_array = np.memmap('./solution/v_y.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numFreq)) # global velocity in y direction
            vz_array = np.memmap('./solution/v_z.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numFreq)) # global velocity in z direction
        
        # vectors
        nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = get_globalvectors(discMesh) # global coordinates of each nodal vector
        
        if not fourUnknowns: # needed in the condensed formulation
            # corresponding diagonal matrices of the vectors
            Diag_nx = corresponding_matrix(nx)
            Diag_ny = corresponding_matrix(ny)
            Diag_nz = corresponding_matrix(nz)
            Diag_t1x = corresponding_matrix(t1x)
            Diag_t1y = corresponding_matrix(t1y)
            Diag_t1z = corresponding_matrix(t1z)
            Diag_t2x = corresponding_matrix(t2x)
            Diag_t2z = corresponding_matrix(t2z)
            
            # inverses of these matrices
            Inv_diag_t1x = corresponding_matrix(1./t1x)
            Inv_diag_nz = corresponding_matrix(1./nz)
    
    for f in range(numFreq): # frequency loop    
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        
        # add frequency dependend variables to conf (with or without lossy parameters)
        freqDependConfig(conf,f,lossy)
        
        #### FORMULATION WITH LOSSES ##########################################       
        if lossy: 
                       
            ######## Computation of the matrices ##############################
            # computation of lossy matrices
            G_a,H_a,G_h,H_h,G_v,H_v,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)                        
            
            # add the integral free term
            for i in range(numNodes): # add the integral free term for H_a
                H_a[i][i] += c0[0][i]            
            H_h += diags(c0[0],0) # add the integral free term for H_h          
            H_v += diags(c0[0],0) # add the integral free term for H_v   
            # delete useless vector
            del c0
            

            ######## Computation of inverses of matrices ######################
            if saveMatrices:
                # initialize lossy matrices for the inverse
                G_ainvH_a = np.memmap('./matrices/G_ainvH_a.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numNodes))
                G_vinvH_v_save = np.memmap('./matrices/G_vinvH_v.mymemmap', dtype='complex', mode='w+', shape=(numNodes,numNodes))
                G_hinvH_h_save = np.memmap('./matrices/G_hinvH_h.mymemmap', dtype='complex', mode='w+', shape=(numNodes,numNodes))                   
            
            # Thermal matrix
            G_hinvH_h = scipy.sparse.linalg.spsolve(G_h,H_h)
            # delete useless matrices
            del G_h, H_h            
            
            # Viscous matrix
            G_vinvH_v = scipy.sparse.linalg.spsolve(G_v,H_v)                        
            # delete useless matrices
            del G_v, H_v            
            
            # Acoustic matrix
            G_ainvH_a_temp = linalg.solve(G_a, H_a, sym_pos=False, lower=False, overwrite_a=True, overwrite_b=True, debug=None, check_finite=False) # One can use direct solver: np.linalg.solve(G_a,H_a) or iterative solver: lstsq(G_a,H_a,cond=None,overwrite_a=True,overwrite_b=True,check_finite=False)[0]
            # Save the inverses of matrices (useful if one doesn't want to compute once again the matrices)
            if saveMatrices: # copy the obtained matrix into the memmap array
                G_hinvH_h_save[:]=G_hinvH_h.A[:]
                G_vinvH_v_save[:]=G_vinvH_v.A[:]
                G_ainvH_a[:] = G_ainvH_a_temp[:] 
            else:
                G_ainvH_a = G_ainvH_a_temp            
            ### delete useless matrices
            del G_ainvH_a_temp
            del G_a, H_a
            
            
            ######## Useful coefficients for lossy simulations ################                        
            # lossy coefficients
            phi_a = conf['phi_a']
            phi_h = conf['phi_h']
            tau_a = conf['tau_a']
            tau_h = conf['tau_h']
            
            # parameters
            coef = phi_a - tau_a/tau_h*phi_h
            coef1 = phi_h*tau_a/tau_h
            
            
            ######## Boundary conditions for the oscillating sphere ###########            
            # velocity
            v0 = 10**(-2)
            
                         
            ######## Computation of the tangential derivatives ################                       
            # Tangential matrices: They contain the tangential derivatives of the interpolation functions
            DT1, DT2 = DT1_DT2_matrices(conf, contMesh, discMesh)
            
            
            ######## Choice between original and condensed formulations #######                        
            if fourUnknowns:  
                
                ######## Initialization of A and b matrices ###################
                # Initialize system matrix and write it on the hard disk
                A = np.memmap('./matrices/A_4unknown.mymemmap', dtype='complex64', mode='w+', shape=(4*numNodes,4*numNodes))
                # Initialize boundary vector. It is written on the hard disk
                b = np.memmap('./matrices/b.mymemmap', dtype='complex', mode='w+', shape=(4*numNodes,1)) 
                
                
                ######## Assembly of the system matrix called A ###############
                for j,h in zip(*(G_vinvH_v+DT1+DT2).nonzero()):
                        # divergence equation for unknown v_vx                   
                        A[j,numNodes+h] = G_vinvH_v[j,h]*nx[j] + DT1[j,h]*t1x[j] + DT2[j,h]*t2x[j]
                        # divergence equation for unknown v_vy
                        A[j,2*numNodes+h] = G_vinvH_v[j,h]*ny[j] + DT1[j,h]*t1y[j] + DT2[j,h]*t2y[j]
                        # divergence equation for unknown v_vz
                        A[j,3*numNodes+h] = G_vinvH_v[j,h]*nz[j] + DT1[j,h]*t1z[j] + DT2[j,h]*t2z[j]
                        
                        # no slip condition in t1 direction for unknown p_a
                        A[numNodes+j,h] = coef*DT1[j,h]
                        A[2*numNodes+j,h] = coef*DT2[j,h]
                        
                        # no slip condition for unknown p_a -> second part
                        A[3*numNodes+j,h] = - coef1*G_hinvH_h[j,h]
                        
                        if j==h: 
                            # no slip condition in t1 direction for unknown v_vx                           
                            A[numNodes+j,1*numNodes+h] = t1x[j]
                            # no slip condition in t1 direction for unknown v_vy
                            A[numNodes+j,2*numNodes+h] = t1y[j]
                            # no slip condition in t1 direction for unknown v_vz
                            A[numNodes+j,3*numNodes+h] = t1z[j]
                            
                            # no slip condition in t2 direction for unknown v_vx
                            A[2*numNodes+j,1*numNodes+h] = t2x[j]
                            # no slip condition in t2 direction for unknown v_vy
                            A[2*numNodes+j,2*numNodes+h] = t2y[j]
                            # no slip condition in t2 direction for unknown v_vz
                            A[2*numNodes+j,3*numNodes+h] = t2z[j]
                            
                            # no slip condition in n direction for unknown v_vx
                            A[3*numNodes+j,1*numNodes+h] = nx[j]
                            # no slip condition in n direction for unknown v_vy
                            A[3*numNodes+j,2*numNodes+h] = ny[j]
                            # no slip condition in n direction for unknown v_vz
                            A[3*numNodes+j,3*numNodes+h] = nz[j]
                # delete useless matrices    
                del DT1, DT2
                
                # Complete A with the no slip condition for unknown p_a                    
                for j in range(numNodes):
                        A[3*numNodes+j,0:numNodes] += phi_a*G_ainvH_a[j,:]
                        
                
                ######## Assembly of the (right hand side) vector b ###########      
                # Boundary condition for oscillating sphere
                b[numNodes:2*numNodes,0] = v0*t1z
                b[2*numNodes:3*numNodes,0] = v0*t2z
                b[3*numNodes:4*numNodes,0] = v0*nz
                
                             
                ######## Computation of the solution (pressure + velocity) ####                
                # solve BEM lossy equations
                sol = scipy.sparse.linalg.spsolve(sparse.csr_matrix(A),b)    
                # delete useless matrices
                del A,b
                
                    
                ######## Extraction of the solution ###########################                 
                # extract acoustic pressure and global viscous velocity for each frequency
                p_array[:,f] = sol[0:numNodes]
                vx_array[:,f] = sol[numNodes:numNodes*2]
                vy_array[:,f] = sol[numNodes*2:numNodes*3]
                vz_array[:,f] = sol[numNodes*3:numNodes*4]              
                # delete useless vector
                del sol               
                # compute thermal pressure
                ph_array[:,f] = -tau_a/tau_h*p_array[:,f]
                            
            else:
                
                ######## Initialization of A and b matrices ###################                
                # Initialize system matrix and write it on the hard disk
                A = np.memmap('./matrices/A_1unknown.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numNodes))
                
                # Initialize boundary vector. It is written on the hard disk
                b = np.memmap('./matrices/b_1unknown.mymemmap', dtype='complex', mode='w+', shape=(numNodes,))
 
    
                ######## Creation of matrices of the divergence equation ######               
                # creation of the matrices that occur in the divergence equation
                Ax = dok_matrix((numNodes,numNodes), dtype=np.complex64)
                Ay = dok_matrix((numNodes,numNodes), dtype=np.complex64)
                Az = dok_matrix((numNodes,numNodes), dtype=np.complex64)                
                
                # loop over non-zeros elements
                for j,h in zip(*(G_vinvH_v).nonzero()):
                    Ax[j,h] = G_vinvH_v[j,h]*nx[j] + DT1[j,h]*t1x[j] + DT2[j,h]*t2x[j]
                    Ay[j,h] = G_vinvH_v[j,h]*ny[j] + DT1[j,h]*t1y[j] + DT2[j,h]*t2y[j]
                    Az[j,h] = G_vinvH_v[j,h]*nz[j] + DT1[j,h]*t1z[j] + DT2[j,h]*t2z[j]                
                
                # convert into csr format for more performance in arithmetic operations
                Ax = sparse.csr_matrix(Ax)
                Ay = sparse.csr_matrix(Ay)
                Az = sparse.csr_matrix(Az)
            
            
                ######## Creation of matrices needed for this formulation #####                        
                # intermediate sparse matrices
                DT1_DT2 = Diag_t1x @ DT2 - Diag_t2x @ DT1                
                Int_Mat_A_part1  = Az @ (coef * Inv_diag_t1x @ (Diag_t2z @ DT1_DT2 - Diag_nz @ Diag_nx @ DT1)) +  Ay @ (coef * ((Inv_diag_nz + Inv_diag_nz @ Diag_ny @ Inv_diag_t1x @ Diag_t2z) @ DT1_DT2 - Diag_ny @ Inv_diag_t1x @ Diag_nx @ DT1))                  
                Int_Mat_A_part1 += Ax @ (coef * (Inv_diag_t1x @ DT1 +  Inv_diag_t1x @ (- Diag_t1y @ ((Inv_diag_nz + Inv_diag_nz @ Diag_ny @ Inv_diag_t1x @ Diag_t2z) @ (Diag_t1x @ DT2 - Diag_t2x @ DT1))) + Inv_diag_t1x @ (- Diag_t1y @ (- Diag_ny @ Inv_diag_t1x @ Diag_nx @ DT1)) + Inv_diag_t1x @ (- Diag_t1z @ Inv_diag_t1x @ (Diag_t2z @ DT1_DT2 - Diag_nz @ Diag_nx @ DT1))))
                Int_Mat_A_part2 = Az @ Diag_nz + Ay @ Diag_ny + Ax @ Diag_nx
                Int_Mat_A_part3 = Int_Mat_A_part2 @ (- phi_h*tau_a/tau_h*G_hinvH_h)                             
                # delete useless matrix
                del DT1_DT2
                

                ######## Assembly of the system matrix called A ###############                
                # Computation that only involves sparse matrices
                for j,h in zip(*(Int_Mat_A_part1+Int_Mat_A_part3).nonzero()):
                    A[j,h] = Int_Mat_A_part1[j,h] + Int_Mat_A_part3[j,h]               
                # delete useless matrices
                del Int_Mat_A_part1, Int_Mat_A_part3
                
                # Contribution that only involves fully populated matrix
                product_sparse_dense(A, Int_Mat_A_part2, phi_a*G_ainvH_a) # perform the product Int_Mat @ (phi_a*G_ainvH_a) -> using @ leads to high consumption in RAM memory
                # delete useless matrix
                del Int_Mat_A_part2                

                
                ######## Assembly of the (right hand side) vector b ###########        
                # Boundary vectors
                v_b_t1 = v0*t1z
                v_b_t2 = v0*t2z
                v_b_n = v0*nz
                
                # vz contribution
                b += (Az @ (- Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx) @ v_b_t1 + Diag_t2z @ v_b_t2 + Diag_nz @ v_b_n))         
                # delete useless matrix
                del Az
                
                # vy contribution
                b += (Ay @ (- Inv_diag_nz @ (Diag_t2x + Diag_ny @ Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx)) @ v_b_t1 + Inv_diag_nz @ (Diag_t1x + Diag_ny @ Diag_t2z) @ v_b_t2 + Diag_ny @ v_b_n))              
                # delete useless matrix
                del Ay
                
                # vx contribution
                b += (Ax @ ((Inv_diag_t1x + Inv_diag_t1x @ Diag_t1y @ Inv_diag_nz @ (Diag_t2x + Diag_ny @ Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx))  + Inv_diag_t1x @ Diag_t1z @ Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx)) @ v_b_t1))
                b += (Ax @ (Inv_diag_t1x @ (-Diag_t1y @ Inv_diag_nz @ (Diag_t1x + Diag_ny @ Diag_t2z) - Diag_t1z @ Diag_t2z) @ v_b_t2))
                b += (Ax @ Diag_nx @ v_b_n)                 
                # delete useless matrices
                del Ax
                del Diag_nx, Diag_ny, Diag_nz, Diag_t1x, Diag_t1y, Diag_t1z, Diag_t2x, Diag_t2z
                del Inv_diag_nz, Inv_diag_t1x

                # correction of the dimension of b
                b = b[:,None]
                
                
                ######## Computation of the solution (pressure) ###############                
                sol = cgs(A,b, x0=None, tol=1e-6)[0]
                #sol = np.linalg.solve(A,b)
                #sol = gmres(A,b, x0=None, tol=1e-6, restart=100)[0]
                
                # delete useless matrices
                del A,b
  
    
                ######## Extraction of the solution (pressure) ################                 
                p_array[:,f] = sol[0:numNodes]               
                # delete useless vector
                del sol
                
                # compute thermal pressure
                ph_array[:,f] = -tau_a/tau_h*p_array[:,f]
                
                
                ######## Computation of the viscous velocity ##################                 
                if computeVelocityOnSurface:        
                    for j,h in zip(*(G_vinvH_v).nonzero()): #loop over non-zeros elements
                        # velocity along the z-axis
                        vz_array[j,f] += - (phi_a-tau_a/tau_h*phi_h)*(1./t1x[j])*(t2z[j]*(t1x[j]*DT2[j,h] - t2x[j]*DT1[j,h])-nz[j]*nx[j]*DT1[j,h])*p_array[h,f]
                    
                        # velocity along the y-axis
                        vy_array[j,f] += - (phi_a-tau_a/tau_h)*((1/nz[j]+1/nz[j]*ny[j]*1/t1x[j]*t2z[j])*(t1x[j]*DT2[j,h]-t2x[j]*DT1[j,h]) - ny[j]*1/t1x[j]*nx[j]*DT1[j,h])*p_array[h,f]
             
                        # velocity along  the x-axis
                        vx_array[j,f] += - (phi_a-tau_a/tau_h)*1/t1x[j]*(DT1[j,h] - t1y[j]*((1/nz[j] + 1/nz[j]*ny[j]*1/t1x[j]*t2z[j])*(t1x[j]*DT2[j,h] - t2x[j]*DT1[j,h]) - ny[j]*1/t1x[j]*nx[j]*DT1[j,h]) - t1z[j]*1/t1x[j]*(t2z[j]*(t1x[j]*DT2[j,h] - t2x[j]*DT1[j,h]) - nz[j]*nx[j]*DT1[j,h])) * p_array[h,f]
                                                     
                        if j==h:
                            # velocity along the z-axis
                            vz_array[j,f] += -(1./t1x[j])*(t2x[j]*t2z[j] + nz[j]*nx[j])*v0*t1z[j] + t2z[j]*v0*t2z[j] + nz[j]*v0*nz[j]
                            vz_array[j,f] += -nz[j]*(np.matmul(phi_a*G_ainvH_a[j,:]-phi_h*tau_a/tau_h*G_hinvH_h[j,:],p_array[:,f]))
                       
                            # velocity along the y-axis
                            vy_array[j,f] += -(1/nz[j])*((t2x[j] + ny[j]*1/t1x[j]*(t2x[j]*t2z[j] + nz[j]*nx[j]))*v0*t1z[j] - (t1x[j] + ny[j]*t2z[j])*v0*t2z[j]) + ny[j]*v0*nz[j]                            
                            vy_array[j,f] += -ny[j]*(np.matmul(phi_a*G_ainvH_a[j,:]-phi_h*tau_a/tau_h*G_hinvH_h[j,:],p_array[:,f]))
                        
                            # velocitu along the x-axis
                            vx_array[j,f] += (1/t1x[j] + 1/t1x[j]*t1y[j]*1/nz[j]*(t2x[j] + ny[j]*1/t1x[j]*(t2x[j]*t2z[j] + nx[j]*nz[j])) + t1z[j]*1/t1x[j]**2*(t2x[j]*t2z[j] + nx[j]*nz[j])) * v0 * t1z[j] + 1/t1x[j]*(-t1y[j]*1/nz[j]*(t1x[j] + ny[j]*t2z[j]) - t1z[j]*t2z[j]) * v0 * t2z[j] + 1/t1x[j]*(-t1y[j]*ny[j] - t1z[j]*nz[j]) * v0 * nz[j]                         
                            vx_array[j,f] += 1/t1x[j]*(t1y[j]*ny[j] + t1z[j]*nz[j])*(np.matmul(phi_a*G_ainvH_a[j,:] - phi_h*tau_a/tau_h*G_hinvH_h[j,:],p_array[:,f]))   
                
                # delete useless matrices
                del DT1, DT2
                del G_hinvH_h

        
        #### FORMULATION WITHOUT LOSSES #######################################                  
        else:
            
            ######### Get indices for boundary conditions #####################
            try: veloIdx,admIdx = getCartesianBoundaryIndices(conf,conf['locationVeloBC'],conf['locationAdmBC'],discMesh['nodes']) # depending on useCoordOrTagBC in configSphere() one or the other command will work
            except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf['tagNameVeloBC'],conf['tagNameAdmBC'],discMesh)
  
           
            ######### Initialize Robin boundary condition #####################
            vs = np.zeros((numNodes,1),dtype=float) 
            Y = np.zeros((1,numNodes),dtype=float)
            vs[veloIdx,0] = conf['vBC'] # column vector for velocity
            Y[0,admIdx] = conf['YBC'] 
            Y = np.diag(Y[0]) # diagonal matrix for admittance
            
        
            ######## Computation of the matrices ##############################
            G,H,c0 = matrixAssembly(conf,discMesh,contMesh,numNodes,discMesh['nodes'],integrateSingular)
            G = conf['sk']*G
            H += np.diag(c0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)


            ######## Creation of the system matrix A and the vector b #########                   
            b = np.matmul(G,vs) # multiplication (otherwise elementwise)
            A = H - np.matmul(G,Y)  
            
            
            ######## Computation of the solution (pressure) ###################                    
            p = np.linalg.solve(A,b)
        
            # save results
            p_array[:,f] = p[:,0]
                    
            
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!")
    
        # checks
        #rowSum_H = np.sum(H,axis=1) # should be nearly 0 for f=0Hz
        #rowSum_E = np.sum(E,axis=1) # should be nearly 0 for f=0Hz
        
##### PROCESSING: FIELD POINT EVALUATION ######################################

    # create or load field points     
    if evaluateFieldPoints and not SurfacePoints:  
        # some manually created points
        if ManualPoints:
            numFP, FPcoord = 4,np.array([1+0.01,0+0.01,0+0.01,1+0.02,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)
        
        # sampled spherical line/grid        
        if SphericalPoints:
            if plotVelocity:
                buffer = 0
            else:
                buffer = 0.05
                
            numFP, FPcoord = createSphericalFieldPoints(conf,buffer*conf['radius'],plotVelocity)

        # use nodes of continous mesh or it prior calculated center nodes as field points
        if CurrentMeshPoints:
            numFP, FPcoord = contMesh['numNodes'], contMesh['nodes'] # use continous element nodes as fieldpoints to visualize boundary solution
            #numFP, FPcoord = contMesh['numElements'],contMesh['elcenterpoint'] # use continous element center points as fieldpoints to visualize boundary solution
            #numFP, FPcoord = discMesh['numNodPerEl'], discMesh['nodes']
        
        # load extra mesh file for field points
        if AdditionalMeshPoints:
            fpMesh = readMesh(fpGeometry,conf['intExt'])
            #fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
            numFP, FPcoord = fpMesh['numNodes'], fpMesh['nodes'] 
            
        # initialize solution array
        p_fp_array = np.zeros((numFP,numFreq),dtype=complex)
        
        if lossy:
            v_x_array = np.zeros((numFP,numFreq),dtype=complex)
            v_y_array = np.zeros((numFP,numFreq),dtype=complex)
            v_z_array = np.zeros((numFP,numFreq),dtype=complex)
              
        for f in range(numFreq): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")
        
            # load frequency dependend material and model properties
            freqDependConfig(conf,f,lossy)
            
            # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
            if lossy:
                g_a,h_a,_,_,g_v,h_v,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,numFP,FPcoord,True)
                
            else:              
                g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
                g = conf['sk']*g
            
            # solve BEM FP equation
            if lossy: # for lossy problem the equation (for the pressure) is c(y)*p(y)=(g^T(y)*G_invH_a-h^T(y))*p_a
                      # the same applies for the viscous velocity
                p_fp = np.matmul(np.matmul(g_a,G_ainvH_a)-h_a,p_array[:,f][:,None])
                v_x_fp = np.matmul((g_v @ G_vinvH_v - h_v).toarray(),vx_array[:,f][:,None])
                v_y_fp = np.matmul((g_v @ G_vinvH_v - h_v).toarray(),vy_array[:,f][:,None])
                v_z_fp = np.matmul((g_v @ G_vinvH_v - h_v).toarray(),vz_array[:,f][:,None])  
                
            else: # for lossless problem the equation is: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
                p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p_array[:,f][:,None])
            
            if np.all(np.abs(c0) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                p_fp = p_fp/c0.T
                if lossy:
                    v_x_fp = v_x_fp/c0.T
                    v_y_fp = v_y_fp/c0.T
                    v_z_fp = v_z_fp/c0.T
            else: print("Due to some points in complementary domain no division by c0!")
            
            # save results
            try: p_fp_array[:,f] = p_fp[:,0]
            except IndexError: p_fp_array[:,f] = p_fp
            
            if lossy:
                try: v_x_array[:,f] = v_x_fp[:,0]
                except IndexError: v_x_array[:,f] = v_x_array
                try: v_y_array[:,f] = v_y_fp[:,0]
                except IndexError: v_y_array[:,f] = v_y_array
                try: v_z_array[:,f] = v_z_fp[:,0]
                except IndexError: v_z_array[:,f] = v_z_array
            
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
                    
    else: p_fp_array, FPcoord = 0,discMesh['nodes'] # define solution array anyways to avoid errors in plotting calls        

##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    if evaluateAnalytic:  

        if SurfacePoints:
            # get theta angle corresponding to surface nodes and 'ideal' radius
            theta, radii = pointsSurfaceSphere(conf,discMesh)
            numAnPts = np.shape(theta)[0]
        else:
            # get unique coordinate and according index for analytic validation
            if SphericalPoints:
                theta,phi,radii,numAnPts = samplePolarCoords(conf,buffer*conf['radius'],plotVelocity)
            else:
                # FPcoord is assumed to contain the 3D coordinates of the point. For the analytical
                # solutions (not lossy and lossy), r and theta are required !
                theta,radii,numAnPts = transformationCartesianToSpherical(FPcoord)

        # initialize solution array
        if SurfacePoints:
            p_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
            ph_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
            v_t_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
            v_n_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)              
        else:
            if lossy:
                p_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
                ph_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
                v_t_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
                v_n_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)   
            else:
                p_analytic_array = np.zeros((numAnPts,numFreq),dtype=complex)
                ph_analytic_array = 0 
                v_t_analytic_array = 0 
                v_n_analytic_array = 0  
                
    
        for f in range(numFreq): # frequency loop
            
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f,lossy)
            
            # calculate analytic acoustic sound pressure depending if losses are considered or not
            if lossy:
                p_analytic,v_t_analytic,v_n_analytic = oscillatingSphere(conf,discMesh,v0,theta,radii,lossy)
                ph_analytic = -(tau_a/tau_h)*p_analytic
            else:
                p_analytic = pulsatingSphereRadiation(conf,radii,numAnPts,4,SphericalPoints)
                #p_analytic = pulsatingSphereSurf_abs(conf)
                
                ph_analytic = 0
                v_n_analytic = 0
                v_t_analytic = 0
                            
            # save results        
            saveAnalyticresults(conf,lossy,f,p_analytic_array,ph_analytic_array, v_t_analytic_array, v_n_analytic_array, p_analytic,ph_analytic,v_t_analytic,v_n_analytic,SphericalPoints)          
            print("Calculation of analytic solution for "+ str(conf['freqList'][f])+" Hz successful!")  
    
    else: # define solution array anyways to avoid errors in plotting calls 
        p_analytic_array = 0, 
        ph_analytic_array = 0, 
        v_t_analytic_array = 0, 
        v_n_analytic_array = 0   

##### ERROR EVALUATION ########################################################
   
    if evaluateError:        
        if lossy: # works only for the surface
            # acoustic pressure
            eps, epsRel = discreteErrorNorm(p_analytic_array,p_array,conf['errorNorm']) # compare boundary and analytic solution (e.g. unique coords on duct side)
            print("Absolute and relative L2 error for the acoustic pressure: "+ str(eps)+", "+str(epsRel)) 
            
            # tangential and norma viscous velocity
            v_t_array = np.zeros((numAnPts,numFreq),dtype=complex)
            v_n_array = np.zeros((numAnPts,numFreq),dtype=complex) 
            for f in range(numFreq):
                vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,vx_array[:,f],vy_array[:,f],vz_array[:,f])
                v_t_array[:,f] = np.sqrt(vect1**2+vect2**2)
                v_n_array[:,f] = vecn
                
            eps_v_t, epsRel_v_t = discreteErrorNorm(np.abs(v_t_analytic_array),np.abs(v_t_array),conf['errorNorm'])
            print("Absolute and relative L2 error for the tangential viscous velocity (magnitude): "+ str(eps_v_t)+", "+str(epsRel_v_t)) 

            eps_v_n, epsRel_v_n = discreteErrorNorm(np.abs(v_n_analytic_array),np.abs(v_n_array),conf['errorNorm'])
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
        #triSurf3DPlotFP(conf,FPcoord.T,f,p_fp_array.real,conf['constCoord'],-45)
        #singleValueFreqPlot(conf['freqList'][:,None],np.mean(np.absolute(p_array), axis=0)[:,None],p_analytic_array.T)
        
        if SurfacePoints: # the surface plot requires a proper attention
            
            coordPlotFP(conf,FPcoord.T,conf['constCoord'])
            
            # computation of theta with the help of cartesian coordinates
            theta_surf,r = pointsSurfaceSphere(conf,discMesh)          
            theta_surf = theta_surf * 180/np.pi
            
            # plot the solution + analytic formulation only for one frequency
            if numFreq==1:
                if lossy:
                    plotResultsSurfaceLossy(conf, theta_surf, f, p_array, ph_array, vx_array, vy_array, vz_array, p_analytic_array, ph_analytic_array, v_t_analytic_array, v_n_analytic_array, nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z)
                else:
                    plotResultsSurfaceLossless(f, theta_surf, p_array)

        else:
            coordPlotFP(conf,FPcoord.T,conf['constCoord'])
            valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'], SphericalPoints)
            
            if lossy and plotVelocity:
                valuePlotFP_velocity(conf,FPcoord.T,f,np.sqrt(v_x_array**2 + v_y_array**2+v_z_array**2),np.sqrt(v_t_analytic_array**2+v_n_analytic_array**2),conf['constCoord'], SphericalPoints)
            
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
            
        # export of geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinous geometry
        
        # export acoustic pressure on the surface
        vtkExport_DiscBoundaryValues(conf,discMesh,p_array,f,exportName)  
        
        # if additional mesh used export results
        if AdditionalMeshPoints:
            vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,'fieldpointevaluation_pressure') # export fieldpoint results in continous nodes of fieldpoint geometry
            # if losses are considered export the viscous velocity
            if lossy:
                vtkExport_ContNodesBoundaryValues_velocity(fpMesh,v_x_array,v_y_array,v_z_array,f,'fieldpointevaluation_viscous_velocity')
        
        # if continuous mesh used as a "new" mesh for extrapolation
        if CurrentMeshPoints:
            vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
            vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
     
        # export results on surface when losses are considered
        if lossy:
            vtkExport_nodalVec(discMesh,conf,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z) # export nodal vectors for discontinuous nodes
            vtkExport_BC(discMesh,conf,v0,nz,t1z,t2z) # export BCs for oscillating sphere
            vtkExport_viscous_velocity(discMesh,conf,f,vx_array,vy_array,vz_array,t1x,t1y,t1z,t2x,t2y,t2z,nx,ny,nz) # export viscous velocity for discontinuous surface nodes
        
        #vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
                
    return #wd_dict
        
##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    # import cProfile
    BEM3D()
    # testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    #BEM3D(testcase)
    #cProfile.run("BEM3D()",filename='BEMpyStats.prof') # to profile speed of code (visualize with conda snakeviz or pip tuna)
