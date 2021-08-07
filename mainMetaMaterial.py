#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  17 11:44:52 2021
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
    
    ### main options (rest in configFunctions.py) ###   
    # save matrices
    saveMatrices = True
    
    # lossy option
    Lossy = False

    # integral option
    integrateSingular = True
        
    # evaluation at field points
    evaluateFieldPoints, fpGeometry = True , '.stl' # optionally use additional mesh file as field points

    # choice of points for the evaluation at field points
    if evaluateFieldPoints: # only ONE parameter is possible
        ManualPoints = False
        SurfacePoints = True
        SphericalPoints = False # sampled spherical line/grid -> the constant coordinate is chosen in configFunction
        CurrentMeshPoints = False
        AdditionalMeshPoints = False
    
  # plotting functions
    plotMesh = False
    plotResults = True
    
    # export of the solution
    exportResults, saveResults, exportName = True, False, 'MetaMaterial'

    # package / function imports
    from configFunctions import materialProp, freqDependConfig, configMetaMaterial
    from auxiliaryFunctions import shiftIntoSameOrigin, createSphericalFieldPoints, getTaggedBoundaryIndices, getCartesianBoundaryIndices, samplePolarCoords, pointsSurfaceSphere, transformationCartesianToSpherical, product_dense_sparse, product_sparse_dense
    from readInput import readMesh, discMeshConversion
    from kernel import matrixAssemblyLossy, matrixAssembly
    from lossymatrices import DT1_DT2_matrices, get_globalvectors, corresponding_matrix, transGlobtoLoc
    if plotMesh or plotResults: from plotting import singleValueFreqPlot, errorFreqPlot, contMeshPlot, discMeshPlot, coordPlotFP, valuePlotFP, triSurf3DPlotFP, plotResultsSurfaceLossy, plotResultsSurfaceLossless, valuePlotFP_velocity
    if exportResults: from vtkExport import vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry, vtkExport_nodalVec, vtkExport_BC,vtkExport_viscous_velocity, vtkExport_DiscBoundaryValues, vtkExport_ContNodesBoundaryValues_velocity
    
    import os
    import numpy as np
    import scipy.sparse.linalg
    from scipy.io import savemat
    from scipy import sparse
    from scipy.sparse import diags, dok_matrix
    from scipy.linalg import lstsq
    from scipy import linalg
   
    # load frequency independend model configurations
    conf = configMetaMaterial()
    
    # add material properties (lossless and lossy parameters) to conf
    materialProp(conf,Lossy)
        
    # import and check physical mesh, calc normals and tangentials
    contMesh = readMesh(conf)
    
    # convert to discontinous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns disc
 
    # get indices for boundary conditions
    xMin_nodes,xMax_nodes = getCartesianBoundaryIndices(conf,conf['xMin'],conf['xMax'],discMesh['nodes']) # depending on useCoordOrTagBC in configSphere() one or the other command will work 

    # store the lossy matrices on the hard disk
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
    
    for f in range(numFreq): # frequency loop    
        print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz started!")
        if Lossy==True:
            # vectors
            nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z = get_globalvectors(discMesh) # global coordinates of each nodal vector
        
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
            
            # add frequency dependend variables to conf (with or without lossy parameters)
            freqDependConfig(conf,f,True)
                                 
            # computation of the matrices    
            G_a,H_a,G_h,H_h,G_v,H_v,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)                           
            for i in range(numNodes): # add the integral free term for H_a
                H_a[i][i] += c0[0][i]      
            H_h += diags(c0[0],0) # add the integral free term       
            H_v += diags(c0[0],0) # add the integral free term        
            # delete useless vector
            del c0
    
            # computation of the inverse of matrices
            ### Thermal matrix
            G_hinvH_h = scipy.sparse.linalg.spsolve(G_h,H_h)
            # delete useless matrices
            del G_h, H_h
            
            ### Viscous matrix
            G_vinvH_v = scipy.sparse.linalg.spsolve(G_v,H_v)                    
            # delete useless matrices
            del G_v, H_v
            
            ### Acoustic matrix
            #G_ainvH_a_temp = np.linalg.solve(G_a,H_a)
            #G_ainvH_a_temp = lstsq(G_a,H_a,cond=None,overwrite_a=True,overwrite_b=True,check_finite=False)[0]
            G_ainvH_a_temp = linalg.solve(G_a, H_a, sym_pos=False, lower=False, overwrite_a=True, overwrite_b=True, debug=None, check_finite=False)
            
            # ### Save the matrices or not (useful for the post-processing)
            if saveMatrices: # copy the obtained matrix into the memmap array
                # initialize lossy matrices for the inverse
                G_ainvH_a = np.memmap('./matrices/G_ainvH_a.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numNodes))
                G_vinvH_v_save = np.memmap('./matrices/G_vinvH_v.mymemmap', dtype='complex', mode='w+', shape=(numNodes,numNodes))
                G_hinvH_h_save = np.memmap('./matrices/G_hinvH_h.mymemmap', dtype='complex', mode='w+', shape=(numNodes,numNodes))
     
                G_hinvH_h_save[:]=G_hinvH_h.A[:]
                G_vinvH_v_save[:]=G_vinvH_v.A[:]
                G_ainvH_a[:] = G_ainvH_a_temp[:] 
            else:
                G_ainvH_a = G_ainvH_a_temp
                
            # delete useless matrices
            del G_ainvH_a_temp, G_a, H_a
            
            # lossy coefficients
            phi_a = conf['phi_a']
            phi_h = conf['phi_h']
            tau_a = conf['tau_a']
            tau_h = conf['tau_h']
            
            # parameters
            coef = phi_a - tau_a/tau_h*phi_h
                                                 
            # tangential matrices
            DT1, DT2 = DT1_DT2_matrices(conf, contMesh, discMesh)
                        
            # initialize matrices and vectors for equations and write it on the hard disk
            A = np.memmap('./matrices/A_1unknown.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numNodes))
            b = np.memmap('./matrices/b_1unknown.mymemmap', dtype='complex', mode='w+', shape=(numNodes,))
    
            # creation of the matrices that occur in the divergence equation
            Ax = dok_matrix((numNodes,numNodes), dtype=np.complex64)
            Ay = dok_matrix((numNodes,numNodes), dtype=np.complex64)
            Az = dok_matrix((numNodes,numNodes), dtype=np.complex64)
            
            ### loop over non-zeros elements
            for j,h in zip(*(G_vinvH_v+DT1+DT2).nonzero()):
                Ax[j,h] = G_vinvH_v[j,h]*nx[j] + DT1[j,h]*t1x[j] + DT2[j,h]*t2x[j]
                Ay[j,h] = G_vinvH_v[j,h]*ny[j] + DT1[j,h]*t1y[j] + DT2[j,h]*t2y[j]
                Az[j,h] = G_vinvH_v[j,h]*nz[j] + DT1[j,h]*t1z[j] + DT2[j,h]*t2z[j]
            
            ### convert into csr format for more performance in arithmetic operations
            Ax = sparse.csr_matrix(Ax)
            Ay = sparse.csr_matrix(Ay)
            Az = sparse.csr_matrix(Az)
            
            # creation of the matrix A
            #### intermediate sparse matrices
            DT1_DT2 = Diag_t1x @ DT2 - Diag_t2x @ DT1
            
            Int_Mat_A_part1 = Az @ (coef * Inv_diag_t1x @ (Diag_t2z @ DT1_DT2 - Diag_nz @ Diag_nx @ DT1)) +  Ay @ (coef * ((Inv_diag_nz + Inv_diag_nz @ Diag_ny @ Inv_diag_t1x @ Diag_t2z) @ DT1_DT2 - Diag_ny @ Inv_diag_t1x @ Diag_nx @ DT1))                  
            Int_Mat_A_part1 += Ax @ (coef * (Inv_diag_t1x @ DT1 +  Inv_diag_t1x @ (- Diag_t1y @ ((Inv_diag_nz + Inv_diag_nz @ Diag_ny @ Inv_diag_t1x @ Diag_t2z) @ (Diag_t1x @ DT2 - Diag_t2x @ DT1))) + Inv_diag_t1x @ (- Diag_t1y @ (- Diag_ny @ Inv_diag_t1x @ Diag_nx @ DT1)) + Inv_diag_t1x @ (- Diag_t1z @ Inv_diag_t1x @ (Diag_t2z @ DT1_DT2 - Diag_nz @ Diag_nx @ DT1))))    
            Int_Mat_A_part2 = Az @ Diag_nz + Ay @ Diag_ny + Ax @ Diag_nx
            Int_Mat_A_part3 = phi_a*G_ainvH_a - phi_h*tau_a/tau_h*G_hinvH_h.A      
            ### delete useless matrix
            del DT1_DT2
            
            ### computation that only involves sparse matrix
            for j,h in zip(*(Int_Mat_A_part1).nonzero()):
                A[j,h] = Int_Mat_A_part1[j,h]
            ### delete useless matrices
            del Int_Mat_A_part1
        
            
            ### apply the impedance BC at the entry of the MM
            Int_Mat_A_part3[xMin_nodes,:] = 0
            Int_Mat_A_part3[xMin_nodes,xMin_nodes] = 1j*conf['omega']*conf['rho']*conf['YBC']*coef    
            ### apply the impedance BC at the exit of the MM
            Int_Mat_A_part3[xMax_nodes,:] = 0
            Int_Mat_A_part3[xMax_nodes,xMax_nodes] = 1j*conf['omega']*conf['rho']*conf['YBC']*coef
    
            ### contribution that only involves fully populated matrix        
            product_sparse_dense(A, Int_Mat_A_part2, Int_Mat_A_part3) # perform the product Int_Mat @ (phi_a*G_ainvH_a) -> using @ leads to high consumption in RAM memory
            
            ### delete useless matrix
            del Int_Mat_A_part2, Int_Mat_A_part3
            
            # Creation of the boundary vector
            ### vectors of the boundary
            v_b_t1 = np.zeros((numNodes,), dtype=complex)
            v_b_t2 = np.zeros((numNodes,), dtype=complex)
            v_b_n = np.zeros((numNodes,), dtype=complex)
            v_b_n[xMin_nodes] = 1/(conf['rho']*conf['c'])
            ### vz contribution
            b += (Az @ (- Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx) @ v_b_t1 + Diag_t2z @ v_b_t2 + Diag_nz @ v_b_n))           
            ### delete useless matrix
            del Az
            
            ### vy contribution
            b += (Ay @ (- Inv_diag_nz @ (Diag_t2x + Diag_ny @ Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx)) @ v_b_t1 + Inv_diag_nz @ (Diag_t1x + Diag_ny @ Diag_t2z) @ v_b_t2 + Diag_ny @ v_b_n))     
            ### delete useless matrix
            del Ay
            
            ### vx contribution
            b += (Ax @ ((Inv_diag_t1x + Inv_diag_t1x @ Diag_t1y @ Inv_diag_nz @ (Diag_t2x + Diag_ny @ Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx))  + Inv_diag_t1x @ Diag_t1z @ Inv_diag_t1x @ (Diag_t2x @ Diag_t2z + Diag_nz @ Diag_nx)) @ v_b_t1))
            b += (Ax @ (Inv_diag_t1x @ (-Diag_t1y @ Inv_diag_nz @ (Diag_t1x + Diag_ny @ Diag_t2z) - Diag_t1z @ Diag_t2z) @ v_b_t2))
            b += (Ax @ Diag_nx @ v_b_n)         
            ### delete useless matrices
            del Ax
            del Diag_nx, Diag_ny, Diag_nz, Diag_t1x, Diag_t1y, Diag_t1z, Diag_t2x, Diag_t2z, Inv_diag_nz, Inv_diag_t1x
    
            ### correction of the dimension of b
            b = b[:,None]
                    
            # solve BEM equation 
            sol = lstsq(A,b,cond=None,overwrite_a=True,overwrite_b=True,check_finite=False)[0]
            #sol = np.linalg.solve(A,b)
            #sol = gmres(A,b, x0=None, tol=1e-5, restart=100)[0]
            
            ### delete useless matrices
            del A,b
      
            # collect the acoustic pressure
            p_array[:,f][:,None] = sol[0:numNodes]
            
            # delete solution
            del sol
        else:
            # add frequency dependend variables to conf (with or without lossy parameters)
            freqDependConfig(conf,f,Lossy)
            
            # initialize, calculate and assemble global system matrices
            G,H,c0 = matrixAssembly(conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],integrateSingular)
            for i in range(numNodes): # add the integral free term for H
                H[i][i] += c0[0][i]     
            del c0
            
            # compute the inverse of the matrix G and multiply it by H
            GinvH_temp = linalg.solve(G, H, sym_pos=False, lower=False, overwrite_a=True, overwrite_b=True, debug=None, check_finite=False)
            
            del G,H
            
            # ### Save the matrices or not (useful for the post-processing)
            if saveMatrices: # copy the obtained matrix into the memmap array
                # initialize lossy matrices for the inverse
                GinvH = np.memmap('./matrices/G_invH.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numNodes))
                GinvH[:] = -1j/(conf['rho']*conf['omega'])*GinvH_temp[:]             
            
            ### apply the impedance BC at the entry of the MM
            GinvH[xMin_nodes,:] = 0
            GinvH[xMin_nodes,xMin_nodes] = conf['YBC']    
            ### apply the impedance BC at the exit of the MM
            GinvH[xMax_nodes,:] = 0
            GinvH[xMax_nodes,xMax_nodes] = conf['YBC']            
            
            vs = dok_matrix((discMesh['numNodes'],1),dtype=float) 
            vs[xMin_nodes,0] = 1/(conf['rho']*conf['c']) # column vector for velocity
            
            # for better and faster operations convert into csr matrix
            vs = sparse.csr_matrix(vs)

            # initialize matrices and vectors for equations and write it on the hard disk
            A = np.memmap('./matrices/A_lossless.mymemmap', dtype='complex64', mode='w+', shape=(numNodes,numNodes))
            b = np.memmap('./matrices/b_lossless.mymemmap', dtype='complex', mode='w+', shape=(numNodes,1))
    
            # creation of the b vector
            b[:] = vs.A          
            
            # creation of the A matrix           
            A[:] = GinvH[:]

            # solve BEM equation: (H-GY)p = Gvs                         
            sol = lstsq(A,b,cond=None,overwrite_a=True,overwrite_b=True,check_finite=False)[0] #np.linalg.solve(A,b)
            
            del A, b
            
            # save results
            p_array[:,f][:,None] = sol[0:numNodes]            
    
            ### delete solution
            del sol
            
            return p_array
        
    print("Calculation of acoustic pressure at physical nodes for "+ str(conf['freqList'][f])+" Hz successful!")
        
##### PROCESSING: FIELD POINT EVALUATION ######################################

    # create or load field points
     
    if evaluateFieldPoints:  
        # some manually created points
        if ManualPoints:
            numFP, FPcoord = 4,np.array([1+0.01,0+0.01,0+0.01,1+0.02,0+0.01,0+0.01,2-0.01,0+0.01,0+0.01,3.4-0.01,0+0.01,0+0.01]).reshape(-1,3)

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
        
        for f in range(numFreq): # frequency loop
        
            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz started!")

            # load frequency dependend material and model properties
            freqDependConfig(conf,f,Lossy)
            
            if Lossy:                    
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                g_a,h_a,_,_,_,_,c0 = matrixAssemblyLossy(conf,discMesh,contMesh,numFP,FPcoord,True)
                
                # solve BEM FP equation
                # for lossy problem the equation (for the pressure) is c(y)*p(y)=(g^T(y)*G_invH_a-h^T(y))*p_a
                p_fp = np.matmul(np.matmul(g_a,G_ainvH_a)-h_a,p_array[:,f][:,None])
            else:
                # initialize, calculate and assemble system matrices (use FP coords instead of CP coords and disable singular integration)
                g,h,c0 = matrixAssembly(conf,discMesh,contMesh,numFP,FPcoord,False)
                g = conf['sk']*g
                
                # solve BEM FP equation: c(y)*p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
                p_fp = g @ vs + np.matmul((g @ Y - h),p_array[:,f][:,None])
                
            if np.all(np.abs(c0) > 10e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                p_fp = p_fp/c0.T
            else: print("Due to some points in complementary domain no division by c0!")
            
            # save results
            try: p_fp_array[:,f] = p_fp[:,0]
            except IndexError: p_fp_array[:,f] = p_fp

            print("Calculation of acoustic pressure at field points for "+ str(conf['freqList'][f])+" Hz successful!")
            
    else: p_fp_array, FPcoord = 0,discMesh['nodes'] # define solution array anyways to avoid errors in plotting calls        

##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    p_analytic_array = 0, 
        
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
            
        else:
            coordPlotFP(conf,FPcoord.T,conf['constCoord'])
            valuePlotFP(conf,FPcoord.T,f,p_fp_array,p_analytic_array,conf['constCoord'], SphericalPoints)
            
  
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

        # if continuous mesh used as a "new" mesh for extrapolation
        if CurrentMeshPoints:
            vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continous nodes of testcase geometry
            vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
     
        # export results on surface when losses are considered
        if not Lossy:
            vtkExport_nodalVec(discMesh,conf,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z) # export nodal vectors for discontinuous nodes
 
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
