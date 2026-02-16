#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Simone Preuss <simone.preuss@tum.de>
"""

def BEM3D(testcase):
    """
    Assemble the viscothermal uncondensed, partially condensed or fully condensed 
    BEM, solve for the acoustic pressure, thermal pressure and viscous velocity, 
    evaluate the error comparing to analytical models and visualize the results.
    
    """
       
    ##### PREPROCESSING ###########################################################
    
    # main options (rest in configurationData.py)
    numUnknowns = 1 #10/4/1: Number of physical unknowns, depending on whether the systen was partially/fully condensed using the Schur-complement
    addIncidentPressure = False
    safeMatrices = True
    safeResults = True
        
    integrateSingular = True    
    evaluateFieldPoints, fpGeometry = False, "sphereExtTriMesh.stl" # optionally use additional mesh file as field points
    exportResults = False
    evaluateAnalytic = True
    evaluateError, plotError = True, False
    plotMesh = False
    plotResults = True
      
    # main routine package / function imports
    from configFunctions import freqDependConfig, viscothermalFreqDependConfig, materialProps, viscothermalMaterialProps, configSphere
    from auxiliaryFunctions import getTaggedBoundaryIndices, getCartesianBoundaryIndices, evalProcessTimeAndPeakMemory
    from readInput import readMesh, discMeshConversion, addTangentialsToDiscMesh
    from kernel import assembleViscothermalMatrices, tangentialDerivativeMatrices, assembleViscothermalSystem, solveSystem, reconstructUnknowns
    from localCoordinates import separateNodalCoordinates
    
    import numpy as np
    from scipy.sparse import lil_matrix, save_npz, load_npz
    import sys
    import os
      
    # load frequency independend model configurations and material properties
    conf = configSphere()
    conf["testcase"] = testcase
    materialProps(conf)
    viscothermalMaterialProps(conf)
    
    # import and check physical mesh, calc normals
    contMesh = readMesh(conf["testcase"],conf["intExt"])
    
    # convert to discontinuous mesh by mapping into parameter space
    discMesh = discMeshConversion(contMesh,conf) # returns dic
    addTangentialsToDiscMesh(conf,contMesh,discMesh)
    DT1,DT2 = tangentialDerivativeMatrices(conf,contMesh,discMesh)
    
    exportName = "sphere_"+str(discMesh["numNodes"])+"DOFs_"+str(conf["freqList"][0])+"Hz"
    
    # create target directory if non existent
    if not os.path.exists(exportName):
        os.mkdir(exportName)
        print("The sub-directory ./"+exportName+" is now created.")
    else:    
        print("The sub-directory ./"+exportName+" already exists.")
       
    # get indices for boundary conditions
    try: veloIdx,admIdx = getCartesianBoundaryIndices(conf["locationVeloBC"],conf["locationAdmBC"],discMesh["nodes"]) # depending on useCoordOrTagBC in configSphere() one or the other command will work
    except KeyError: veloIdx,admIdx = getTaggedBoundaryIndices(conf["tagNameVeloBC"],conf["tagNameAdmBC"],discMesh)
    
    ##### PROCESSING: BOUNDARY SOLUTION ###########################################
    
    ## testcase specific excitation ##
    vb_n = lil_matrix((discMesh["numNodes"],1),dtype=float)
    vb_t1 = lil_matrix((discMesh["numNodes"],1),dtype=float)
    vb_t2 = lil_matrix((discMesh["numNodes"],1),dtype=float)
    # excitation of in z-axis oscillating sphere
    __,__,nz,__,__,t1z,__,__,t2z = separateNodalCoordinates(discMesh)        
    vb_n[veloIdx] = nz[veloIdx]*conf["vBC"]
    vb_t1[veloIdx] = t1z[veloIdx]*conf["vBC"]
    vb_t2[veloIdx] = t2z[veloIdx]*conf["vBC"]
    if addIncidentPressure:
        p_inc = lil_matrix((discMesh["numNodes"],1),dtype=complex)
        p_inc[:,0] = np.arange(1,discMesh["numNodes"]+1)
        p_inc = p_inc.tocsc()
    else: p_inc = 0
    vb_n,vb_t1,vb_t2 = vb_n.tocsc(),vb_t1.tocsc(),vb_t2.tocsc()        
    del __,nz,t1z,t2z
    ## testcase specific excitation ##
    
    # initialize solution array
    # p_a_array = np.memmap('./'+exportName+'/p_a_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # dp_a_array = np.memmap('./'+exportName+'/dp_a_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # p_h_array = np.memmap('./'+exportName+'/p_h_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # dp_h_array = np.memmap('./'+exportName+'/dp_h_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # v_vx_array = np.memmap('./'+exportName+'/v_vx_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # dv_vx_array = np.memmap('./'+exportName+'/dv_vx_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # v_vy_array = np.memmap('./'+exportName+'/v_vy_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # dv_vy_array = np.memmap('./'+exportName+'/dv_vy_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # v_vz_array = np.memmap('./'+exportName+'/v_vz_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    # dv_vz_array = np.memmap('./'+exportName+'/dv_vz_array.mymemmap', dtype=complex, mode='w+', shape=(discMesh["numNodes"],len(conf["freqList"])))
    p_a_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    dp_a_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    p_h_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    dp_h_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    v_vx_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    dv_vx_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    v_vy_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    dv_vy_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    v_vz_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)
    dv_vz_array = np.zeros((discMesh["numNodes"],len(conf["freqList"])),dtype=complex)   
    
    for f in range(len(conf["freqList"])): # frequency loop
    
        print("Calculation of acoustic/thermal pressure and viscous velocity at physical nodes for "+ str(conf["freqList"][f])+" Hz started!")
        
        # load frequency dependend material and model properties
        freqDependConfig(conf,f)
        viscothermalFreqDependConfig(conf,f)
        
        # initialize, calculate and assemble global system matrices
        G_a,G_h,G_v,H_a,H_h,H_v,C0 = assembleViscothermalMatrices(conf,discMesh,contMesh,discMesh["numNodes"],discMesh["nodes"],integrateSingular)       
        #evalProcessTimeAndPeakMemory("kernel","assembleViscothermalSystem",(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,10),30)      
        #evalProcessTimeAndPeakMemory("kernel","assembleViscothermalSystem",(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,4),30)      
        #evalProcessTimeAndPeakMemory("kernel","assembleViscothermalSystem",(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,1),30)      
        #sys.exit()
        # repeated executation of following command overwrites S
        S,rhs,G_ainvH_a,G_hinvH_h,G_vinvH_v,v_vx_temp,v_vy_temp,v_vz_temp = assembleViscothermalSystem(conf,discMesh,G_a,G_h,G_v,H_a,H_h,H_v,C0,DT1,DT2,vb_n,vb_t1,vb_t2,p_inc,addIncidentPressure,numUnknowns)    
        
        if safeMatrices:
            np.save('./'+exportName+'/G_a.npy', G_a)
            np.save('./'+exportName+'/H_a.npy', H_a)
            np.save('./'+exportName+'/C0.npy', C0)
            save_npz('./'+exportName+'/G_h.npz', G_h)
            save_npz('./'+exportName+'/G_v.npz', G_v)
            save_npz('./'+exportName+'/H_h.npz', H_h)
            save_npz('./'+exportName+'/H_v.npz', H_v)
            save_npz('./'+exportName+'/DT1.npz', DT1)
            save_npz('./'+exportName+'/DT2.npz', DT2)
            save_npz('./'+exportName+'/vb_n.npz', vb_n)
            save_npz('./'+exportName+'/vb_t1.npz', vb_t1)
            save_npz('./'+exportName+'/vb_t2.npz', vb_t2)
            if addIncidentPressure: 
                save_npz('./'+exportName+'/p_inc.npz', p_inc)          
            if numUnknowns in [10,4]: 
                save_npz('./'+exportName+'/S.npz', S)
                save_npz('./'+exportName+'/rhs.npz', rhs)
            else:
                np.save('./'+exportName+'/S.npy', S)
                np.save('./'+exportName+'/rhs.npy', rhs)
            
            print("Saving matrices to ./"+exportName+" successfull!")
                
        del C0,G_a,G_h,G_v,H_a,H_h,H_v,DT1,DT2
        
        # solve system of equations for x and reconstruct condesed DOFs
        x = solveSystem(S,rhs,numUnknowns)
        del S,rhs
        p_a,dp_a,p_h,dp_h,v_vx,dv_vx,v_vy,dv_vy,v_vz,dv_vz = reconstructUnknowns(conf,numUnknowns,x,G_ainvH_a,G_hinvH_h,G_vinvH_v,v_vx_temp,v_vy_temp,v_vz_temp) 
        del x,G_ainvH_a,G_hinvH_h,G_vinvH_v,v_vx_temp,v_vy_temp,v_vz_temp
        
        # save frequency specific boundary results
        p_a_array[:,f:f+1] = p_a
        dp_a_array[:,f:f+1] = dp_a
        p_h_array[:,f:f+1] = p_h
        dp_h_array[:,f:f+1] = dp_h
        v_vx_array[:,f:f+1] = v_vx
        dv_vx_array[:,f:f+1] = dv_vx
        v_vy_array[:,f:f+1] = v_vy
        dv_vy_array[:,f:f+1] = dv_vy
        v_vz_array[:,f:f+1] = v_vz
        dv_vz_array[:,f:f+1] = dv_vz
        
        del p_a,dp_a,p_h,dp_h,v_vx,dv_vx,v_vy,dv_vy,v_vz,dv_vz 
        
        print("Calculation of acoustic/thermal pressure and viscous velocity at physical nodes for "+ str(conf["freqList"][f])+" Hz successful!")
    
    del vb_n,vb_t1,vb_t2 # delete remaining BC variables outside of frequency loop
    
    if safeResults:
        np.save('./'+exportName+'/p_a_array.npy', p_a_array)
        np.save('./'+exportName+'/p_h_array.npy', p_h_array)
        np.save('./'+exportName+'/v_vx_array.npy', v_vx_array)
        np.save('./'+exportName+'/v_vy_array.npy', v_vy_array)
        np.save('./'+exportName+'/v_vz_array.npy', v_vz_array)
        
        print("Saving boundary results to ./"+exportName+" successfull!")
    
    ##### PROCESSING: FIELD POINT EVALUATION ###################################### 
    
    if evaluateFieldPoints: 
        
        from auxiliaryFunctions import createPolarFieldPointsInCartesianCoords, shiftIntoSameOrigin
           
        # create or load field points
        
        # some manually created points
        #numFP, FPcoord = 4,np.array([..., ...., ....]).reshape(-1,3)
        
        # sample polar line/grid for constant 3rd coordinate
        #numFP, FPcoord = createPolarFieldPointsInCartesianCoords(conf,0.05*conf["radius"])
        
        # use nodes of continuous mesh or its prior calculated center nodes as field points
        #numFP, FPcoord = contMesh["numNodes"], contMesh["nodes"] # use continuous element nodes as fieldpoints to visualize boundary solution
        #numFP, FPcoord = contMesh["numElements"],contMesh["elcenterpoint"] # use continuous element center points as fieldpoints to visualize boundary solution (centerpoints only correct for linear geometrical elements)
        
        # load extra mesh file for field points
        fpMesh = readMesh(fpGeometry,conf["intExt"])
        fpMesh = shiftIntoSameOrigin(fpMesh,contMesh)
        numFP, FPcoord = fpMesh["numNodes"], np.hstack((fpMesh["nodes"][:,0:1],fpMesh["nodes"][:,2:3],fpMesh["nodes"][:,1:2]))*2.5 
        
        # initialize solution array
        # p_a_fp_array = np.memmap('./'+exportName+'/p_a_fp_array.mymemmap', dtype=complex, mode='w+', shape=(numFP,len(conf["freqList"])))
        # p_h_fp_array = np.memmap('./'+exportName+'/p_h_fp_array.mymemmap', dtype=complex, mode='w+', shape=(numFP,len(conf["freqList"])))
        # v_vx_fp_array = np.memmap('./'+exportName+'/v_vx_fp_array.mymemmap', dtype=complex, mode='w+', shape=(numFP,len(conf["freqList"])))
        # v_vy_fp_array = np.memmap('./'+exportName+'/v_vy_fp_array.mymemmap', dtype=complex, mode='w+', shape=(numFP,len(conf["freqList"])))
        # v_vz_fp_array = np.memmap('./'+exportName+'/v_vz_fp_array.mymemmap', dtype=complex, mode='w+', shape=(numFP,len(conf["freqList"])))
        p_a_fp_array = np.zeros((numFP,len(conf["freqList"])),dtype=complex)
        p_h_fp_array = np.zeros((numFP,len(conf["freqList"])),dtype=complex)
        v_vx_fp_array = np.zeros((numFP,len(conf["freqList"])),dtype=complex)
        v_vy_fp_array = np.zeros((numFP,len(conf["freqList"])),dtype=complex)
        v_vz_fp_array = np.zeros((numFP,len(conf["freqList"])),dtype=complex)  
        
        for f in range(len(conf["freqList"])): # frequency loop
        
            print("Calculation of acoustic/thermal pressure and viscous velocity at field points for "+ str(conf["freqList"][f])+" Hz started!")
            
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            viscothermalFreqDependConfig(conf,f)
            
            # initialize, calculate and assemble global system matrices
            g_a,g_h,g_v,h_a,h_h,h_v,c0 = assembleViscothermalMatrices(conf,discMesh,contMesh,numFP,FPcoord,performSing=False)
            
            # solve BEM FP equation: c(fp)*x(fp) = g^T(fp)*dx/dn(cp) - h^T(fp)*x(cp)
            p_a_fp = g_a.dot(dp_a_array[:,f:f+1]) - h_a.dot(p_a_array[:,f:f+1])
            if addIncidentPressure:
                p_a_fp -= p_inc
            p_h_fp = g_h.dot(dp_h_array[:,f:f+1]) - h_h.dot(p_h_array[:,f:f+1])
            v_vx_fp = g_v.dot(dv_vx_array[:,f:f+1]) - h_v.dot(v_vx_array[:,f:f+1])
            v_vy_fp = g_v.dot(dv_vy_array[:,f:f+1]) - h_v.dot(v_vy_array[:,f:f+1])
            v_vz_fp = g_v.dot(dv_vz_array[:,f:f+1]) - h_v.dot(v_vz_array[:,f:f+1])
            if np.all(np.abs(c0) > 1e-4): # c0 nearly 0 if poorly clipped field point mesh contains points in- and outside domain
                p_a_fp /= c0[:,None]
                p_h_fp /= c0[:,None]
                v_vx_fp /= c0[:,None]
                v_vy_fp /= c0[:,None]
                v_vz_fp /= c0[:,None]
            else: print("Due to some points in complementary domain no division by c0!")
            del c0,g_a,g_h,g_v,h_a,h_h,h_v
            
            # save frequency specific fieldpoint results                   
            p_a_fp_array[:,f:f+1] = p_a_fp
            p_h_fp_array[:,f:f+1] = p_h_fp
            v_vx_fp_array[:,f:f+1] = v_vx_fp
            v_vy_fp_array[:,f:f+1] = v_vy_fp
            v_vz_fp_array[:,f:f+1] = v_vz_fp     
            del p_a_fp,p_h_fp,v_vx_fp,v_vy_fp,v_vz_fp
        
            print("Calculation of acoustic/thermal pressure and viscous velocity at field points for "+ str(conf["freqList"][f])+" Hz successful!")
        
        if safeResults:
            np.save('./'+exportName+'/p_a_fp_array.npy', p_a_fp_array)
            np.save('./'+exportName+'/p_h_fp_array.npy', p_h_fp_array)
            np.save('./'+exportName+'/v_vx_fp_array.npy', v_vx_fp_array)
            np.save('./'+exportName+'/v_vy_fp_array.npy', v_vy_fp_array)
            np.save('./'+exportName+'/v_vz_fp_array.npy', v_vz_fp_array)
            
            print("Saving field points results to ./"+exportName+" successfull!")
    
    ##### PROCESSING: ANALYTIC VALIDATION #########################################
    
    if evaluateAnalytic: 
        
        from analytic import viscousOscillatingSphere
        from localCoordinates import mappingCartesianToSpherical
    
        # Sample points with polar coordinates for analytic validation
        __,theta,__,numAnPts = mappingCartesianToSpherical(discMesh['nodes'])
        
        # initialize solution array
        # p_a_analytic_array = np.memmap('./'+exportName+'/p_a_analytic_array.mymemmap', dtype=complex, mode='w+', shape=(numAnPts,len(conf["freqList"])))
        # v_vn_analytic_array = np.memmap('./'+exportName+'/v_vn_analytic_array.mymemmap', dtype=complex, mode='w+', shape=(numAnPts,len(conf["freqList"])))
        # v_vt_analytic_array = np.memmap('./'+exportName+'/v_vt_analytic_array.mymemmap', dtype=complex, mode='w+', shape=(numAnPts,len(conf["freqList"])))
        p_a_analytic_array = np.zeros((numAnPts,len(conf["freqList"])),dtype=complex)
        v_vn_analytic_array = np.zeros((numAnPts,len(conf["freqList"])),dtype=complex)
        v_vt_analytic_array = np.zeros((numAnPts,len(conf["freqList"])),dtype=complex)
    
        for f in range(len(conf["freqList"])): # frequency loop
        
            print("Calculation of analytic solution for "+ str(conf["freqList"][f])+" Hz started!")
       
            # load frequency dependend material and model properties
            freqDependConfig(conf,f)
            viscothermalFreqDependConfig(conf,f)
            
            # calculate analytic solution
            p_a_analytic,v_vn_analytic,v_vt_analytic = viscousOscillatingSphere(conf,discMesh,theta)
            v_vn_analytic *= -1
            
            # save frequency specific fieldpoint results                   
            p_a_analytic_array[:,f:f+1] = p_a_analytic
            v_vn_analytic_array[:,f:f+1] = v_vn_analytic
            v_vt_analytic_array[:,f:f+1] = v_vt_analytic
            del p_a_analytic,v_vn_analytic,v_vt_analytic
            
            print("Calculation of analytic solution for "+ str(conf["freqList"][f])+" Hz successful!")
        
        if safeResults:
            np.save('./'+exportName+'/p_a_analytic_array.npy', p_a_analytic_array)
            np.save('./'+exportName+'/v_vn_analytic_array.npy', v_vn_analytic_array)
            np.save('./'+exportName+'/v_vt_analytic_array.npy', v_vt_analytic_array)
            
            print("Saving analytical results to ."+exportName+" successfull!")
       
    ##### ERROR EVALUATION ########################################################
       
    if evaluateError: # for all frequencies at once
        
        from errorMeasures import discreteErrorNorm
        from plotting import errorFreqPlot
        from localCoordinates import mapping3DVecFromGlobalToNodal
              
        v_vn_array,v_vt1_array,v_vt2_array = mapping3DVecFromGlobalToNodal(discMesh,v_vx_array,v_vy_array,v_vz_array)
        v_vt_array = np.sqrt(v_vt1_array**2+v_vt2_array**2)
        
        eps_p_a, epsRel_p_a = discreteErrorNorm(p_a_analytic_array,p_a_array,conf["errorNorm"]) # compare boundary solution to analytical solution
        eps_v_vn, epsRel_v_vn = discreteErrorNorm(v_vn_analytic_array,v_vn_array,conf["errorNorm"])
        eps_v_vt, epsRel_v_vt = discreteErrorNorm(v_vt_analytic_array,v_vt_array,conf["errorNorm"])
        
        print("Absolute and relative L"+str(conf['errorNorm'])+"-error for the acoustic pressure at "+str(conf['freqList'])+" Hz:"+ str(eps_p_a)+" Pa, "+str(epsRel_p_a)+" %") 
        print("Absolute and relative L"+str(conf['errorNorm'])+"-error for the normal viscous velocity at "+str(conf['freqList'])+" Hz:"+ str(eps_v_vn)+" m/s, "+str(epsRel_v_vn)+" %")
        print("Absolute and relative L"+str(conf['errorNorm'])+"-error for the tangential viscous velocity at "+str(conf['freqList'])+" Hz: "+ str(eps_v_vt)+" m/s, "+str(epsRel_v_vt)+" %") 
        
        if plotError: 
            errorFreqPlot(conf["freqList"],eps_p_a,epsRel_p_a)   
            errorFreqPlot(conf["freqList"],eps_v_vn,epsRel_v_vn) 
            errorFreqPlot(conf["freqList"],eps_v_vt,epsRel_v_vt)
    
        if safeResults:
            np.save('./'+exportName+'/epsRel_p_a.npy', epsRel_p_a)
            np.save('./'+exportName+'/epsRel_v_vn.npy', epsRel_v_vn)
            np.save('./'+exportName+'/epsRel_v_vt.npy', epsRel_v_vt)
            np.save('./'+exportName+'/v_vn_array.npy', v_vn_array)
            np.save('./'+exportName+'/v_vt_array.npy', v_vt_array)
            
            print("Saving analytical results to ."+exportName+" successfull!")      
    
    ##### POSTPROCESSING: PLOTTING ################################################
    
    if plotMesh:
        
        from plotting import contMeshPlot, discMeshPlot
    
        contMeshPlot(contMesh,conf['elementShape'],True,False,True,-25,0.4) # inputs: ...,nodeNumOn,centerPteNumOn,NormOn
        discMeshPlot(contMesh,discMesh,conf['elementShape'],False,True,True,True,-25,0.5) # inputs:...,nodeNumOn,discNodeNumOn,NormOn,TangOn
       
    if plotResults:
        
        from plotting import coord2DPlot,coord3DPlot,contMeshPlot
        from plotting import multiFreq1DAbsPlot,multiFreq1DPlot,quiver2DPlot,quiver3DPlot
        from plotting import singleValueFreqPlot,line2DPlotFP,triSurf3DPlotFP
    
        if not evaluateAnalytic:  
            from localCoordinates import mappingCartesianToSpherical
            __,theta,__,__ = mappingCartesianToSpherical(discMesh['nodes'])
        if not evaluateError:
            from localCoordinates import mapping3DVecFromGlobalToNodal
            v_vn_array,v_vt1_array,v_vt2_array = mapping3DVecFromGlobalToNodal(discMesh,v_vx_array,v_vy_array,v_vz_array)
            v_vt_array = np.sqrt(v_vt1_array**2+v_vt2_array**2)
        
        # plotting calls       
        # surface points
        # coordinate visualization
        #coord2DPlot(discMesh['nodes'].T,constPlane=1)
        #coord3DPlot(discMesh['nodes'])
        # absolute values
        #multiFreq1DAbsPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",p_a_array,p_a_analytic_array,0,"acoustic pressure","[Pa]")
        #multiFreq1DAbsPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",p_h_array,0,0,"thermal pressure","[Pa]")
        multiFreq1DAbsPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",v_vn_array,v_vn_analytic_array,0,"normal viscous velocity","[m/s]")
        #multiFreq1DAbsPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",v_vt_array,v_vt_analytic_array,0,"tangential viscous velocity","[m/s]")
        
        #multiFreq1DPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",p_a_array,p_a_analytic_array,0,"Acoustic pressure","[Pa]")
        #multiFreq1DPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",p_h_array,0,0,"thermal pressure","[Pa]")
        #multiFreq1DPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",v_vn_array,v_vn_analytic_array,0,"Normal viscous velocity","[m/s]")
        #multiFreq1DPlot(conf['freqList'],0,np.rad2deg(theta),"theta","[deg]",v_vt_array,v_vt_analytic_array,0,"Tangential viscous velocity","[m/s]")
        # real, imaginary and absolute values
        #multiFreq1DPlot(conf['freqList'][f],0,np.rad2deg(theta),"theta","[deg]",p_a_array[:,f],p_a_analytic_array[:,f],0,"Acoustic pressure","[Pa]")
        #multiFreq1DPlot(conf['freqList'][f],0,np.rad2deg(theta),"theta","[deg]",p_h_array[:,f],0,0,"Thermal pressure","[Pa]")
        #multiFreq1DPlot(conf['freqList'][f],0,np.rad2deg(theta),"theta","[deg]",v_vn_array[:,f],v_vn_analytic_array[:,f],0,"Normal viscous velocity","[m/s]")
        #multiFreq1DPlot(conf['freqList'][f],0,np.rad2deg(theta),"theta","[deg]",v_vt_array[:,f],v_vt_analytic_array[:,f],0,"Tangential viscous velocity","[m/s]")
        #quiver2DPlot(conf['freqList'][f],discMesh['nodes'],v_vx_array[:,f].real,v_vy_array[:,f].real,v_vz_array[:,f].real,"Real v_v","[m/s]",-45)
        #quiver3DPlot(conf['freqList'][f],discMesh['nodes'],v_vx_array[:,f].real,v_vy_array[:,f].real,v_vz_array[:,f].real,"Real v_v","[m/s]",-45)
        #singleValueFreqPlot(conf["freqList"][:,None],np.mean(np.abs(p_a_array), axis=0)[:,None],np.mean(np.abs(p_a_analytic_array), axis=0)[:,None])
     
        # field points
        if evaluateFieldPoints:
            # coordinate visualization
            coord2DPlot(FPcoord.T,conf['constCoord'])
            coord3DPlot(FPcoord)
            #contMeshPlot(fpMesh,"triangular",False,False,False,-25,0.4)
            # line results
            #line2DPlotFP(conf,FPcoord.T,f,p_a_fp_array,0,conf['constCoord'])
            #multiFreq1DPlot(conf['freqList'],FPcoord[:,0].T,0,"x","[m]",0,0,p_a_fp_array,"Acoustic pressure","[Pa]")
            # grid results
            triSurf3DPlotFP(conf['freqList'][f],FPcoord.T,p_a_fp_array[:,f],"p_a","[Pa]",conf['constCoord'],-45)   
            triSurf3DPlotFP(conf['freqList'][f],FPcoord.T,p_h_fp_array[:,f],"p_h","[Pa]",conf['constCoord'],-45)   
            #quiver3DPlot(conf['freqList'][f],FPcoord,v_vx_fp_array[:,f].real,v_vy_fp_array[:,f].real,v_vz_fp_array[:,f].real,"Real v_v","[m/s]",-45)
            #quiver2DPlot(conf['freqList'][f],FPcoord,v_vx_fp_array[:,f].real,v_vy_fp_array[:,f].real,v_vz_fp_array[:,f].real,"Real v_v","[m/s]",-45)
    
        #sys.exit()
    
    ##### POSTPROCESSING: EXPORT ##################################################
      
    if exportResults:
        
        from vtkExport import vtkExport_discNodesNodalCoord, vtkExport_ContNodesBoundaryValues,vtkExport_CellBoundaryValues, vtuExport_PointCloud, vtkExport_discGeometry, vtkExport_contGeometry
     
        #vtkExport_ContNodesBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in continuous nodes of testcase geometry
        #vtkExport_ContNodesBoundaryValues(fpMesh,p_fp_array,exportName) # export fieldpoint results in continuous nodes of fieldpoint geometry
        #vtkExport_CellBoundaryValues(contMesh,p_fp_array,exportName) # export fieldpoint results in center nodes of testcase geometry
        vtkExport_CellBoundaryValues(contMesh,p_a_array,exportName) # export constant node values of testcase geometry
        vtkExport_contGeometry(contMesh) # export coordinates of continuous geometry
        vtkExport_discGeometry(discMesh,conf) # export coordinates of discontinuous geometry
        #vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx) # export values and coordinates of boundary conditions    
        vtkExport_discNodesNodalCoord(discMesh,conf) # export normals and tangentials in discontinuous nodes as vector quantities  
        
        print("Export of .vtk files to ./'+exportName+' successfull!") 
                
    return #wd_dict
        
# ##### SYSTEM CALL #############################################################

if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys, re
    from plotting import multipage
    from matplotlib.pyplot import ion, ioff, show
    #import cProfile
    ion()
    #BEM3D()
    testcase = sys.argv[1] # if testcase should be given to BEM3D() as argument
    BEM3D(testcase)
    ioff()
    testcase_prefix = re.sub('\.vtu$', '', testcase)
    multipage(testcase_prefix+"_figures.pdf")
    #cProfile.run("BEM3D()",filename="BEMpyStats.prof") # to profile speed of code (visualize with conda snakeviz or pip tuna)
