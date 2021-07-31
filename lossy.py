#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 26 15:18:25 2021

@author: Ketsara 
"""
from kernel import matrixAssembly
from shapeIntFunc import get_dN
from localCoordinates import evalDiscLocCoord
from errorMeasures import discreteErrorNorm
import numpy as np
from matplotlib import pyplot
from scipy.io import savemat

### Pre-processing ###   
def calcnormvec(shapeFuncDeriv,elCoord,intExt):
    """
    Calculate the unit normal vector, the Jacobian matrix
    and its determinant for the isoparametric mapping.
    Taken from [Wu2000 p. 53].
    
    [in]     shapeFuncDeriv   First derivarive of the continuous shape functions evaluated at either the gaussian points x or the collocation points y 
    [in]     elCoord          Real space coordinates of the continous nodes on the current element
    [in]     intExt           Direction of normal vector, depending on interior/exterior analysis type
    [out]    nVec_unit        Unit normal vector in gaussian or collocation points
    [out]    tVec1_unit        Unit normal vector in gaussian or collocation points
    [out]    tVec2_unit        Unit normal vector in gaussian or collocation points
   
    """
    J = np.matmul(shapeFuncDeriv,elCoord) # jacobian matrix
    tVec1 = J[:,0,:] # tangential vectors
    tVec2_temp = J[:,1,:]
    nVec = np.cross(tVec1,tVec2_temp) # normal vector
    Jdet = np.linalg.norm(nVec,axis=1) # jacobian determinante
    nVec_unit = nVec/Jdet[:,None]*intExt # unit normal vector
    tVec1_unit = tVec1/np.linalg.norm(tVec1,axis=1)[:,None] # unit normal vector
    tVec2 = np.cross(nVec_unit,tVec1_unit)
    tVec2_unit = tVec2/np.linalg.norm(tVec2,axis=1)[:,None]
   
    return nVec_unit,tVec1_unit,tVec2_unit

def addConfig(conf):
    """
    Additional configuartion for lossy computation
    [in]  conf   Dictionary including all testcase specific configuration parameters
    [out]  conf   Dictionary including all testcase specific configuration parameters
    """
    
    # material properties (air)
    #T0 = 293.15 #[K] temperature
    mu_air = 1.825*10**(-5) # [kg/m.s] viscosity 
    eta_air = 0.6*mu_air# [kg/m*s]bulk viscosity
    c_p = 1007.# [J/kg.K] specific heat at constant pressure 
    #c_v = 0.718 # [KJ/kg.K] specific heat at constant volumn
    gamma = 1.40 # ratio between specific heat constant 
    lambha = 2.514*10**(-2)  # [W/m .K] thermal conductivity 
    M_molar = 0.0289644 # [kg/mol] mass molar of air
    R = 8.3144626 # [J/K/mol] gas constant
    r = R/M_molar # [J/K/kg] mass-specific gas constant
    omega = conf['omega']
    c = 343.
    rho = 1.204
    k = omega/c
    
    beta = rho*r #the increase in pressure per unit increase in temperature at constant density

    
    #characteristic length
    l_v = (eta_air + 4/3*mu_air)/(rho*c) #viscous characteristic length 
    l_h = lambha/(rho*c*c_p) #thermal characteristic length
    
    #acoustic, thermal and viscous wave number 
    conf['k_a'] = (k**2/(1.-1j*k*(l_v+(gamma-1.)*l_h)-k**2*l_h*(gamma-1)*(l_h-l_v)))**(1/2) # acoustic wavenumber 
    conf['k_h'] = (+1j*k/l_h*(1.+1j*k*(gamma-1.)*(l_h-l_v)))**(1/2) # thermal wavenumber            
    conf['k_v'] = (+1j*rho*omega/mu_air)**(1/2) # viscous wavenumber
    
    
    #Frequency-dependent constant relate pressure and temp. fluctuations
    conf['tau_a'] = (gamma-1.)/(beta*gamma)*1./(1.+1j*1./k*l_h*conf['k_a']**2)
    conf['tau_h'] = (gamma-1.)/(beta*gamma)*1./(1.+1j*1./k*l_h*conf['k_h']**2)
    
    #parameters phi
    conf['phi_a'] = 1j/(rho*omega)*1./(1.+1j*1./k*l_v*conf['k_a']**2)
    conf['phi_h'] = 1j/(rho*omega)*1./(1.+1j*1./k*l_v*conf['k_h']**2)
    
    return conf

def dNiDisc(elementType,polynomialOrder,numPhysNodes,alpha,eta):
    """
    Evaluate discontinuous interpolation function derivative 
    """
    
    etaX = eta[:,0]
    etaY = eta[:,1]
              
    alphaFac1 = 1-alpha
    alphaFac2 = 1-3*alpha
    
    lengthEqualizer = np.ones_like(etaX)
    
    # 2D
    if polynomialOrder == 0:
        dNDisc = np.array([[0*lengthEqualizer,0*lengthEqualizer,0*lengthEqualizer]]) # 1-node triangle or quadrangle
    elif elementType == "triangular" and polynomialOrder == 1:
        dNDisc = np.array([[-lengthEqualizer/alphaFac2,-lengthEqualizer/alphaFac2,0*lengthEqualizer],
                             [lengthEqualizer/alphaFac2,0*lengthEqualizer,0*lengthEqualizer],
                             [0*lengthEqualizer,lengthEqualizer/alphaFac2,0*lengthEqualizer]]) # 3-node triangle
    elif elementType == "quadrilateral" and polynomialOrder == 1:
        dNDisc = np.array([[-1/(2*alphaFac1)*(1/2-etaY/(2*alphaFac1)),
                           -1/(2*alphaFac1)*(1/2-etaX/(2*alphaFac1)), 0*lengthEqualizer],
                          [1/(2*alphaFac1)*(1/2-etaY/(2*alphaFac1)),
                           -1/(2*alphaFac1)*(1/2+etaX/(2*alphaFac1)), 0*lengthEqualizer],
                          [1/(2*alphaFac1)*(1/2+etaY/(2*alphaFac1)),
                           1/(2*alphaFac1)*(1/2+etaX/(2*alphaFac1)), 0*lengthEqualizer],
                          [-1/(2*alphaFac1)*(1/2+etaY/(2*alphaFac1)),
                           1/(2*alphaFac1)*(1/2-etaX/(2*alphaFac1)), 0*lengthEqualizer]]) 
    elif elementType == "triangular" and polynomialOrder == 2:
        dNDisc  = np.array([[-4*(1-etaX-etaY-alpha)/alphaFac2**2 + 1/alphaFac2, 
                            -4*(1-etaX-etaY-alpha)/alphaFac2**2 + 1/alphaFac2,
                            0*lengthEqualizer],
                          [(4/alphaFac2**2)*(etaX-alpha) - 1/alphaFac2,
                           0*lengthEqualizer,
                           0*lengthEqualizer],
                          [0*lengthEqualizer,
                           (4/alphaFac2**2)*(etaY-alpha) - 1/alphaFac2*lengthEqualizer,
                           0*lengthEqualizer],
                          [4/alphaFac2**2*(1-2*etaX-etaY),
                           (-4/alphaFac2**2)*(etaX - alpha),
                           0*lengthEqualizer],
                          [(4/alphaFac2**2)*(etaY-alpha),
                           (4/alphaFac2**2)*(etaX-alpha),
                           0*lengthEqualizer],
                          [(-4/alphaFac2**2)*(etaY-alpha),
                           (4/alphaFac2**2)*(1-etaX-2*etaY),
                           0*lengthEqualizer]]) # 6-node second order triangle
    # elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 8:
    #     Ndisc = np.array([[]])  # 8-node second order quadrangle
    elif elementType == "quadrilateral" and polynomialOrder == 2 and numPhysNodes == 9:
        dNDisc = np.array([[(etaX/alphaFac1**2-1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),
                            (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY/alphaFac1**2-1/(2*alphaFac1)),
                            0*lengthEqualizer],
                          [(etaX/alphaFac1**2+1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),
                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY/alphaFac1**2-1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2+1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),
                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(etaY/alphaFac1**2+1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2-1/(2*alphaFac1))*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),
                            (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(etaY/alphaFac1**2+1/(2*alphaFac1)),
                            0*lengthEqualizer],
                          [-2*etaX/alphaFac1**2*(etaY**2/(2*alphaFac1**2)-etaY/(2*alphaFac1)),
                           (1-etaX**2/alphaFac1**2)*(etaY/alphaFac1**2-1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2+1/(2*alphaFac1))*(1-etaY**2/alphaFac1**2),
                           (etaX**2/(2*alphaFac1**2)+etaX/(2*alphaFac1))*(-2*etaY/alphaFac1**2),
                           0*lengthEqualizer],
                          [-2*etaX/alphaFac1**2*(etaY**2/(2*alphaFac1**2)+etaY/(2*alphaFac1)),
                           (1-etaX**2/alphaFac1**2)*(etaY/alphaFac1**2+1/(2*alphaFac1)),
                           0*lengthEqualizer],
                          [(etaX/alphaFac1**2-1/(2*alphaFac1))*(1-etaY**2/alphaFac1**2),
                           (etaX**2/(2*alphaFac1**2)-etaX/(2*alphaFac1))*(-2*etaY/alphaFac1**2),
                           0*lengthEqualizer],
                          [-2*etaX/alphaFac1**2*(1-etaY**2/alphaFac1**2),
                           (1-etaX**2/alphaFac1**2)*(-2*etaY/alphaFac1**2),
                           0*lengthEqualizer]]) # 9-node second order quadrangle
    else: raise ValueError('Not supported element type!')
    
    return dNDisc.T

### Processing ###

def DTmatrix(conf,discMesh,contMesh):
    """
    DT Matrix 
    [in]  conf    Dictionary including all testcase specific configuration parameters
    [in]  discMesh     Dictionary of discontinupus Mesh
    [in]  contMesh     Dictionary of Continuous Mesh
    
    
    [out]  DT1,DT2   matrices implement tagnetial derivative / shape = numNodesxnumNodes
    """
     
    #disc derivtaive of interpolation function 
    eta = evalDiscLocCoord(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'])  
    dNDisc = dNiDisc(conf['elementShape'],conf['polynomialOrder'],conf['numPhysNodes'],conf['discAlpha'],eta) 
    dNDdx = dNDisc[:,0,:]
    dNDdy = dNDisc[:,1,:]
    dNDdz = dNDisc[:,2,:]

    #vectors for isomatric mapping
    shapeFuncDeriv = get_dN(contMesh['elementType'],eta)

    #assembly global DT matrix
    DT1 = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) 
    DT2 = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=complex) 
    J3D = np.zeros((3,3),dtype = complex)
    J3D_inv = np.zeros((3,3),dtype = complex)
    for el in range(contMesh['numElements']): # element loop
    
        # extract nodal information on physical continous mesh
        elindices = contMesh['elements'][el,:] # cont node ids of the current element
        elCoord = contMesh['nodes'][elindices, :] # cont nodal coordinates of the current element
        
        #get normal and tangential vectors for 3D matrix
        J = np.matmul(shapeFuncDeriv,elCoord)
        tvec1 = J[:,0,:] # tangential vectors
        tvec2 = J[:,1,:]
        nvec = np.cross(tvec1,tvec2) # normal vector
        DiscIntFunc_g = np.zeros((conf['numPhysNodes'],3,conf['numPhysNodes']),dtype=float)
        for nnode in range(discMesh['numNodPerEl']):
            #Calculate the invert 3D Jacobian matrix > J3D_inv = 3x3 for each node of the element
            J3D = [[tvec1[nnode,0],tvec1[nnode,1],tvec1[nnode,2]],
                       [tvec2[nnode,0],tvec2[nnode,1],tvec2[nnode,2]],
                       [nvec[nnode,0],nvec[nnode,1],nvec[nnode,2]]]
            J3D_inv = np.linalg.inv(J3D)
            
            #derivatives of the interpolation functions in global coordinates
            DiscIntFunc_g[nnode,:,:] = np.matmul(J3D_inv,np.row_stack((dNDdx[nnode,:],dNDdy[nnode,:],dNDdz[nnode,:])))
        _,tvec1_unit,tvec2_unit = calcnormvec(shapeFuncDeriv,elCoord,conf['intExt'])
        dt1 = np.matmul(tvec1_unit[:,None],DiscIntFunc_g)
        dt2 = np.matmul(tvec2_unit[:,None],DiscIntFunc_g) 
        # store them in the global matrices
        DT1[discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1),discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = dt1[:,0,:]
        DT2[discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1),discMesh['numNodPerEl']*el:discMesh['numNodPerEl']*(el+1)] = dt2[:,0,:]
        

    return DT1,DT2

def lossyassembly(conf,discMesh,contMesh,veloIdx,admIdx):
    """
    DT Matrix 
    [in]  conf     Dictionary including all testcase specific configuration parameters
    [out]  conf    Assemblied matrix A, Matrix mulitipliaction between matrix A and b of parameters 
    """
    
    # Acoustic matrix conf,discMesh,contMesh,numCollocFieldPoints,pointsCoord,performSing
    B_a,A_a,C0_a  = matrixAssembly(conf['k_a'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],True)
    A_a += np.diag(C0_a[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
    
    # Thermal matrix
    B_h,A_h,C0_h   = matrixAssembly(conf['k_h'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],True)
    A_h += np.diag(C0_h[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
              
    # Viscous matrix
    B_v,A_v,C0_v   = matrixAssembly(conf['k_v'],conf,discMesh,contMesh,discMesh['numNodes'],discMesh['nodes'],True)
    A_v += np.diag(C0_v[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)
    
    #DT Matrix 
    DT1, DT2 = DTmatrix(conf,discMesh,contMesh)  
    
    ## initialize Nueman boundary condition 
    #admittance Y =0
    #p_i = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=float) # incident pressure 
    Y = np.zeros((1,discMesh['numNodes']),dtype=float)
    Y = np.diag(Y[0]) # diagonal matrix for admittance
            
    # Velocity in local coordinates
    vs = np.zeros((discMesh['numNodes'],1),dtype=float)
    vs[veloIdx,0] = conf['vBC'] # column vector for velocity
   
    #Normal, tangential1 tangential2 vector 
    N,T1,T2 = discMesh['nodalnvec'],discMesh['nodaltvec1'],discMesh['nodaltvec2']  
           
    ###Matrix assembly 
    #constant multiplication
    c1 = conf['tau_a']/conf['tau_h']
    c2 = conf['phi_a']-(c1*conf['phi_h'])
    BAv = np.matmul(np.linalg.inv(B_v),A_v) #shape: elements x elements
    BAa = np.matmul(np.linalg.inv(B_a),A_a)
    BAh = np.matmul(np.linalg.inv(B_h),A_h)
       
    #Row1 
    A1_1 = (conf['phi_a']*BAa)-(conf['phi_h']*BAh*c1)
    A1_2 = np.diag(N[:,0])
    A1_3 = np.diag(N[:,1])
    A1_4 = np.diag(N[:,2])
    A1 = np.hstack((A1_1,A1_2,A1_3,A1_4)) ##shape: elements x 4elements
            
    #Row2 - null divergence 
    A2_1 = np.zeros((discMesh['numNodes'],discMesh['numNodes']),dtype=float) 
    A2_2 = (N[:,[0]]*BAv)+(T1[:,[0]]*DT1)+(T2[:,[0]]*DT2)
    A2_3 = (N[:,[1]]*BAv)+(T1[:,[1]]*DT1)+(T2[:,[1]]*DT2)
    A2_4 = (N[:,[2]]*BAv)+(T1[:,[2]]*DT1)+(T2[:,[2]]*DT2)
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
    
    
    A = np.row_stack((A1,A2,A3,A4))

    
    return A,BAv,BAa,BAh

### Post-processing ###
##Analytical

def sph_hankel(z):
    """
    [in]   z    input; wave number/ wave number times radius
    [out]  h1,dh1   spherical hankel function 1st kind 1st order and its derivative
                    Shape (numnodes,1)
    """

    h1 = np.exp(1j*z)/z*(1./(1j*z)-1)
    dh1 = np.exp(1j*z)/z*(-1j+2./z+2*1j/(z**2))

    return h1,dh1

def exp_sph_hankel(z,zn):
    """
    [in]   z    input; wave number/ wave number times radius
    [in]   zn    input; wave number/ wave number times radius        
    [out]  h1,dh1   spherical hankel function 1st kind 1st order and its derivative
                    Shape (numnodes,1)
    """
    #returns spherical hankel function 1st kind 1st order and its derivative
    #multiplied with exp(j*zn) in order to scale for large imaginary arguments
    exp_h1=np.exp(1j*(z-zn))/z*(1./(1j*z)-1)
    exp_dh1=np.exp(1j*(z-zn))/z*(-1j+2./z+2*1j/(z**2))

    
    return exp_h1,exp_dh1

def SphereFirstOrder(conf,numnodes,theta):
    ##Peter Møller Juhl & Vicente Cutanda Henriquez 03-2012
    ##Follow Matlab code from DTU
    #Reference solution with losses for sphere case
    
    rho = 1.204
    c = 343.
    
    #calculation including losses (uses exp(-jwt) convention)
    kv=conf['k_v']
    Ka=kv*conf['radius']
    ka=conf['k_a']*conf['radius'] #wave number times radius
    
    #Note that here ka is wavenumber times radius - not acoustic wavenumber
    #Setup and solve (6.9.14-15)
    
    h1_ka, dh1_ka = sph_hankel(ka) #single value
    h1_Ka, dh1_Ka = exp_sph_hankel(Ka,Ka) #single value
    a11=3*1j*conf['k_a']*dh1_ka
    a12=-6*1j/conf['radius']*h1_Ka
    a21=3*1j/conf['radius']*h1_ka
    a22=-3*1j/conf['radius']*(Ka*dh1_Ka+h1_Ka)
    A = [[a11,a12], 
         [a21,a22]]
    
    b = [conf['vBC'],conf['vBC']] 
    Ab = np.linalg.solve(A,b)
    A1 =Ab[0] 
    exp_beta_B1 =Ab[1]
  
    #calculation including losses (uses exp(jwt) convention)
    
    #Find pressure potential (6.9.2)
    kar=conf['radius']*conf['k_a'] #(numnodes,1)
    h1_kr,dh1_kr =sph_hankel(kar) #(numnodes,1)
    phi=1j*3*A1*h1_kr*np.cos(theta)#*np.exp(-1j*conf['k']*(radii-radii[0]))
    p=1j*rho*c*conf['k_a']*phi #(6.7.17)
    
    #Find radial velocity (6.9.11) with n=1
    exp_h1_Kr,exp_dh1_Kr =exp_sph_hankel(Ka,Ka)
    #v_n=-6*1j*conf['k_a']*(A1*dh1_kr*exp_beta_B1/kar*exp_h1_Kr)*np.cos(theta)
    #v_nA=1j*3*conf['k_a']*A1*dh1_kr*np.cos(theta)
    v_nV=6*1j*conf['k_a']*exp_beta_B1/kar*exp_h1_Kr*np.cos(theta)  
     
    #Find theta component of velocity (6.9.13) with n=1
    #v_t=1j*3/(conf['radius']*(A1*h1_kr-exp_beta_B1*(Kvr*exp_dh1_Kr+exp_h1_Kr))*(-np.sin(theta)))
    #v_tA=1j*3/(conf['radius']*(A1*h1_kr)*(np.sin(theta)))
    v_tV=1j*-3/conf['radius']*exp_beta_B1*(Ka*exp_dh1_Kr + exp_h1_Kr)*np.sin(theta)
    
    
    return p,v_nV,v_tV

def plotsurface(discMesh,p_a,conf,p_fp_array,p_AN,v_nvAN,v_tvAN,vecn,vect_s):
    ##Follow Matlab code from DTU
    #Result between numerical and analytical solution are plotted against angles
        nodes = discMesh['nodes']

        # computation of theta with the help of cartesian coordinates
        theta = np.arccos(nodes[:,2]/conf['radius'])*180/np.pi
        savemat('theta.mat',{'theta':theta})
        # extract acoustic pressure and global viscous velocity
        # plot of acoustic pressure
        pyplot.figure(0)
        pyplot.plot(theta,np.abs(p_a),'ro',theta,np.abs(p_AN),'go')
        pyplot.xlabel('Angle, deg.')
        pyplot.ylabel('Acoustic pressure, Pa')
        pyplot.legend(['BEM','Analytical'])
               
        # plot of tangential viscous velocity
        pyplot.figure(1)
        pyplot.plot(theta,np.abs(vect_s),'ro',theta,np.abs(v_tvAN),'go')
        pyplot.xlabel('Angle, deg.')
        pyplot.ylabel('Tangential viscous velocity, m/s')
        pyplot.legend(['BEM','Analytical'])
    
        # plot of normal viscous velocity
        pyplot.figure(2)
        pyplot.plot(theta,np.abs(vecn),'ro',theta,np.abs(v_nvAN),'go')
        pyplot.xlabel('Angle, deg.')
        pyplot.ylabel('Normal viscous velocity, m/s')
        pyplot.legend(['BEM','Analytical'])
        
        return 

def Errorsphere(discMesh,size,p_a,v_x,v_y,v_z,p_AN,v_nvAN,v_tvAN):
        #Simple Error between analytical and numerical results
        # computation of the local viscous vectors
        N,T1,T2 = discMesh['nodalnvec'],discMesh['nodaltvec1'],discMesh['nodaltvec2']
    
        vecn = N[:,[0]]*v_x + N[:,[1]]*v_y + N[:,[2]]*v_z
        vecn = vecn.flatten()
        vect1= T1[:,[0]]*v_x + T1[:,[1]]*v_y + T1[:,[2]]*v_z
        vect1 = vect1.flatten()
        vect2= T2[:,[0]]*v_x + T2[:,[1]]*v_y + T2[:,[2]]*v_z
        vect2 = vect2.flatten()
        vect_s = np.sqrt(np.abs(vect1)**2 + np.abs(vect2)**2)
        
        
        v_tvAN = np.abs(v_tvAN)
      
        #Error determination
        err_pa =np.mean((np.abs(p_AN-p_a))/np.max(np.abs(p_AN)))
        #eps, epsRel =  discreteErrorNorm(p_AN,p_a,size)
        err_vn =np.mean((np.abs(v_nvAN-vecn))/np.max(np.abs(v_nvAN)))
        err_vt =np.mean((np.abs(v_tvAN-vect_s))/np.max(np.abs(v_tvAN)))
        
        #savemat('v_nvAN.mat',{'v_nvAN':v_nvAN}) 
        #savemat('vecn.mat',{'vecn':vecn})  
        
        print("Acoustic pressure error: "+ str(err_pa))
        print("Normal viscous velocity error: "+ str(err_vn))
        print("Tangential viscous velocity error: "+ str(err_vt))
       
    
        return vecn,vect1,vect2,vect_s
