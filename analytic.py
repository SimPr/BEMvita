#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from scipy import special

def planeWave1Dduct(conf,evalx):
    """
    Evaluates the analytic solution of the complex-valued acoustic pressure 
    for quasi onedimensional wave propagation at given 1D coordinates 
    inside a long narrow duct.
    Taken from Marburg2017 pp. 80-84, DOI: 10.1007/978-3-319-59038-7_3
    Note: Somehow doesn't work for different values of Y then 1/rho*c.
    
    [in]   conf            Dictionary including all model configuration parameters
    [in]   evalx           1D positions for evaluation of the analytical solution
    [out]  p_analytic      Analytical solution of complex acoustic pressure
    """

    p_analytic = np.zeros((len(evalx),1),dtype=complex)
    A = np.zeros((len(evalx),1),dtype=complex)
    B = np.zeros((len(evalx),1),dtype=complex)
    Y0 = 0
    Yl = conf['rho']*conf['c']*conf['YBC']
    v0 = conf['vBC']
    vl = 0

    for x in range(len(evalx)):
        A[x,0] = -conf['rho']*conf['c']*(v0*(1+Yl)*np.exp(-1j*conf['k']*evalx[x] + vl*(1-Y0)))/((1+Y0+Yl+Y0*Yl)*np.exp(-1j*conf['k']*evalx[x])-(1-Y0-Yl+Y0*Yl)*np.exp(1j*conf['k']*evalx[x]))
        B[x,0] = -conf['rho']*conf['c']*(v0*(1-Yl)*np.exp(1j*conf['k']*evalx[x]+ vl*(1+Y0)))/((1+Y0+Yl+Y0*Yl)*np.exp(-1j*conf['k']*evalx[x])-(1-Y0-Yl+Y0*Yl)*np.exp(1j*conf['k']*evalx[x]))
        p_analytic[x,0] = A[x,0]*np.exp(1j*conf['k']*evalx[x])+B[x,0]*np.exp(-1j*conf['k']*evalx[x])
    
    return p_analytic

def pulsatingSphereSurf_abs(conf):
    """
    Evaluates the analytic solution of the sound pressure magnitude
    at the surface of a pulsating sphere.
    Taken from Marburg2017 pp. 112-113, DOI: 10.1007/978-3-319-59038-7_3
    Note: Gives same solution as pulsatingSphere for radii = R.
    
    [in]   conf                 Dictionary including all model configuration parameters
    [out]  p_analytic_surf_abs  Analytical solution of absolute acoustic surface pressure
    """
    p_analytic_surf_abs = conf['rho']*conf['c']*conf['vBC']*conf['k']*conf['radius']/np.sqrt(1+conf['k']**2*conf['radius']**2)
    #print('Analytic solution for surface pressure: '+str(p_analytic_surf_abs)+' Pa')
    
    return p_analytic_surf_abs

def pulsatingSphere(conf,radii,numAnPts):
    """
    Evaluates the analytical solution of the complex-valued acoustic pressure 
    radiated by a pulsating sphere.
    Taken from Wu2000 (adapted to neg. harmonic ansatz), ISBN: 978-1-85312-570-6
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   radii        Radial coordinates of the evaluation point, representing the distances from the center of the sphere
    [in]   numAnPts     Number of spacial positions for analytical evaluation
    [out]  p_analytic   Analytical solution of complex acoustic pressure
    """
    
    p_analytic = np.zeros((numAnPts,1),dtype=complex)
    R = conf['radius']   
    p = (-1j)*conf['omega']*conf['rho']*R**2/(1-1j*conf['k']*R)*np.exp(1j*conf['k']*(radii-R))/radii
    p_analytic [:,0] = conf['intExt']*conf['vBC']*p # for exterior problem v points in neg. normal direction
    
    return p_analytic

def scatteringSphere(conf,phi,radii,numAnPts,nMax,p0):
    """
    Evaluates the analytic solution of the complex-valued acoustic pressure 
    for a plane wave scattered by a sphere.
    Taken from Marburg2017 p. 114, DOI: 10.1007/978-3-319-59038-7_3
    Note: Not tested yet.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   phi        Anglular coordinates of the evaluation point (in radians; chosen such that the shadow/illuminated zones of the sphere are located at theta = 0/n)
    [in]   radii        Radial coordinates of the evaluation point, representing the distances from the center of the sphere
    [in]   numAnPts     Number of spacial positions for analytical evaluation
    [in]   nMax         Maximum order for series expansion of hankel & bessel functions
    [in]   p0           Sound pressure amplitude of the incident wave
    [out]  p_analytic   Analytical solution of complex acoustic pressure
    """
    p_analytic = np.zeros((numAnPts,1),dtype=complex)
    R = conf['radius']        
    arg = conf['k']*R
    arg2 = conf['k']*radii
    arg3 = np.cos(phi)
    Sum = 0
    
    for order in range(nMax):
        besselSph = special.spherical_jn(order,arg2,derivative=False) # same as p_analytic_surf_abs*(np.exp(1j*arg2*arg3)
        hankelSph = besselSph+1j*special.spherical_yn(order,arg2,derivative=False) # Hn=Jn+iYn
        deriv_besselSph = special.spherical_jn(order,arg,derivative=True)
        deriv_hankelSph = deriv_besselSph + 1j*special.spherical_yn(order,arg,derivative=True) 
        legendre = special.lpmv(0,order,arg3)
        Sum += (1j)**order*(2*order+1)*(deriv_besselSph/deriv_hankelSph)*legendre*hankelSph + besselSph
    
    p_analytic [:,0] = -Sum*p0
    
    return p_analytic

def oscillatingSphere(conf,discMesh,theta):
    """
    Evaluates the analytical solution of the complex-valued acoustic pressure 
    emitted by an oscillating sphere.
    Taken from 'Elements of acoustics' by Temkin (1981) : section 6.9 (from page 434)
    Remark: Only first order hankel functions are considered. Adapted for exp(-j*omega*t) convention.
    Not tested yet.
    
    [in]   conf             Dictionary including all model configuration parameters
    [in]   discMesh         Dictionary containing the discontinuous physical mesh properties
    [in]   theta            Inclination angle wrt the polar axis z (in radians)
    [out]  p_analytic       Analytical solution of complex acoustic pressure
    """
    
    # characteristic of the problem under study
    k = conf['k'] # lossless acoustic wavenumber
    u0 = conf['vBC']
    omega = conf['omega'] # angular frequency
    rho_0 = conf['rho'] # density
    R = conf['radius'] # radius of the sphere
                  
    # 2nd kind 1st order Hankel function
    h2 = -np.exp(1j*k*R)/(k*R)*(1-1/(1j*k*R))
    # intermediate coefficient
    C1 = -rho_0*omega*R*u0*np.exp(-1j*k*R)/(1-2/(k*R)**2-2/(1j*k*R))
    # acoustic pressure
    p_analytic = C1*h2*np.cos(theta)
        
    return p_analytic

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

def hankel_firstkind(X):
    """
    Compute the value of the Hankel function of first kind and first order and
    its derivative.
    
    [in]   X             Argument of the function  
    [out]  H1_1          Value of the Hankel function at point (or array) X
    [out]  dH1_1         Value of the derivative of the Hankel function at point (or array) X
    """

    h1 = np.exp(1j*X)/X*(1./(1j*X)-1);
    dh1 = np.exp(1j*X)/X*(-1j+2./X+2*1j/(X**2));

    return h1,dh1

def hankel_firstkind_mod(X,Xn):
    """
    Compute the value of the Hankel function of first kind and first order and
    its derivative. This is modified in order to avoir huge values.
    
    [in]   X             Argument of the function
    [in]   Xn            
    [out]  h1            Value of the Hankel function at point (or array) X
    [out]  dh1           Value of the derivative of the Hankel function at point (or array) X
    """

    h1_mod = np.exp(1j*(X-Xn))/X*(1./(1j*X)-1);
    dh1_mod = np.exp(1j*(X-Xn))/X*(-1j+2./X+2*1j/(X**2));

    return h1_mod,dh1_mod

def viscousOscillatingSphere(conf,discMesh,theta):
    """
    Evaluates the analytical solution of the complex-valued acoustic pressure and 
    normal and tangential viscous velocity emitted by an oscillating sphere.
    While the boundary viscosity is taken into account, the thermal impact is omitted.
    This is a legitimate assumption, since the thermal losses are far less domininant. 
    Taken from 'Elements of acoustics' by Temkin (1981) : section 6.9 (from page 434)
    Remark: Only first order hankel functions are considered. Adapted for exp(-j*omega*t) convention.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   discMesh     Dictionary containing the discontinuous physical mesh properties
    [in]   theta        Inclination angle wrt the polar axis z (in radians)
    [out]  p_a          Complex acoustic pressure
    [out]  v_n/t        Complex normal/tangential viscous velocity
    """
    
    # characteristic of the problem under study
    k = conf['k'] # (lossless) wavenumber
    u0 = conf['vBC']
    omega = conf['omega'] # angular frequency
    rho_0 = conf['rho'] # density
    R = conf['radius'] # radius of the sphere
   
    # characteristics of the lossy problem under study
    k_v = conf['k_v'] # viscous wavenumber

    # initialize matrices
    A = np.zeros((2,2),dtype=complex) # matrix used for the determination of coefficients A1 and B1
    b = u0*np.ones((2,), dtype=float) # vector used for the determination of coefficients A1 and B1
    
    # 1st kind 1st order Hankel function and derivative
    h1_kR,dh1_kR = hankel_firstkind(k*R)
    h1_kvR_lin,dh1_kvR_lin = hankel_firstkind_mod(k_v*R,k_v*R)
    
    # computation of the coefficients matrix for A1 and B1
    A[0][0] = 3*1j*k*dh1_kR
    A[0][1] = -6*1j/R*h1_kvR_lin
    A[1][0] = 3*1j/R*h1_kR
    A[1][1] = -3*1j/R*(k_v*R*dh1_kvR_lin + h1_kvR_lin)

    # solve the problem
    sol = np.linalg.solve(A,b)
    
    # get the results
    A1 = sol[0]
    B1_exp_kvR = sol[1]
                 
    # get the potential 
    phi = 3*1j*A1*h1_kR*np.cos(theta)    
    # get the acoustic pressure
    p_a = 1j*rho_0*omega*phi
    # get the normal velocity
    v_n = -6*1j*k*B1_exp_kvR/(k*R)*h1_kvR_lin*np.cos(theta)   
    # get the tangential viscous velocity
    v_t = -1j*3/R*B1_exp_kvR*(k_v*R*dh1_kvR_lin +  h1_kvR_lin)*np.sin(theta)
   
    return p_a[:,None],v_n[:,None],v_t[:,None]

