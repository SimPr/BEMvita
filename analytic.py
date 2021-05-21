#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from auxiliaryFunctions import hankel_firstkind, hankel_firstkind_mod
from scipy import special as sp

def planeWave1Dduct(conf,evalx):
    """
    Evaluates the analytic solution of the complex acoustic pressure 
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
    Note: Gives same solution as pulsatingSphereRadiation for radii = R.
    
    [in]   conf                 Dictionary including all model configuration parameters
    
    [out]  p_analytic_surf_abs  Analytical solution of absolute acoustic surface pressure
    """
    p_analytic_surf_abs = conf['rho']*conf['c']*conf['vBC']*conf['k']*conf['radius']/np.sqrt(1+conf['k']**2*conf['radius']**2)
    #print('Analytic solution for surface pressure: '+str(p_analytic_surf_abs)+' Pa')
    
    return p_analytic_surf_abs 

def pulsatingSphereScattering(conf,theta,radii,numAnPts,nMax,p0):
    """
    Evaluates the analytic solution of the complex acoustic pressure 
    for a plane wave scattered by a sphere.
    Taken from Marburg2017 p. 114, DOI: 10.1007/978-3-319-59038-7_3
    Note: Not tested yet.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   theta        Anglular coordinates of the evaluation point (chosen such that the shadow/illuminated zones of the sphere are located at theta = 0/n)
    [in]   radii        Radial coordinates of the evaluation point, representing the distances from the center of the sphere
    [in]   numAnPts     Number of spacial positions for analytical evaluation
    [in]   nMax         Maximum order for series expansion of hankel & bessel functions
    [in]   p0           Sound pressure amplitude of the incident wave
    
    [out]  p_analytic   Analytical solution of complex acoustic pressure
    """
    p_analytic = np.zeros((numAnPts,1),dtype=complex)
    R = radii[0]        
    arg = conf['k']*R
    arg2 = conf['k']*radii
    arg3 = np.cos(theta)
    Sum = 0
    
    for order in range(nMax):
        besselSph = sp.spherical_jn(order,arg2,derivative=False) # same as p_analytic_surf_abs*(np.exp(1j*arg2*arg3)
        hankelSph = besselSph+1j*sp.spherical_yn(order,arg2,derivative=False) # Hn=Jn+iYn
        deriv_besselSph = sp.spherical_jn(order,arg,derivative=True)
        deriv_hankelSph = deriv_besselSph + 1j*sp.spherical_yn(order,arg,derivative=True) 
        legendre = sp.lpmv(0,order,arg3)
        #print('bessel der:'+str(deriv_besselSph))
        #print('hankel der:'+str(deriv_hankelSph))
        #print('hankel:'+str(hankelSph))
        Sum += (1j)**order*(2*order+1)*legendre*(deriv_besselSph/deriv_hankelSph*hankelSph+besselSph)
    
    p_analytic [:,0] = -Sum*p0
    
    return p_analytic

def pulsatingSphereRadiation(conf,radii,numAnPts,nMax,SphericalPoints):
    """
    Evaluates the analytical solution of the complex acoustic pressure radiated by
    a pulsating sphere.
    Taken from Wu2000 (adapted to neg. harmonic ansatz), ISBN: 978-1-85312-570-6
    
    [in]   conf             Dictionary including all model configuration parameters
    [in]   radii            Radial coordinates of the evaluation point, representing the distances from the center of the sphere
    [in]   numAnPts         Number of spacial positions for analytical evaluation
    [in]   nMax             Maximum order for series expansion of hankel & bessel functions
    [in]   SphericalPoints  Boolean in order to check if SphericalPoints is used (this requires a proper treatment)
    
    [out]  p_analytic       Analytical solution of complex acoustic pressure
    """
    
    # creation of the array p_analytic depending on the situation        
    if SphericalPoints:
        numRadiaPts = conf['numRadialPts']
        
        if conf['constCoord'] == 2: # if z is constant the LOSSY solution doesn't depend on phi so
            numAnglePts = 1         # in order to match with the lossy solution, we need only 1 angular point (a little tricky)       
        else:
            numAnglePts = conf['numThetaPts']
            
        p_analytic = np.zeros((numRadiaPts,numAnglePts),dtype=complex)
        
    else:
        p_analytic = np.zeros((numAnPts,1),dtype=complex)
    
    # test if radii is an array or not
    try: R = radii[0]
    except TypeError: R = radii
    
    # compute the solution
    p = R**2/radii*(-1j)*conf['rho']*conf['omega']/(1-1j*conf['k']*R)*np.exp(1j*conf['k']*(radii-R))
    
    # fill the array p_analytic depending on the chosen points    
    if not SphericalPoints:
        p_analytic [:,0] = -conf['vBC']*p  
    else:
        if conf['constCoord'] == 2:
            for i in range(numAnglePts):
                p_analytic[:,i] = -conf['vBC']*p # for exterior problem v points in neg. normal direction
        else:
            for i in range(numAnglePts):
                p_analytic[:,i] = -conf['vBC']*p # for exterior problem v points in neg. normal direction
          
    return p_analytic

def oscillatingSphere(conf,discMesh,u0,theta,r,Lossy):
    """
    Evaluates the analytical solution of the complex acoustic pressure, normal and
    tangential viscous velocity by an oscillating sphere.
    Only the first order is considered. The thermal part is not taken into 
    account (but it doesn't havea huge impact compared to viscous losses)
    Taken from 'Elements of acoustics' by Temkin (1981) : section 6.9 (from page 434)
    Remark: adapted for exp(-j*omega*t) convention.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   discMesh     Dictionary containing the discontinuous mesh properties
    [in]   u0           Velocity of the oscillating sphere
    [in]   theta        Inclinaison angle of the points used for the plotting (convention in PHYSICS of the spherical coordinates)
    [in]   r            Distance of the points from the center of the sphere
    [in]   Lossy        Boolean parameter to choose between lossy problem or not

    [out]  p_a          Complex acoustic pressure
    [out]  v_t          Complex tangential viscous velocity
    [out]  v_n          Complex normal viscous velocity
    """
    
    # characteristic of the problem under study
    k = conf['k'] # (lossless) wavenumber
    omega = conf['omega'] # angular frequency
    rho_0 = conf['rho'] # density
    a = conf['radius'] # radius of the sphere
        
    if Lossy:    
        # characteristics of the lossy problem under study
        k_v = conf['k_v'] # viscous wavenumber

        # parameters
        ka = k*a
        Ka = k_v*a
    
        # initialize matrices
        A = np.zeros((2,2),dtype=complex) # matrix used for the determination of coefficients A1 and B1
        b = u0*np.ones((2,), dtype=float) # vector used for the determination of coefficients A1 and B1
        
        # 1st kind 1st order Hankel function and derivative
        h1_ka,dh1_ka = hankel_firstkind(ka)
        h1_Ka_lin,dh1_Ka_lin = hankel_firstkind_mod(Ka,Ka)
        
        # computation of the coefficients matrix for A1 and B1
        A[0][0] = 3*1j*k*dh1_ka
        A[0][1] = -6*1j/a*h1_Ka_lin
        A[1][0] = 3*1j/a*h1_ka
        A[1][1] = -3*1j/a*(Ka*dh1_Ka_lin + h1_Ka_lin)
    
        # solve the problem
        sol = np.linalg.solve(A,b)
        
        # get the results
        A1 = sol[0]
        B1_exp_Ka = sol[1]
                    
        ### computation of pressure potential and acoustic pressure
        # get values of Hankel functions at the previously computed nodes
        h1_kr, _ = hankel_firstkind(k*r)    
        # get the potential 
        phi = 3*1j*A1*h1_kr*np.cos(theta)    
        # get the acoustic pressure
        p_a = 1j*rho_0*omega*phi
        
        ### computation of normal and tangential viscous velocity
        # get values of Hankel functions at the previously computed nodes
        h1_kvr_lin, dh1_kvr_lin = hankel_firstkind_mod(k_v*r,Ka)
        # get the normal velocity
        v_n = -6*1j*k*B1_exp_Ka/(k*r)*h1_kvr_lin*np.cos(theta)   
        # get the tangential viscous velocity
        v_t = -1j*3/r*B1_exp_Ka*(k_v*r*dh1_kvr_lin +  h1_kvr_lin)*np.sin(theta)
        
    else:
        # coefficient needed for the determination of the acoustic pressure
        A1 = -rho_0*omega*a*u0*np.exp(-1j*k*a)/(1-2/(k*a)**2-2/(1j*k*a))
        
        ### computation of the acoustic pressure
        # get values of the second kind and first order Hankel function
        h2_kr = -np.exp(1j*k*r)/(k*r)*(1-1/(1j*k*r))
        # get the acoustic pressure
        p_a = A1*h2_kr*np.cos(theta)
        # viscous velocity doesn't exist in lossless case
        v_t,v_n = 0,0
        
    return p_a,v_t,v_n






