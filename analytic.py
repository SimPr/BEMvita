#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from scipy import special as sp

def planeWave1Dduct(answer,conf,evalx):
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
    if answer == 'y':
        for x in range(len(evalx)):
            #A[x,0] = conf['rho']*conf['c']*v0*(1/(-1 +np.exp(2j*conf['k_a']*evalx[x])) -1) 
            #B[x,0] = conf['rho']*conf['c']*v0/(-1+ np.exp(2j*conf['k_a']*evalx[x]))
            #p_analytic[x,0] = A[x,0]*np.exp(1j*conf['k_a']*evalx[x])+B[x,0]*np.exp(-1j*conf['k_a']*evalx[x])
            p_analytic[x,0] = -conf['rho']*conf['c']*v0*np.exp(1j*conf['k']*evalx[x]) #wave equation solution
       
    elif answer == 'n':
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

def pulsatingSphereRadiation(answer,k,conf,theta,radii,numAnPts,nMax):
    """
    Evaluates the analytical solution of the complex acoustic pressure radiated by
    a pulsating sphere.
    Taken from Wu2000 (adapted to neg. harmonic ansatz), ISBN: 978-1-85312-570-6
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   theta        Anglular coordinates of the evaluation point
    [in]   radii        Radial coordinates of the evaluation point, representing the distances from the center of the sphere
    [in]   numAnPts     Number of spacial positions for analytical evaluation
    [in]   nMax         Maximum order for series expansion of hankel & bessel functions
    [out]  p_analytic   Analytical solution of complex acoustic pressure
    """
    
    p_analytic = np.zeros((numAnPts,1),dtype=complex)
    R = radii[0]
    if answer == 'y':
        p = R**2/radii*(-1j)*conf['rho']*conf['omega']/(1-1j*k*R)*np.exp(1j*k*(radii-R))
        #p = R**2/radii*(-1j)*conf['rho']*conf['omega']/(1-1j*k*R)*np.exp(1j*k*(radii-R))
    elif answer == 'n':
        p = R**2/radii*(-1j)*conf['rho']*conf['omega']/(1-1j*k*R)*np.exp(1j*k*(radii-R))
    p_analytic [:,0] = conf['intExt']*conf['vBC']*p # for exterior problem v points in neg. normal direction
    
    return p_analytic







