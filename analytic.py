#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from scipy import special as sp

def planeWave1Dduct(conf,evalx):
    """
    Evaluate the analytic solution of the duct problem at several positions x
    (Kaltenbacher S. 81)
    somehow doesn't work for different values of Y then 1/rho*c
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
    according to Marburg/Kaltenbacher 2018
    gives same solution as pulsatingSphereRadiation for radii = R
    """
    p_analytic_surf_abs = conf['rho']*conf['c']*conf['vBC']*conf['k']*conf['radius']/np.sqrt(1+conf['k']**2*conf['radius']**2)
    #print('Analytic solution for surface pressure: '+str(p_analytic_surf_abs)+' Pa')
    
    return p_analytic_surf_abs 

def pulsatingSphereScattering(conf,theta,radii,numAnPts,nMax,p0):
    """
    according to Marburg/Kaltenbacher 2018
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


def pulsatingSphereScattering2(conf,theta,radii,Ieps):
    """
    according to VCH (gives different results due to pos. harmonic ansatz)
    """
    R = radii[0] 
    ka=conf['k']*R
    kr=conf['k']*radii
    n=0
    ptot=np.zeros((len(radii),len(theta)))
    accuracy=[]
    rel_accuracy=Ieps*10
    while rel_accuracy > Ieps:
        apri=(n*sp.jv(n-0.5,ka)-(n+1)*sp.jv(n+1.5,ka))/(n*sp.hankel1(n-0.5,ka)-(n+1)*sp.hankel1(n+1.5,ka))
        P=sp.lpmv(0,n,np.cos(theta))
        factor=(-1j)**n*(2*n+1)*np.sqrt(np.pi/2/kr)
        jn=sp.jv(n+0.5,kr)
        hn=sp.hankel1(n+0.5,kr)
        Iter=(factor*(jn-apri*hn))*P
        ptot=ptot+Iter
        rel_accuracy=np.min(np.max(np.abs(Iter/ptot)))
        accuracy = [accuracy, rel_accuracy]
        n=+1
        
    return ptot

def pulsatingSphereRadiation(conf,theta,radii,numAnPts,nMax):
    """
    according to Wu 2000, but with neg. harmonic ansatz
    """
    p_analytic = np.zeros((numAnPts,1),dtype=complex)
    R = radii[0]    
    p = R**2/radii*(-1j)*conf['rho']*conf['omega']/(1-1j*conf['k']*R)*np.exp(1j*conf['k']*(radii-R))
    p_analytic [:,0] = -conf['vBC']*p # for exterior problem v points in neg. normal direction
    
    return p_analytic







