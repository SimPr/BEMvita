#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from scipy import special as sp

def planeWave1Dduct(conf,evalx,lossy):
    """
    Evaluate the analytic solution of the duct problem at several positions x
    (Kaltenbacher S. 81)
    somehow doesn't work for different values of Y then 1/rho*c
    """
    p_analytic = np.zeros((len(evalx),1),dtype=complex)
    A = np.zeros((len(evalx),1),dtype=complex)
    B = np.zeros((len(evalx),1),dtype=complex)
    Y0 = 0
    if lossy:
        Yl = 0
    else:
        Yl = conf['YBC'] 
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

def sph_hankel(z):
    #returns spherical hankel function 1st kind 1st order and its derivative
    h1=np.exp(1j*z)/z*(1/(1j*z)-1)
    dh1=np.exp(1j*z)/z*(-1j+2/z+2*1j/(z**2))
    
    return h1,dh1

def exp_sph_hankel(z,zn):
    #returns spherical hankel function 1st kind 1st order and its derivative
    #multiplied with exp(j*zn) in order to scale for large imaginary arguments
    exp_h1=np.exp(1j*(z-zn))/z*(1/(1j*z)-1)
    exp_dh1=np.exp(1j*(z-zn))/z*(-1j+2/z+2*1j/(z**2))
    
    return exp_h1,exp_dh1

def SphereFirstOrder(FPcood,conf,numAnPts,radii,theta,lossy):
    ##Peter Møller Juhl & Vicente Cutanda Henriquez 03-2012
    ##Follow Matlab
    rtp1 = radii[0]*np.ones((numAnPts,1),dtype=float)
    rtp2 = radii
    #if rtp1 < radii:
        #print('There are points defined inside the sphere')
    #calculation including losses (uses exp(-jwt) convention)
    kv=(conf['k_v'].real)+1j*abs((conf['k_v'].imag))
    Ka=kv*radii[0]
    ka=conf['k']*radii[0]
    
    #Note that here ka is wavenumber times radius - not acoustic wavenumber

    #Setup and solve (6.9.14-15)
    h1_ka, dh1_ka = sph_hankel(ka)
    h1_Ka, dh1_Ka = exp_sph_hankel(Ka,Ka)
    a11=3*1j*conf['k']*dh1_ka
    a12=-6*1j/radii[0]*h1_Ka
    a21=3*1j/radii[0]*h1_ka
    a22=-3*1j/radii[0]*(Ka*dh1_Ka+h1_Ka)
    #AB = np.zeros((2,1,n),dtype=complex)
    #for kk in range(n):
     #   A = [[a11[kk],a12[kk]], 
     #        [a21[kk],a22[kk]]]
      #  B = [[conf['vBC']],[conf['vBC']]]
      #  AB[:,:,kk] =np.linalg.solve(A,B)
    A = [[a11,a12], 
         [a21,a22]]
    B = [conf['vBC'],conf['vBC']]
    AB = np.linalg.solve(A,B)
    A1 =AB[0]
    exp_beta_B1 =AB[1]
    #A1=ones(size(rtp,1),1)*A1;
    #exp_beta_B1=ones(size(rtp,1),1)*exp_beta_B1;
    #calculation including losses (uses exp(jwt) convention)
    if lossy:
        #Find pressure potential (6.9.2)
        K_k = np.ones((numAnPts,1),dtype=float)*conf['k']
        kr=rtp1*conf['k']
        h1_kr,dh1_kr =sph_hankel(kr)
        phi=1j*3*A1*h1_kr*(1/rtp2)
        p=1j*conf['rho']*conf['c']*K_k*phi #(6.7.17)
        p=p[0,:]
        #Find radial velocity (6.9.11) with n=1
        Kr=rtp1*kv
        Kr2 = np.ones((numAnPts,1),dtype=float)*Ka
        exp_h1_Kr,exp_dh1_Kr =exp_sph_hankel(Kr,Kr2)
        v_r=1j*3*K_k*(A1*dh1_kr-2*exp_beta_B1/kr*exp_h1_Kr)*1/rtp2
        v_rA=1j*3*K_k*(A1*dh1_kr)*1/rtp2
        v_rV=1j*3*K_k*(-2*exp_beta_B1/kr*exp_h1_Kr)*1/rtp2
    
        #Find theta component of velocity (6.9.13) with n=1
        #v_theta=1j*3/(rtp1*(A1*h1_kr-exp_beta_B1*(Kr*exp_dh1_Kr+exp_h1_Kr))*(-np.sin(rtp2)))
        #v_thetaA=1j*3/(rtp1*(A1*h1_kr)*(np.sin(rtp2)))
        #v_thetaV=1j*3/(rtp1*(-exp_beta_B1*(Kr*exp_dh1_Kr+exp_h1_Kr))*(np.sin(rtp2)))
        
        #Change to exp(jwt) convention
        p=np.conj(p)
        v_r=np.conj(v_r)
        #v_theta=np.conj(v_theta)
        v_rA=np.conj(v_rA)
        #v_thetaA=np.conj(v_thetaA)
        v_rV=np.conj(v_rV)
        #v_thetaV=np.conj(v_thetaV)
        
    else:
        #calculation without losses(uses exp(jwt) convention)
        A1= conf['rho']*conf['c']*conf['vBC']*conf['k']*radii*np.exp(-1j*conf['k']*radii)/np.sqrt(1+conf['k']**2*radii**2)
        p=(A1*(1 + 1/(1j*rtp1*conf['k']) ))*(np.exp(-1j*rtp1*conf['k'])/(rtp1*conf['k']))*(np.cos(rtp2)) #(jwt convention)
        v_r=-A1/(conf['rho']*conf['c'])*(1-2/(rtp1*conf['k'])**2+2/(1j*rtp1*conf['k']))*(np.exp(-1j*(rtp1*conf['k']))/(rtp1*conf['k']))*np.cos(rtp2) 
        v_theta=(1j*A1)/(conf['rho']*conf['c'])*(1+1/(1j*rtp1*conf['k']))*(np.exp(-1j*rtp1*conf['k'])/((rtp1^2)*conf['k']))*(np.sin(rtp2))
     

    return p, v_r, v_rA, v_rV



