#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def planeWave1Dduct(conf,evalx):
    """
    Evaluate the analytic solution of the duct problem at several positions x
    (Kaltenbacher S. 81)
    """
    p_analytic = np.zeros((len(evalx),1),dtype=complex)
    A = np.zeros((len(evalx),1),dtype=complex)
    B = np.zeros((len(evalx),1),dtype=complex)
    Y0 = conf['rho']*conf['c']*conf['YBC_x0']
    Yl = conf['rho']*conf['c']*conf['YBC_xMax']
    v0 = conf['vBC_x0']
    vl = conf['vBC_xMax']

    for x in range(len(evalx)):
        A[x,0] = -conf['rho']*conf['c']*(v0*(1+Yl)*np.exp(-1j*conf['k']*evalx[x] + vl*(1-Y0)))/((1+Y0+Yl+Y0*Yl)*np.exp(-1j*conf['k']*evalx[x])-(1-Y0-Yl+Y0*Yl)*np.exp(1j*conf['k']*evalx[x]))
        B[x,0] = -conf['rho']*conf['c']*(v0*(1-Yl)*np.exp(1j*conf['k']*evalx[x]+ vl*(1+Y0)))/((1+Y0+Yl+Y0*Yl)*np.exp(-1j*conf['k']*evalx[x])-(1-Y0-Yl+Y0*Yl)*np.exp(1j*conf['k']*evalx[x]))
        p_analytic[x,0] = A[x,0]*np.exp(1j*conf['k']*evalx[x])+B[x,0]*np.exp(-1j*conf['k']*evalx[x])
    
    return p_analytic

def pulseSphereSurf(conf,R):
    """
    ...
    """
    p_analytic_surf_abs = conf['rho']*conf['c']*conf['vBC_x0']*conf['k']*R/np.sqrt(1+conf['k']**2*R**2)
    
    return p_analytic_surf_abs 

def pulseSphere(conf,R):
    """
    ...
    """
    p_analytic_surf_abs = pulseSphereSurf(conf,R)
    p_analytic_abs = 0
    
    # function [ptot,accuracy]=PlaneWaveScatSphere(k,a,r,theta,Ieps)

    # % ptot=PlaneWaveScatSphere(ka,r,theta,Ieps)
    # %
    # % Scattering by rigid sphere
    # % "Electromagnetic and acoustic scattering by simple
    # % shapes", Bowman, J.J.; Senior, T.B.A.; Uslenghi, P.L.E., 1969
    
    # %
    # % Input:
    # %   -k:        Wavenumber, m-1
    # %   -a:        Sphere radius, m
    # %   -r:        Radii of the points where the sound pressure is calculated. 
    # %              They are external to the sphere. It is a vector.
    # %   -theta:    Theta angles of the points where the sound pressure is
    # %              calculated. It is a vector.
    # %   -Ieps:     Desired maximum error.
    # %
    # % Output:
    # %   -ptot:     Calculated sound pressure, Pa. Matrix with one row per 
    # %              r-coordinate and one column per theta-coordinate.
    # %
    
    # % Input:
    # % r=r/a radii normalized to sphere radius
    
    # tmp=zeros(1,length(theta));tmp(1,:)=theta(1:end);theta=tmp;clear tmp % theta becomes a row vector, in any case
    # tmp=zeros(length(r),1);tmp(:,1)=r(1:end);r=tmp;clear tmp % r becomes a column vector, in any case
    
    # ka=k*a;
    # kr=k*r;
    # n=0;
    # ptot=zeros(length(r),length(theta));
    # accuracy=[];
    # rel_accuracy=Ieps*10;
    # while rel_accuracy>Ieps
    #    apri = (n*besselj(n-0.5,ka)-(n+1)*besselj(n+1.5,ka))./(n*besselh(n-0.5,ka)-(n+1)*besselh(n+1.5,ka));
    #    Pmatrix=legendre(n,cos(theta));
    #    P=Pmatrix(1,:); % vector of legendre_n function of different arguments
    #    factor=(-i)^n*(2*n+1)*sqrt(pi/2./kr);
    #    jn=besselj(n+0.5,kr);
    #    hn=besselh(n+0.5,kr);
    #    iter=(factor.*(jn-apri.*hn))*P;
    #    ptot=ptot+iter;
    #    [rel_accuracy]=min(max(abs(iter./ptot)'));
    #    [accuracy]=[accuracy; rel_accuracy];
    #    n=n+1;
    # end
    
    return p_analytic_abs 









