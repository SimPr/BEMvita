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