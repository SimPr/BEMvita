#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: simonep
"""
import numpy as np

def config(mat):
    """
    Define frequency independent configuration data
    
    returns dictionary
    """
    assert mat in ('air',), "Material not defined yet!"

    conf = {}
    
    if mat == "air":
        # ... of air
        conf['c'] = 343. # [m/s] speed of sound
        conf['rho'] = 1.2041 # [kg/m^3] density
        conf['YBC_xMax'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance (to do: frequency dependent)
        conf['YBC_x0'] = 0.
    
    # field point coordinates
    conf['FPcoord'] = np.array([-0.1,0.1,0.1,2,0.1,0.1]).reshape(2,3)
    
    # frequency 
    conf['freqList'] = np.arange(100,110,50) # frequency as ints
    
    # boundary conditions
    conf['vBC_x0'] = 1. # [m/s] structural velocity
    conf['vBC_xMax'] = 0.
    conf['IntExt'] = -1 # interior (1) or exterior (-1) problem
    
    # integration properties
    conf['DiscElementOrder'] = 1 # order of discontinuous elements
    conf['DiscIntOrder'] = 1 # order of interpolation functions
    conf['DiscAlpha'] = 0.4226497308103743 # optimal position of isoparametric coord in zeros of lin. lagrangian polynomials, only for pure Neumann prob to do: script for varible freq dependent alpha

    return conf

def configFreq(conf,curFreq):
    """
    Define frequency dependent configuration data, 
    depending on prior chosen material
    returns dictionary
    """

    conf['frq'] = conf['freqList'][curFreq]
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency
    
    conf['lambda'] = conf['c']/conf['frq'] # [m] wave length
    conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
      
    return conf
