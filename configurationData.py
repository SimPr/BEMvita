#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def config(elType,analysisType):
    """
    Define frequency independent configuration data.
    
    returns dictionary
    """

    conf = {}
    
    # frequency 
    conf['freqList'] = np.arange(100,120,70) # frequency as ints
    
    # boundary conditions
    conf['vBC'] = .001 # [m/s] structural velocity
    
    intExt = {
        "interior": 1,
        "exterior": -1 
        }
    conf['IntExt'] = intExt.get(analysisType, 'Choose either interior or exterior')
    
    # integration properties
    #conf['DiscIntOrder'] = 1 # order of interpolation functions
    
    alpha = {
        "tri": 0.16667, # optimal position of linear triangle isoparametric coord
        "quad": 0.4226497308103743 # optimal position of quad isoparametric coord in zeros of lin. lagrangian polynomials, only for pure Neumann prob, tbd: variable freq dependent alpha
        }
    conf['DiscAlpha'] = alpha.get(elType, 'Not supported type')
    
    return conf


def matConfig(conf,mat,curFreq):
    """
    Define configuration data according to the chosen material and current frequency.
    If losses are considered, additional properties will be calculated.
    
    returns dictionary
    """
    assert mat in ('air',), "Material not defined yet!"
    
    conf['frq'] = conf['freqList'][curFreq] # [1/s] current frequency
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency
    
    if mat == "air":
            
        # material properties for isentropic BEM
        conf['c'] = 343. # [m/s] speed of sound
        conf['rho'] = 1.2041 # [kg/m^3] density
        conf['lambda'] = conf['c']/conf['frq'] # [m] wave length
        conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
        conf['YBC'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance
  
    return conf
