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
    conf['vBC_x0'] = .1 # [m/s] structural velocity
    conf['vBC_xMax'] = 0.
    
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


def matConfig(conf,mat,curFreq,lossy):
    """
    Define configuration data according to the chosen material and current frequency.
    If losses are considered, additional properties will be calculated.
    
    returns dictionary
    """
    assert mat in ('air',), "Material not defined yet!"
    
    conf['frq'] = conf['freqList'][curFreq] # [1/s] current frequency
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency
    
    if mat == "air":
        if lossy:
            
            # material properties for viscothermal BEM
            conf['R'] = 8.314510 # [J/mol K] gas constant
            conf['T0'] = 293.15 # [K] temperature
            conf['gamma'] = 1.402 # [-] heat capacity ratio Cp/Cv
            conf['M'] = 0.0289645 # [kg/mol] molar mass
            conf['p0'] = 101325 # [Pa] sea level standard atmospheric pressure (normally depending on altitude and humidity)
            conf['c0'] = np.sqrt(conf['gamma']*conf['R']*conf['T0']/conf['M']) # [m/s] speed of sound in air as ideal gas
            conf['lambda'] = conf['c0']/conf['frq'] # [m] wave length
            conf['rho0'] =  conf['p0']*conf['M']/(conf['R']*conf['T0']) # [kg/m^3] density in air as ideal gas
            conf['mu'] = 1.82*10**(-5) # [Pas] shear viscosity at 20°C and 1 atm
            conf['muB'] = 1.1*10**(-5) # [Pas] bulk viscosity at 20°C and 1 atm (hard to find in literature, strongly influences wave attenuation in BL)
            conf['lambdaTh'] = 25.85*10**(-3) # [W/mK] thermal conductivity
            conf['Cp'] = 1.005*10**3 # [J/kgK] specific heat capacity at 20°C for dry air
            conf['beta'] = 1/conf['T0'] # [1/K] thermal expansion coefficient for an ideal gas (normally 3D tensor)
            # conf['beta_check'] = conf['rho0']*(conf['Cp']-conf['Cp']/conf['gamma'])/conf['p0']
            
            # boundary layer thicknesses
            conf['deltaH'] = np.sqrt(2*conf['lambdaTh']/(conf['rho0']*conf['omega']*conf['Cp'])) # [m] thickness of thermal boundary layer
            conf['deltaV'] = np.sqrt(2*conf['mu']/(conf['rho0']*conf['omega'])) # [m] thickness of viscous boundary layer
            
            # characteristic lengths
            conf['lv'] = (4/3*conf['mu']+conf['muB'])/(conf['rho0']*conf['c0']) 
            conf['lh'] = conf['lambdaTh']/(conf['rho0']*conf['c0']*conf['Cp']) 
            
            # komplex wave numbers
            conf['k'] = conf['omega']/conf['c0'] # [1/m] wave number
            conf['ka'] = np.sqrt(conf['k']**2*(1+1j*conf['k']*(conf['lv']+(conf['gamma']+1)*conf['lh'])-conf['k']**2*conf['lh']*(conf['gamma']-1)*(conf['lh']-conf['lv']))**(-1)) # acoustic wave number
            conf['kh'] = np.sqrt(-1j*conf['k']*(conf['lh']*(1-1j*conf['k']*(conf['gamma']-1)*(conf['lh']-conf['lv'])))**(-1)) # thermal wave number
            conf['kv'] = np.sqrt(-1j*conf['rho0']*conf['omega']/conf['mu']) # viscous wave number
            
            # complex constants
            conf['Ta'] = (conf['gamma']-1)/(conf['beta']*conf['gamma'])*1/(1-1j*conf['c0']/conf['omega']*conf['lh']*conf['ka']**2)
            conf['Th'] = (conf['gamma']-1)/(conf['beta']*conf['gamma'])*1/(1-1j*conf['c0']/conf['omega']*conf['lh']*conf['kh']**2)
            conf['Phia'] = 1j/(conf['rho0']*conf['omega'])*1/(1-1j*conf['c0']/conf['omega']*conf['lv']*conf['ka']**2)
            conf['Phih'] = 1j/(conf['rho0']*conf['omega'])*1/(1-1j*conf['c0']/conf['omega']*conf['lv']*conf['kh']**2)
                                                                                        
        else:
            
            # material properties for isentropic BEM
            conf['c'] = 343. # [m/s] speed of sound
            conf['rho'] = 1.2041 # [kg/m^3] density
            conf['lambda'] = conf['c']/conf['frq'] # [m] wave length
            conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
            conf['YBC_xMax'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance (negative to match COMSOL results) 
            conf['YBC_x0'] = 0.
  
    return conf
