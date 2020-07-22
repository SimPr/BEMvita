#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def config():
    """
    Define frequency independent configuration data.
    
    returns dictionary
    """

    conf = {}
    
    # frequency 
    conf['freqList'] = np.arange(100,120,70) # frequency as ints
    
    # boundary conditions
    conf['vBC_x0'] = .001 # [m/s] structural velocity
    conf['vBC_xMax'] = 0.
    conf['IntExt'] = 1 # interior (1) or exterior (-1) problem
    
    # integration properties
    conf['DiscElementOrder'] = 1 # order of discontinuous elements (same as for cont mesh)
    conf['DiscIntOrder'] = 1 # order of interpolation functions
    conf['DiscAlpha'] = 0.4226497308103743 # optimal position of isoparametric coord in zeros of lin. lagrangian polynomials, only for pure Neumann prob, tbd: varible freq dependent alpha

    # field point coordinates
    #conf['FPcoord'] = np.array([-0.1,0.1,0.1,2,0.1,0.1]).reshape(2,3)
    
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
            conf['YBC_xMax'] = -1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance (negative to match COMSOL results) 
            conf['YBC_x0'] = 0.
  
    return conf

def confFieldPoints(conf,xMinMax,yMinMax,zMinMax):
    """
    generate x,y grid of fieldpoints to analyze domain solution
    z coordinate chosen at midpoint in z direction
    resolution according to an minimum of 6 elements per wavelength
    if this results in less than 2 field points per direction, resolution will be doubled
    exterior domains will be 8 times the system dimensions
    """
    # number of FPs per wavelength
    minDis = .025 # tbd: implement near singularity treatment to allow integration closer to boundary
    lambdaMin = 343./conf['freqList'].max() # tbd: use correct c accord to material 
    spacingFP = lambdaMin/6  # spacing of field points
    
    # get model dim in x,y direction
    xRange = xMinMax[1]-xMinMax[0]
    yRange = yMinMax[1]-yMinMax[0]
    
    if conf['IntExt'] == 1: # generate grid of FPs in interior domain       
        
        factor = (1, 2)[spacingFP > 0.5*(xRange-2*minDis)] # if-else statement to avoid less than 2 FPs per dir
        xFP = np.arange(xMinMax[0]+.025, xMinMax[1]-.025, spacingFP/factor)
        factor = (1, 2)[spacingFP > 0.5*(yRange-2*minDis)]
        yFP = np.arange(yMinMax[0]+.025, yMinMax[1]-.025, spacingFP/factor)
        
    else: # generate grid of FPs in exterior domain 
        
        xMP = (xMinMax[0]+xMinMax[1])/2 # center domain in model midpoint
        xRange = xRange*4 # set ext domain size to 8x model dim
        yMP = (yMinMax[0]+yMinMax[1])/2
        yRange = yRange*4
        xFP = np.arange(xMP-xRange, xMP+xRange, spacingFP)
        yFP = np.arange(yMP-yRange, yMP+yRange, spacingFP)      
    
    # combine x,y spacing as grid and store coord
    xx, yy = np.meshgrid(xFP, yFP, sparse=False)
    numFP = xx.shape[0]*xx.shape[1]
    FPcoord = np.zeros((numFP,3),dtype=float)
    FPcoord[:,0] = xx.T.reshape(numFP,)
    FPcoord[:,1] = yy.T.reshape(numFP,)
    FPcoord[:,2] = (zMinMax[0]+zMinMax[1])/2 
    
    # add to conf dictionary
    conf['numFP'] = numFP
    conf['FPcoord'] = FPcoord
        
    return conf
