#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
import cmath

def configSphere():
    """
    Define frequency independent configuration data.
    Returns dictionary.
    """
    
    ## MAIN OPTIONS ##
    
    # model
    testcase = 'sphereQuadMeshQ.msh'
    
    # field point sampling
    radius = 1.0 # radius of sphere model
    maxRadius, numRadialPts, numTangentialPts = 20*radius, 80, 1 # properties for spherical FP sampling  
    
    # analysis type
    intExt = -1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementType =  'quadrilateral' # element type: triangular/quadrilateral
    polynomialOrder = 0  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 1 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,120,50) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    locationVeloBC, locationAdmBC = 'all', 'none' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    #tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    vBC = .01 # [m/s] structural velocity
    
    # material properties (air)
    c = 340. # [m/s] speed of sound
    rho = 1.3 # [kg/m^3] density

    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementType) 
    
    conf = {'testcase':testcase,
            'radius':radius,
            'maxRadius':maxRadius,
            'numRadialPts':numRadialPts,
            'numTangentialPts':numTangentialPts,
            'intExt':intExt,
            'elementType':elementType,
            'polynomialOrder':polynomialOrder,
            'discAlpha':alpha,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList,
            'locationVeloBC':locationVeloBC, 
            'locationAdmBC':locationAdmBC,
            #'tagNameVeloBC':tagNameVeloBC,
            #'tagNameAdmBC':tagNameAdmBC,
            'vBC':vBC,
            'c':c,
            'rho':rho}
    
    return conf

def configDuct():
    """
    Define frequency independent configuration data.
    Returns dictionary.
    """
    
    ## MAIN OPTIONS ##
    
    # model
    # Tri = triangular mesh/ quad = quadrilateral mesh 
    testcase = 'ductTriMeshLin.msh'
    
    # field point sampling/analytic evaluation
    evalCoord, evalLocation,   = 0,'zMax'  # coordinate direction and unique position for analytic evaluation
  
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementType =  'triangular' # element type: triangular/quadrilateral
    polynomialOrder = 1 # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 3# number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies (start,end,step)
    freqList = np.arange(100,120,50) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    locationVeloBC, locationAdmBC = 'xMin', 'xMax' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    #tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    vBC = .001 # [m/s] structural velocity
    
    # material properties (air)
    T0 = 293.15 #[K] temperature
    c = 343. # [m/s] speed of sound
    rho = 1.3 # [kg/m^3] density
    eta_air = 0.000011# [kg/m*s]bulk viscosity
    mu_air = 0.0000182 # [kg/m.s] viscosity 
    c_p = 1.005# [KJ/kg.K] specific heat at constant pressure 
    #c_v = 0.718 # [KJ/kg.K] specific heat at constant volumn
    gamma = 1.402 # ratio between specific heat constant 
    lambha = 0.0024 # [W/m .K] thermal conductivity 
    beta = 1/T0 #347.5582 #the increase in pressure per unit increase in temperature at constant density
    
    #characteristic length
    l_v = (eta_air+(mu_air*4/3))/(rho*c) #viscous characteristic length 
    l_h = lambha/(rho*c*c_p) #thermal characteristic length
    
    #print(l_v,l_h)
    
    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementType) 
    
    conf = {'testcase':testcase,
            'evalCoord':evalCoord,
            'evalLocation':evalLocation,
            'intExt':intExt,
            'elementType':elementType,
            'polynomialOrder':polynomialOrder,
            'discAlpha':alpha,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList,
            'locationVeloBC':locationVeloBC, 
            'locationAdmBC':locationAdmBC,
            #'tagNameVeloBC':tagNameVeloBC,
            #'tagNameAdmBC':tagNameAdmBC,
            'vBC':vBC,
            'c':c,
            'rho':rho,
            'l_v':l_v,
            'l_h':l_h,
            'gamma':gamma,
            'beta':beta,
            'mu_air':mu_air}
    #print(conf['elementType'])
    
    return conf

def getDiscAlpha(polynomialOrder,elementType):
    # alpha: distance to element edge for optimal positions of pressure nodes (only valid for pure Neumann prob, tbd: freq dependent alpha)
    if polynomialOrder == 0 and elementType == "triangular":
        alpha = 1./3
    elif polynomialOrder == 0 and elementType == "quadrilateral":
        alpha = 1.0
    elif polynomialOrder == 1 and elementType == "triangular":
        alpha = 1./6 # optimal position on tri isoparametric element in zeros of lin. lagrangian polynomials
    elif polynomialOrder == 1 and elementType == "quadrilateral":
        alpha = 0.4226 # optimal position on quad isoparametric element in zeros of lin. lagrangian polynomials
    elif polynomialOrder == 2 and elementType == "triangular":
        alpha = 0.196/2 # optimal position on tri isoparametric element in zeros of quadr. lagrangian polynomials (to be exact 2 values required: node 1-3 0.1832/2, node 4-6 0.2162/2, s. 2003 Marburg Schneider JCA)
    elif polynomialOrder == 2 and elementType == "quadrilateral":
        alpha = 0.2254 # optimal position on quad isoparametric element in zeros of quadr. lagrangian polynomials
    else: raise ValueError('Not supported element type!')
    
    return alpha

def freqDependConfig(conf,curFreq):
    """
    Define configuration data according to the chosen material and current frequency.
    
    Returns dictionary.
    """
    conf['frq'] = conf['freqList'][curFreq] # [1/s] current frequency
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency
    conf['lambda'] = conf['c']/conf['frq'] # [m] wave length
    conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
    conf['YBC'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance
    #print(conf['k'])
    #acoustic, thermal and viscous wave number 
    conf['k_a'] = np.sqrt((conf['k']**2)/(1+((-1j*conf['k'])*(conf['l_v'] +(conf['l_h']*(conf['gamma']-1))))-(conf['k']**2*conf['l_h']*(conf['l_h']-conf['l_v'])))) # acoustic wavenumber 
    conf['k_h'] = np.sqrt((1j*conf['k'])/(conf['l_h']*(1-((-1j*conf['k']*(conf['gamma']-1))*(conf['l_h']-conf['l_v']))))) # thermal wavenumber            
    conf['k_v'] = np.sqrt((1j*conf['rho']*conf['omega'])/(conf['mu_air'])) # viscous wavenumber
   # print(conf['k_a'],conf['k_h'],conf['k_v'])
    
    #Frequency-dependent constant relate pressure and temp. fluctuations
    conf['tau_a'] = ((conf['gamma']-1)/(conf['beta']*conf['gamma']))*1/(1+(1j*conf['c']/conf['omega']*conf['l_h']*conf['k_a']**2))
    conf['tau_h'] = ((conf['gamma']-1)/(conf['beta']*conf['gamma']))*1/(1+(1j*conf['c']/conf['omega']*conf['l_h']*conf['k_h']**2))
    
    #parameters phi
    conf['phi_a'] = (-1j/(conf['rho']*conf['omega']))*(1/(1-(-1j*(conf['c']/conf['omega'])*conf['l_v']*conf['k_a']**2)))
    conf['phi_h'] = (-1j/(conf['rho']*conf['omega']))*(1/(1-(-1j*(conf['c']/conf['omega'])*conf['l_v']*conf['k_h']**2)))
    return conf
