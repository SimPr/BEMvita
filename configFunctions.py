#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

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
    elementType =  'quadrilateral' # element type: line/triangular/quadrilateral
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
    testcase = 'ductTriMeshLin_wGroups.msh'
    
    # field point sampling/analytic evaluation
    evalCoord, evalLocation,   = 0,'zMax'  # coordinate direction and unique position for analytic evaluation
  
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementType =  'triangular' # element type: line/triangular/quadrilateral
    polynomialOrder = 1  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 3 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,120,50) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    #locationVeloBC, locationAdmBC = 'all', 'none' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    vBC = .001 # [m/s] structural velocity
    
    # material properties (air)
    c = 343. # [m/s] speed of sound
    rho = 1.3 # [kg/m^3] density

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
            #'locationVeloBC':locationVeloBC, 
            #'locationAdmBC':locationAdmBC,
            'tagNameVeloBC':tagNameVeloBC,
            'tagNameAdmBC':tagNameAdmBC,
            'vBC':vBC,
            'c':c,
            'rho':rho}
    
    return conf

def getDiscAlpha(polynomialOrder,elementType):
    # alpha: distance to element edge for optimal positions of pressure nodes (only valid for pure Neumann prob, tbd: freq dependent alpha)
    if polynomialOrder == 0 and elementType == "triangular":
        alpha = 0.333333333
    elif polynomialOrder == 0 and elementType == "quadrilateral":
        alpha = 1.0
    elif polynomialOrder == 1 and elementType == "triangular":
        alpha = 0.16667 # optimal position on tri isoparametric element in zeros of lin. lagrangian polynomials
    elif polynomialOrder == 1 and elementType == "quadrilateral":
        alpha = 0.4226497308103743 # optimal position on quad isoparametric element in zeros of lin. lagrangian polynomials
    elif polynomialOrder == 2 and elementType == "triangular":
        alpha = 0.196 # optimal position on tri isoparametric element in zeros of quadr. lagrangian polynomials (to be exact 2 values required: node 1-3 0.1832, node 4-6 0.2162, s. 2003 Marburg Schneider JCA)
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
  
    return conf
