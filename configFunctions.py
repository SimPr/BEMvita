#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def configSphere():
    """
    Defines and stores all frequency independend model configuration properties.
    The parameters given here are specific to a sphere as testcase.
    Note: Triangular or quadrilateral sphere meshes of different order (for both, 
    geometry and physics) can be used.
    
    [out]  conf     Dictionary including all testcase specific configuration parameters
    """
    
    ## MAIN OPTIONS ##

    # model
    testcase = 'sphereQuadMeshQ.msh'
    
    # field point sampling / plotting
    radius = 1. # radius of sphere model
    maxRadius, numRadialPts, numTangentialPts = 20*radius, 80, 1 # properties for spherical FP sampling  
    constCoord = 2 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = -1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementShape =  'quadrilateral' # element type: triangular/quadrilateral
    polynomialOrder = 1  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 4 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(155,185,5)
    #freqList = np.concatenate((np.arange(5,50,5),np.arange(50,160.1,25),np.arange(168,172.025,0.025),np.arange(180,330.1,25),np.arange(338,342.025,0.025),np.arange(350,670.1,25),np.arange(678,682.025,0.025),np.arange(690,750,25))) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 0 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'all', 'none'  # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    
    
    vBC = .01 # [m/s] structural velocity
    
    # material properties (air)
    c = 340. # [m/s] speed of sound
    rho = 1.3 # [kg/m^3] density
    
    # error evaluation
    norm = 2

    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) 
    
    conf = {'testcase':testcase,
            'radius':radius,
            'maxRadius':maxRadius,
            'numRadialPts':numRadialPts,
            'numTangentialPts':numTangentialPts,
            'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'discAlpha':alpha,
            'errorNorm':norm,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList,
            'vBC':vBC,
            'c':c,
            'rho':rho}
    
    if useCoordOrTagBC == 0:
        conf['locationVeloBC'] = locationVeloBC 
        conf['locationAdmBC'] = locationAdmBC
    else:
        conf['tagNameVeloBC'] = tagNameVeloBC
        conf['tagNameAdmBC'] = tagNameAdmBC
    
    return conf

def configDuct():
    """
    Defines and stores all frequency independend model configuration properties.
    The parameters given here are specific to a duct as testcase.
    Note: Triangular or quadrilateral duct meshes of different order (for both, 
    geometry and physics) can be used.
    
    [out]  conf     Dictionary including all testcase specific configuration parameters
    """
    
    ## MAIN OPTIONS ##
    
    # model
    testcase = 'ductQuadMeshLin_wGroups.msh'
    
    # field point sampling/analytic evaluation/plotting
    evalCoord, evalLocation,   = 0,'zMax'  # coordinate direction and unique position for analytic evaluation
    constCoord = 1 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementShape =  'quadrilateral' # element type: triangular/quadrilateral
    polynomialOrder = 2  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 9 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,120,50) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 1 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'xMin', 'xMax' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    vBC = .01 # [m/s] structural velocity
    
    # material properties (air)
    c = 343. # [m/s] speed of sound
    rho = 1.21 # [kg/m^3] density

    # error evaluation
    norm = 2
    
    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) 
    
    conf = {'testcase':testcase,
            'evalCoord':evalCoord,
            'evalLocation':evalLocation,
            'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'discAlpha':alpha,
            'errorNorm':norm,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList,
            'vBC':vBC,
            'c':c,
            'rho':rho}
    
    if useCoordOrTagBC == 0:
        conf['locationVeloBC'] = locationVeloBC 
        conf['locationAdmBC'] = locationAdmBC
    else:
        conf['tagNameVeloBC'] = tagNameVeloBC
        conf['tagNameAdmBC'] = tagNameAdmBC
    
    return conf

def getDiscAlpha(polynomialOrder,elementShape):
    """
    Evaluates the discontinous alpha parameter, which represents the distance to the 
    element edge for optimal positioning of the pressure nodes.
    Taken from Marburg2003, DOI: 10.1142/s0218396x03001985
    Note: Optimal positioning in zeros of Lagrangian polynomials only valid for pure 
    Neumann problem, tbd: freq dependent alpha
    
    [out]  alpha   discontinous mesh parameter
    """
    
    if polynomialOrder == 0 and elementShape == "triangular":
        alpha = 1./3
    elif polynomialOrder == 0 and elementShape == "quadrilateral":
        alpha = 1.0
    elif polynomialOrder == 1 and elementShape == "triangular":
        alpha = 1./6 # optimal position on tri isoparametric element in zeros of lin. lagrangian polynomials
    elif polynomialOrder == 1 and elementShape == "quadrilateral":
        alpha = 0.4226 # optimal position on quad isoparametric element in zeros of lin. lagrangian polynomials
    elif polynomialOrder == 2 and elementShape == "triangular":
        alpha = 0.196/2 # optimal position on tri isoparametric element in zeros of quadr. lagrangian polynomials (to be exact 2 values required: node 1-3 0.1832/2, node 4-6 0.2162/2)
    elif polynomialOrder == 2 and elementShape == "quadrilateral":
        alpha = 0.2254 # optimal position on quad isoparametric element in zeros of quadr. lagrangian polynomials
    else: raise ValueError('Not supported element type!')
    
    return alpha

def freqDependConfig(conf,curFreq,useBurtonMiller):
    """
    Defines and stores all frequency dependend model configuration properties.
    Burton Miller parameter chosen according to Marburg2016, DOI: 10.1142/s0218396x15500162
    Function call updates parameters in each frequency loop.
    
    [in]   conf             Dictionary containing all testcase specific frequency independend configuration parameters
    [in]   curFreq          Current calculation frequency
    [in]   useBurtonMiller  Boolean value to determine wether Burton Miller method and it's coupling parameter will be used or not
    [out]  conf             Updated dictionary containing all testcase specific frequency dependend and independend configuration parameters
    """
    
    conf['frq'] = conf['freqList'][curFreq] # [1/s] current frequency
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency
    #conf['lambda'] = conf['c']/conf['frq'] # [m] wave length (not needed and problematic when f=0Hz)
    conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
    conf['YBC'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance
  
    conf['sk'] = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor
    
    if useBurtonMiller:
        conf['bmCoeff'] = -1j/max(1,np.abs(conf['k']))  # coupling parameter for Burton Miller treatment of non-uniqueness problem
     
    return conf
