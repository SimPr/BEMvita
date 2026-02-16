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
    Note:   Triangular or quadrilateral sphere meshes of different order (for both, 
            geometry and physics) can be used.
    
    [out]  conf     Dictionary including all testcase specific configuration parameters
    """
    
    ## MAIN OPTIONS ##

    # model
    testcase = "sphereTri6_ref0.msh"#'sphere_1m.vtu'
    
    # field point sampling / plotting
    radius = 1. # radius of sphere model
    maxRadius, numRadialPts, numTangentialPts, phaseShift = 20*radius, 80, 1, 0 # properties for spherical FP sampling  
    constCoord = 1 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = -1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementShape = 'triangular' # element type: triangular/quadrilateral
    polynomialOrder = 2 # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 6 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,102,50)
    #freqList = np.concatenate((np.arange(5,50,5),np.arange(50,160.1,25),np.arange(168,172.025,0.025),np.arange(180,330.1,25),np.arange(338,342.025,0.025),np.arange(350,670.1,25),np.arange(678,682.025,0.025),np.arange(690,750,25))) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 0 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'all', 'none'  # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'end' # name of geometrical element groups for BCs
    vBC = .01 # [m/s] structural velocity
    
    # error evaluation
    norm = 2

    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) 
    
    conf = {'testcase':testcase,
            'radius':radius,
            'maxRadius':maxRadius,
            'numRadialPts':numRadialPts,
            'numTangentialPts':numTangentialPts,
            'phaseShift':phaseShift,
            'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'discAlpha':alpha,
            'errorNorm':norm,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList,
            'vBC':vBC}
    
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
    Note:   Triangular or quadrilateral duct meshes of different order (for both, 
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
    polynomialOrder = 0  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 1 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,120,50) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 1 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'xMin', 'xMax' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    vBC = .01 # [m/s] structural velocity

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
            'vBC':vBC}
    
    if useCoordOrTagBC == 0:
        conf['locationVeloBC'] = locationVeloBC 
        conf['locationAdmBC'] = locationAdmBC
    else:
        conf['tagNameVeloBC'] = tagNameVeloBC
        conf['tagNameAdmBC'] = tagNameAdmBC
    
    return conf

def configImpTube():
    """
    Defines and stores all frequency independend model configuration properties.
    The parameters given here are specific to a sphere as testcase.
    Note:   Triangular or quadrilateral sphere meshes of different order (for both, 
            geometry and physics) can be used.
    
    [out]  conf     Dictionary including all testcase specific configuration parameters
    """
    
    ## MAIN OPTIONS ##

    # model
    testcase = 'calibration_plate_in_impedance_tube.msh'
    
    # field point sampling / plotting
    #radius = 1. # radius of sphere model
    #maxRadius, numRadialPts, numTangentialPts, phaseShift = 20*radius, 80, 1, 0 # properties for spherical FP sampling  
    #constCoord = 1 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementShape = 'triangular' # element type: triangular/quadrilateral
    polynomialOrder = 2  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 6 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,102,50)
    #freqList = np.concatenate((np.arange(5,50,5),np.arange(50,160.1,25),np.arange(168,172.025,0.025),np.arange(180,330.1,25),np.arange(338,342.025,0.025),np.arange(350,670.1,25),np.arange(678,682.025,0.025),np.arange(690,750,25))) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 0 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'zMin', 'zMax'  # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'end' # name of geometrical element groups for BCs
    vBC = .01 # [m/s] structural velocity
    
    # error evaluation
    norm = 2

    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) 
    
    conf = {'testcase':testcase,
            #'radius':radius,
            #'maxRadius':maxRadius,
            #'numRadialPts':numRadialPts,
            #'numTangentialPts':numTangentialPts,
            #'phaseShift':phaseShift,
            #'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'discAlpha':alpha,
            'errorNorm':norm,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList,
            'vBC':vBC}
    
    if useCoordOrTagBC == 0:
        conf['locationVeloBC'] = locationVeloBC 
        conf['locationAdmBC'] = locationAdmBC
    else:
        conf['tagNameVeloBC'] = tagNameVeloBC
        conf['tagNameAdmBC'] = tagNameAdmBC
    
    return conf

def getDiscAlpha(polynomialOrder,elementShape):
    """
    Evaluates the alpha parameter, which represents the distance to the 
    element edge for optimal positioning of the discontinuous physical nodes.
    Taken from Marburg2003, DOI: 10.1142/s0218396x03001985
    Note:   Optimal positioning in zeros of Lagrangian polynomials only valid for pure 
            Neumann problem, tbd: freq dependent alpha
    
    [in]    polynomialOrder Order or Lagrange polynomials for physics approximation
    [in]    elementShape    Element shape of continuous geometry
    [out]   alpha           Discontinuous mesh parameter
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

def materialProps(conf):
    """
    Defines and stores material properties for an ambient temperature of T=20°C.
    Values taken from https://www.me.psu.edu/cimbala/me433/Links/Table_A_9_CC_Properties_of_Air.pdf.
    Note:   Valid only for dry air (Humidity could be taken into account).
    
    [in]   conf             Dictionary containing all testcase specific frequency independend configuration parameters
    [out]  conf             Updated dictionary containing the isentropic material properties
    """
    
    conf['c'] = 343. # [m/s] speed of sound in air
    conf['rho'] = 1.204 # [kg/m^3] density of air
    conf['YBC'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance      
    
    return conf 

def freqDependConfig(conf,curFreq):
    """
    Defines and stores all frequency dependend model configuration properties.
    Function call updates parameters in each frequency loop.
    
    [in]   conf             Dictionary containing all testcase specific frequency independend configuration parameters
    [in]   curFreq          Current calculation frequency.
    [out]  conf             Updated dictionary containing all testcase specific frequency dependend and independend configuration parameters
    """
    
    conf['frq'] = conf['freqList'][curFreq] # [1/s] current frequency
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency      
    conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
    conf['sk'] = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor
    
    return conf

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

def viscothermalMaterialProps(conf):
    """
    Defines and stores the additional material properties required for viscothermal
    acoustics, for an ambient temperature of T=20°C.
    Values taken from https://www.me.psu.edu/cimbala/me433/Links/Table_A_9_CC_Properties_of_Air.pdf.
    Formulas for lossy parameters taken from Cutanda2013, DOI: 10.1121/1.4823840
    Note:   Valid only for dry air (Humidity could be taken into account).   
            The definition of the second coefficient of viscosity/bulk viscosity is ambiguous.
            Here, the definition follows https://arxiv.org/pdf/1707.05876.pdf (page 2)
    
    [in]   conf             Dictionary containing all testcase specific, isentropic, frequency independend configuration parameters
    [out]  conf             Updated dictionary containing the viscothermal material properties
    """

    # computation of viscothermal  parameters          
    lambda_tc = 2.514e-2 # [W/m/K] thermal conductivity of air
    Cp = 1007. # [J/kg/K] specific heat 
    conf['mu'] = 1.825e-5 # [kg/m/s] dynamic viscosity of (or coefficient of viscosity)
    eta = 0.6*conf['mu'] # [kg/m/s] bulk viscosity
    conf['gamma'] = 1.40 # [] specific heat ratio of air
    Mmol = 0.0289644 # [kg/mol] molar mass of air
    R = 8.3144626 # [J/K/mol] gas constant
    Rm = R/Mmol # [J/K/kg] mass-specific gas constant
    conf['beta'] = conf['rho']*Rm # [Pa/K] increase in pressure per unit increase in temperature at constant density for an ideal gas
    
    # characteristic lengths
    conf['l_v'] = (eta + 4/3*conf['mu'])/(conf['rho']*conf['c']) # [m] viscous length 
    conf['l_h'] = lambda_tc/(conf['rho']*conf['c']*Cp) # [m] thermal length
    
    # boundary layer thicknesses (without frequency)
    conf['delta_v'] = np.sqrt(2*conf['mu']/conf['rho']) # [m] viscous boundary layer
    conf['delta_h'] = np.sqrt(2*lambda_tc/(conf['rho']*Cp)) # [m] thermal boundary layer       
    
    return conf 

def viscothermalFreqDependConfig(conf,curFreq):
    """
    Defines and stores all frequency dependend model configuration properties
    required for viscothermal acoustics.
    Function call updates parameters in each frequency loop.
    Formulas for lossy parameters taken from Cutanda2013, DOI: 10.1121/1.4823840
    Note:   The formulas for the lossy wavenumbers, tau_a, tau_h, phi_a and phi_h
            depend on the chosen harmonic time dependence. 
            Here e^(-i*omega*t) is assumed.
    
    [in]   conf             Dictionary containing all testcase specific, isentropic, frequency dependend and independend configuration parameters
    [in]   curFreq          Current calculation frequency
    [out]  conf             Updated dictionary containing all testcase specific, viscothermal, frequency dependend configuration parameters
    """

    # lossy wavenumbers
    conf['k_a'] = (conf['k']**2/(1.-1j*conf['k']*(conf['l_v']+(conf['gamma']-1.)*conf['l_h'])-conf['k']**2*conf['l_h']*(conf['gamma']-1)*(conf['l_h']-conf['l_v'])))**(1/2) # [1/m] acoustic wavenumber
    conf['k_h'] = (+1j*conf['k']/(conf['l_h']*(1.+1j*conf['k']*(conf['gamma']-1.)*(conf['l_h']-conf['l_v']))))**(1/2) # [1/m] thermal wavenumber
    conf['k_v'] = (+1j*conf['rho']*conf['omega']/conf['mu'])**(1/2) # [1/m] viscous wavenumber
    
    # tau_a and tau_h
    conf['tau_a'] = (conf['gamma']-1.)/(conf['beta']*conf['gamma'])*1./(1.+1j*1./conf['k']*conf['l_h']*conf['k_a']**2)
    conf['tau_h'] = (conf['gamma']-1.)/(conf['beta']*conf['gamma'])*1./(1.+1j*1./conf['k']*conf['l_h']*conf['k_h']**2)
    
    # phi_a and phi_h
    conf['phi_a'] = -1j/(conf['rho']*conf['omega'])*1./(1.+1j*1./conf['k']*conf['l_v']*conf['k_a']**2)
    conf['phi_h'] = -1j/(conf['rho']*conf['omega'])*1./(1.+1j*1./conf['k']*conf['l_v']*conf['k_h']**2)
    
    # boundary layer thicknesses
    conf['delta_v'] *= np.sqrt(1/conf['omega']) # [m] viscous boundary layer
    conf['delta_h'] *= np.sqrt(1/conf['omega']) # [m] thermal boundary layer

    # delete quantities, which are not required for lossy calculation 
    #del conf['sk'] 
    
    return conf


######## ADDITIONAL ROUTINES FOR FMM ##########################

def configFMM():
    # Reports how long it took to compile individual Numba functions
    reportNumbaCompilationTimes = False
    # Profiles individual steps of the FMBEM and stores the results in out/prof/previous/<current time>/...
    doProfiling = False
    # Additionally copies the results of the most recent run to out/prof/last/...
    # This is useful to always use the same command to access the most recent profiling results: e.g. snakeviz out/prof/last
    # When running the program in parallel, this should be disabled, as all processes will write in the same directory, overwriting the other processes
    useLastDirectory = False

    # tree depth parameters
    minLevel = 3
    maxLevel = 3
    maxElementsPerCell = 128    # if maxLevel > minLevel, this is used to decide whether to further subdivide a cell

    # expansion order parameters
    # expansionOrder may be:
    # 1. int
    # 2. sequence of int
    # 3. function expansionOrder(level: int): -> int
    expansionOrder = 5
    # if expansionOrder == None, it is instead decided based on (6.73 in Liu2009)
    c0 = 5.0

    # Gmres parameters (same as scipy.sparse.linalg.gmres)
    tol = 10 ** -8
    atol = None
    maxiter = 500
    restart = 500

    # Mode
    # 0: no FMM
    # 1: FMM
    # 2: compare FMM to normal BEM
    # 3: compare FMM to normal BEM inside every iteration (useful for debugging)
    mode = 0

    # Stops the program after the BEM (useful to compare memory of BEM)
    stopAfterBEM = False

    confFMM = {
        "reportNumbaCompilationTimes": reportNumbaCompilationTimes,
        "doProfiling": doProfiling,
        "useLastDirectory": useLastDirectory,
        "expansionOrder": expansionOrder,
        "minLevel": minLevel,
        "maxLevel": maxLevel,
        "maxElementsPerCell": maxElementsPerCell,
        "c0": c0,
        "tol": tol,
        "atol": atol,
        "maxiter": maxiter,
        "restart": restart,
        "mode": mode,
        "stopAfterBEM": stopAfterBEM
    }

    return confFMM
