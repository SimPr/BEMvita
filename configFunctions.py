#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np
from localCoordinates import evalDiscLocCoord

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
    testcase = 'sphereQuad9.msh'
    #waveguideDTU.stl # metamaterial
    
    # field point sampling / plotting
    radius = 1. # radius of sphere model
    maxRadius, numRadialPts, numThetaPts, numPhiPts = 20*radius, 80, 1, 1 # properties for spherical FP sampling  
    constCoord = 2 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = -1 # 1/-1 for interior/exterior problem
    
    # rotation of the model
    rotation = False # the current lossy BEM requires some diagonal matrix inversions. For some reasons some coefficients
                     # could be equal to 0. The rotation allows to obtain non-zeros coefficients
    
    # integration properties
    elementShape =  'quadrilateral' # element type: triangular/quadrilateral
    polynomialOrder = 2 # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 9 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.array([100]) #np.array([171.7]) #np.arange(10,12,50)
    #freqList = np.concatenate((np.arange(5,50,5),np.arange(50,160.1,25),np.arange(168,172.025,0.025),np.arange(180,330.1,25),np.arange(338,342.025,0.025),np.arange(350,670.1,25),np.arange(678,682.025,0.025),np.arange(690,750,25))) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 0 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'all', 'none'  # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    
    vBC = 1 # [m/s] structural velocity
    
    # error evaluation
    norm = 2

    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) # discontinuous parameters
    coefs = computeCoefficentsInterFunction(elementShape,polynomialOrder,numPhysNodes,alpha) # coefficients of the interpolation functions
    
    conf = {'testcase':testcase,
            'rotation_model':rotation,
            'radius':radius,
            'maxRadius':maxRadius,
            'numRadialPts':numRadialPts,
            'numThetaPts':numThetaPts,
            'numPhiPts':numPhiPts,
            'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'coefficientsInterFunc':coefs,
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

def configMetaMaterial():
    """
    Defines and stores all frequency independend model configuration properties.
    The parameters given here are specific to a metamaterial (from DTU) as testcase.
    Note: only triangular meshes of different order (for both, 
    geometry and physics) can be used.
    
    [out]  conf     Dictionary including all testcase specific configuration parameters
    """
    
    ## MAIN OPTIONS ##

    # model
    testcase = './metamaterial/waveguideDTU_coarse_tri_quadr.msh'
    
    # field point sampling / plotting
    constCoord = 0 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # rotation of the model
    rotation = False # the current lossy BEM requires some diagonal matrix inversions. For some reasons some coefficients
                     # could be equal to 0. The rotation allows to obtain non-zeros coefficients
                     
    if rotation: # compute the transformation matrix
        # Transformation matrices
        trans1 = np.array([[np.cos(np.pi/3),-np.sin(np.pi/3),0],[np.sin(np.pi/3),np.cos(np.pi/3),0],[0,0,1]])  
        trans2 = np.array([[1,0,0],[0,np.cos(-np.pi/4),-np.sin(-np.pi/4)],[0, np.sin(-np.pi/4),np.cos(-np.pi/4)]])
        transformation_matrix = np.matmul(trans1,trans2)
        transformation_matrix = np.matmul(transformation_matrix,trans1)  
    else:
        transformation_matrix = 0
    
    # integration properties
    elementShape =  'triangular' # element type: triangular/quadrilateral
    polynomialOrder = 2 # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 6 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9

    # frequencies 
    freqList = np.array([1675])
    #freqList = np.concatenate((np.arange(5,50,5),np.arange(50,160.1,25),np.arange(168,172.025,0.025),np.arange(180,330.1,25),np.arange(338,342.025,0.025),np.arange(350,670.1,25),np.arange(678,682.025,0.025),np.arange(690,750,25))) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 0 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        xMin, xMax = 'xMin', 'xMax'  # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
        
    # error evaluation
    norm = 2

    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) # discontinuous parameters
    coefs = computeCoefficentsInterFunction(elementShape,polynomialOrder,numPhysNodes,alpha) # coefficients of the interpolation functions
    
    conf = {'testcase':testcase,
            'rotation_model':rotation,
            'transformation_matrix':transformation_matrix,
            'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'coefficientsInterFunc':coefs,
            'discAlpha':alpha,
            'errorNorm':norm,
            'numPhysNodes':numPhysNodes,
            'freqList':freqList}
    
    if useCoordOrTagBC == 0:
        conf['xMin'] = xMin 
        conf['xMax'] = xMax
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
    testcase = 'ductTriMeshLin_wGroups.msh'
    
    # field point sampling/analytic evaluation/plotting
    evalCoord, evalLocation,   = 0,'zMax'  # coordinate direction and unique position for analytic evaluation
    constCoord = 1 # constant coordinate for 2D plots of 3D model: 0/1/2 for x/y/z
    
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # rotation
    rotation = False
    
    # integration properties
    elementShape =  'triangular' # element type: triangular/quadrilateral
    polynomialOrder = 1  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 3 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.array([100]) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    useCoordOrTagBC = 1 # use coordinate values or mesh tags for application of boundary conditions, chose from 0 (coordinate)/ 1 (tags)
    if useCoordOrTagBC == 0:
        locationVeloBC, locationAdmBC = 'xMin', 'xMax' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    else:
        tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    
    vBC = 0.01 # [m/s] structural velocity
    
    # error evaluation
    norm = 2
    
    ##  REMAINING OPTIONS (automatically evaluated) ##
    alpha = getDiscAlpha(polynomialOrder,elementShape) # discontinuous parameters
    coefs = computeCoefficentsInterFunction(elementShape,polynomialOrder,numPhysNodes,alpha) # coefficients of the interpolation functions
        
    conf = {'testcase':testcase,
            'rotation_model':rotation,
            'evalCoord':evalCoord,
            'evalLocation':evalLocation,
            'constCoord':constCoord,
            'intExt':intExt,
            'elementShape':elementShape,
            'polynomialOrder':polynomialOrder,
            'coefficientsInterFunc':coefs,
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
    Evaluates the discontinous alpha parameter, which represents the distance to the 
    element edge for optimal positioning of the pressure nodes.
    Taken from Marburg2003, DOI: 10.1142/s0218396x03001985
    Note: Optimal positioning in zeros of Lagrangian polynomials only valid for pure 
    Neumann problem, tbd: freq dependent alpha
    
    [out]  alpha   First discontinous mesh parameter
    [out]  alpha1  Second discontinuous mesh parameter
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
    else: 
        raise ValueError('Not supported element type!')
    
    return alpha

def computeCoefficentsInterFunction(elementShape,polynomialOrder,numPhysNodes,alpha):
    """
    Evaluates the coefficients of the interpolation functions

    [in]    elementShape       Shape of the element
    [in]    polynomialOrder    Order or Lagrange polynomials for physics approetaXmation
    [in]    numPhysNodes       Number of discontinuous/physical nodes
    [in]    alpha              Parameter used for the computation of the positions of the discontinuous nodes
    
    [out]   sol                Coefficients of the interpolation functions

    """
    # get the discontinuous coordinates
    etaDisc = evalDiscLocCoord(elementShape,polynomialOrder,numPhysNodes,alpha)
   
    if elementShape == 'quadrilateral':
        # computation of the coefficients for the discontinuous interpolation functions for the 4-nodes quadrangle
        if polynomialOrder == 1:
            A = np.array([[1, etaDisc[0][0], etaDisc[0][1], etaDisc[0][0]*etaDisc[0][1]],
                          [1, etaDisc[1][0], etaDisc[1][1], etaDisc[1][0]*etaDisc[1][1]],
                          [1, etaDisc[2][0], etaDisc[2][1], etaDisc[2][0]*etaDisc[2][1]],
                          [1, etaDisc[3][0], etaDisc[3][1], etaDisc[3][0]*etaDisc[3][1]]])
            b = np.array([[1,0,0,0],
                          [0,1,0,0],
                          [0,0,1,0],
                          [0,0,0,1]])
            
            sol = np.linalg.solve(A,b).T
            
        # computation of the coefficients for the discontinuous interpolation functions for the 9-nodes quadrangle
        elif polynomialOrder == 2:
            A = np.array([[1, etaDisc[0][0], etaDisc[0][1], etaDisc[0][0]*etaDisc[0][1], etaDisc[0][0]**2, etaDisc[0][1]**2, etaDisc[0][0]**2*etaDisc[0][1], etaDisc[0][0]*etaDisc[0][1]**2, etaDisc[0][0]**2*etaDisc[0][1]**2],
                          [1, etaDisc[1][0], etaDisc[1][1], etaDisc[1][0]*etaDisc[1][1], etaDisc[1][0]**2, etaDisc[1][1]**2, etaDisc[1][0]**2*etaDisc[1][1], etaDisc[1][0]*etaDisc[1][1]**2, etaDisc[1][0]**2*etaDisc[1][1]**2],
                          [1, etaDisc[2][0], etaDisc[2][1], etaDisc[2][0]*etaDisc[2][1], etaDisc[2][0]**2, etaDisc[2][1]**2, etaDisc[2][0]**2*etaDisc[2][1], etaDisc[2][0]*etaDisc[2][1]**2, etaDisc[2][0]**2*etaDisc[2][1]**2],
                          [1, etaDisc[3][0], etaDisc[3][1], etaDisc[3][0]*etaDisc[3][1], etaDisc[3][0]**2, etaDisc[3][1]**2, etaDisc[3][0]**2*etaDisc[3][1], etaDisc[3][0]*etaDisc[3][1]**2, etaDisc[3][0]**2*etaDisc[3][1]**2],
                          [1, etaDisc[4][0], etaDisc[4][1], etaDisc[4][0]*etaDisc[4][1], etaDisc[4][0]**2, etaDisc[4][1]**2, etaDisc[4][0]**2*etaDisc[4][1], etaDisc[4][0]*etaDisc[4][1]**2, etaDisc[4][0]**2*etaDisc[4][1]**2],
                          [1, etaDisc[5][0], etaDisc[5][1], etaDisc[5][0]*etaDisc[5][1], etaDisc[5][0]**2, etaDisc[5][1]**2, etaDisc[5][0]**2*etaDisc[5][1], etaDisc[5][0]*etaDisc[5][1]**2, etaDisc[5][0]**2*etaDisc[5][1]**2],
                          [1, etaDisc[6][0], etaDisc[6][1], etaDisc[6][0]*etaDisc[6][1], etaDisc[6][0]**2, etaDisc[6][1]**2, etaDisc[6][0]**2*etaDisc[6][1], etaDisc[6][0]*etaDisc[6][1]**2, etaDisc[6][0]**2*etaDisc[6][1]**2],
                          [1, etaDisc[7][0], etaDisc[7][1], etaDisc[7][0]*etaDisc[7][1], etaDisc[7][0]**2, etaDisc[7][1]**2, etaDisc[7][0]**2*etaDisc[7][1], etaDisc[7][0]*etaDisc[7][1]**2, etaDisc[7][0]**2*etaDisc[7][1]**2],
                          [1, etaDisc[8][0], etaDisc[8][1], etaDisc[8][0]*etaDisc[8][1], etaDisc[8][0]**2, etaDisc[8][1]**2, etaDisc[8][0]**2*etaDisc[8][1], etaDisc[8][0]*etaDisc[8][1]**2, etaDisc[8][0]**2*etaDisc[8][1]**2]])
            b = np.array([[1,0,0,0,0,0,0,0,0],
                          [0,1,0,0,0,0,0,0,0],
                          [0,0,1,0,0,0,0,0,0],
                          [0,0,0,1,0,0,0,0,0],
                          [0,0,0,0,1,0,0,0,0],
                          [0,0,0,0,0,1,0,0,0],
                          [0,0,0,0,0,0,1,0,0],
                          [0,0,0,0,0,0,0,1,0],
                          [0,0,0,0,0,0,0,0,1]])
            
            sol = np.linalg.solve(A,b).T
            
        else:
            raise ValueError('High order quad element type not available yet')
        
    else:
        # computation of the coefficients for the discontinuous interpolation functions for the 3-nodes triangle
        if polynomialOrder == 1:
            A = np.array([[1, etaDisc[0][0], etaDisc[0][1]],
                          [1, etaDisc[1][0], etaDisc[1][1]],
                          [1, etaDisc[2][0], etaDisc[2][1]]])
            b = np.array([[1,0,0],
                          [0,1,0],
                          [0,0,1]])
            
            sol = np.linalg.solve(A,b).T
            
        # computation of the coefficients for the discontinuous interpolation functions for the 6-nodes triangle
        elif polynomialOrder == 2:
            A = np.array([[1, etaDisc[0][0], etaDisc[0][1], etaDisc[0][0]*etaDisc[0][1], etaDisc[0][0]**2, etaDisc[0][1]**2],
                          [1, etaDisc[1][0], etaDisc[1][1], etaDisc[1][0]*etaDisc[1][1], etaDisc[1][0]**2, etaDisc[1][1]**2],
                          [1, etaDisc[2][0], etaDisc[2][1], etaDisc[2][0]*etaDisc[2][1], etaDisc[2][0]**2, etaDisc[2][1]**2],
                          [1, etaDisc[3][0], etaDisc[3][1], etaDisc[3][0]*etaDisc[3][1], etaDisc[3][0]**2, etaDisc[3][1]**2],
                          [1, etaDisc[4][0], etaDisc[4][1], etaDisc[4][0]*etaDisc[4][1], etaDisc[4][0]**2, etaDisc[4][1]**2],
                          [1, etaDisc[5][0], etaDisc[5][1], etaDisc[5][0]*etaDisc[5][1], etaDisc[5][0]**2, etaDisc[5][1]**2]])
            b = np.array([[1,0,0,0,0,0],
                          [0,1,0,0,0,0],
                          [0,0,1,0,0,0],
                          [0,0,0,1,0,0],
                          [0,0,0,0,1,0],
                          [0,0,0,0,0,1]])
            
            sol = np.linalg.solve(A,b).T
    
        else:
            raise ValueError('High order tri element type not available yet')
            
    return sol

def materialProp(conf,Lossy):
    """
    Defines and store material properties. Remark : values for T=20°C.
    Taken from https://www.me.psu.edu/cimbala/me433/Links/Table_A_9_CC_Properties_of_Air.pdf
    /!\ The definition of the second coefficient of viscosity or bulk viscosity is ambiguous.
    For this study the bulk viscosity follows the definition from https://arxiv.org/pdf/1707.05876.pdf (page 2)
    
    [in]   conf     Dictionary containing all testcase specific frequency independend configuration parameters
    
    [out]  conf     Updated dictionary containing the material properties

    """
    
    # Parameters for lossless problem
    conf['c'] = 343. # [m/s] speed of sound in air
    conf['rho'] = 1.204 # [kg/m^3] density of air
    
    if Lossy:    
        # Parameters for lossy simulation
        conf['lambda_tc'] = 2.514*10**(-2) # [W/m/K] thermal conductivity of air
        conf['Cp'] = 1007. # [J/kg/K] specific heat 
        conf['mu'] = 1.825*10**(-5) # [kg/m/s] dynamic viscosity of (or coefficient of viscosity)
        conf['eta'] = 0.6*conf['mu'] # [kg/m/s] bulk viscosity
        conf['gamma'] = 1.40 # [] specific heat ratio of air
        conf['M_molar'] = 0.0289644 # [kg/mol] mass molar of air
        conf['R'] = 8.3144626 # [J/K/mol] gas constant
        conf['r'] = conf['R']/conf['M_molar'] # [J/K/kg] mass-specific gas constant
    
    return conf 
    
def freqDependConfig(conf,curFreq,Lossy):
    """
    Defines and stores all frequency dependend model lossless and lossy configuration properties.
    Function call updates parameters in each frequency loop.
    /!\ Results for DRY air. Humidity can be taken into account.
    /!\ The lossy wavenumbers, tau_a, tau_h, phi_a and phi_h depend on the chosen harmonic time dependence. 
    Written here when e^(-i*omega*t) is used for the physical quantities.
    
    [in]   conf     Dictionary containing all testcase specific frequency independend configuration parameters
    [in]   curFreq  Current calculation frequency.
    [in]   Lossy    True or False parameter in order to consider or not the losses
    
    [out]  conf     Updated dictionary containing all testcase specific frequency dependend and independend configuration parameters
    """
    
    # frequency and wavelength
    conf['frq'] = conf['freqList'][curFreq] # [1/s] current frequency
    conf['omega'] = 2*np.pi*conf['frq'] # [1/s] circular frequency
    
    # wavenumbers
    conf['k'] = conf['omega']/conf['c'] # [1/m] wave number
    
    # Admittance   
    conf['YBC'] = 1./(conf['rho']*conf['c']) # [m^3/Pas] acoustic admittance   
    
    # computation of paramaters
    if Lossy:
        # coefficient of beta
        conf['beta'] = conf['rho']*conf['r'] # [Pa/K] increase in pressure per unit increase in temperature at constant density for an ideal gas
        
        # characteristic lengths
        conf['l_v'] = (conf['eta'] + 4/3*conf['mu'])/(conf['rho']*conf['c']) # [m] viscous length 
        conf['l_h'] = conf['lambda_tc']/(conf['rho']*conf['c']*conf['Cp']) # [m] thermal length
        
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
        
        # viscous boundary layer
        conf['delta_v'] = np.sqrt(2*conf['mu']/(conf['rho']*conf['omega']))        

    else:     
        conf['sk'] = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor
     
    return conf