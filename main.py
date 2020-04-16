#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020

@author: simonep
"""

from configurationData import config, configFreq
from readInput import readMesh, discMesh, evalLocCoord
from kernel import regularIntegration, singularIntegration
from analytic import planeWave1Dduct
import numpy as np
from matplotlib import pyplot

# PREPROCESSING #

testcase = 'ductQuadMesh.msh'
evaluateFieldPoints = True

## FREQUENCY INDEPENDENT CONFIGURATION DATA ##
mat = 'air' # choose material
conf = config(mat)

## READ INPUT ##

# import and check physical mesh, calc normals and tangentials ###
geoA = readMesh(testcase,conf['IntExt']) # returns dic

# map to parameter space, convert to discontinous mesh ###
eta = evalLocCoord(conf['DiscAlpha'],conf['DiscElementOrder']) # isoparametric space coord for 4-node quadrangle
geoB = discMesh(geoA,eta) # returns dic

## INITIALIZE SOLUTION MATRIZES ##
evalx,idx = np.unique(np.round(geoB['nodes'][:,0],6),return_index=True)
p_array = np.zeros((geoB['numNodes'],len(conf['freqList'])),dtype=complex)
p_analytic_array = np.zeros ((len(evalx),len(conf['freqList'])),dtype=complex)
p_fp_array = np.zeros((conf['FPcoord'].shape[0],len(conf['freqList'])),dtype=complex)

for f in range(len(conf['freqList'])):
    
    ## FREQUENCY DEPENDENT CONFIG DATA##
    configFreq(conf,f)
    
    ## INITIALIZE ##
    G = np.zeros((geoB['numNodes'],geoB['numNodes']),dtype=complex) # single layer potential
    H = np.zeros((geoB['numNodes'],geoB['numNodes']),dtype=complex) # double layer potential
    c0 = np.zeros((1,geoB['numNodes']),dtype=float) # intialize integral free term for every cp
    countSing = 0 # counter to check total number of regular/singular integrations
    countReg = 0
    sk = 1j*conf['rho']*conf['c']*conf['k'] # multiplication factor

    ## MATRIX ASSEMBLY ##
    for cp in range(geoB['numNodes']): # collocation point loop
        cpCoord = geoB['nodes'][cp,:] # cp coordinates
        for el in range(geoB['numElements']): # element loop
            elindices = geoA['elements'][el,:] # cont node ids of the current element       
            isSingular = False
            
            for DOF in range(geoB['numNodPerEl']): # check if collocation point is on element (is equal to one of the DOF of element) so that 3D Green Func is singular
                if cp == elindices[DOF]:
                    isSingular = True
                    
            # ... choose then the relevant integration technique
            isSingular == False
            if isSingular:
                # Singular integration via polar coordinate transformation
                g_el,h_el,c_el = singularIntegration(geoA,geoB,conf,cpCoord,el,DOF,eta)
                #countSing += 1
            else:
                # Regular Gauss integration
                g_el,h_el,c_el = regularIntegration(geoA,geoB,conf,cpCoord,el)
                #countReg += 1
            
            # fill matrices with element vectors
            G[cp,geoB['numNodPerEl']*el:geoB['numNodPerEl']*(el+1)] = sk*g_el.T
            H[cp,geoB['numNodPerEl']*el:geoB['numNodPerEl']*(el+1)] = h_el.T
            c0[0,cp] += c_el # sum up integral free term for every cp over all elements (=1/0/0.5 inside domain/outside domain/on boundary)
            
        if conf['IntExt'] == -1: c0[0,cp] = 1+c0[0,cp] # complementary for exterior problems
        #outputMsgC0 = 'Sum over ' + str(geoB['numElements']) + ' elements at collocation point (' + str(cp+1) + '/' + str(geoB['numNodes']) + '): c0 =' + str(np.round(c0[0,cp],8))
        #print(outputMsgC0) # output message to check singularity
 
    H += np.diag(c0[0]) # add sum of integral free term to diagonal entries (dirac function =1, otherwise 0)

    ## BOUNDARY CONDITIONS ##
    
    # initialize Robin Boundary boundary condition # 
    vs = np.zeros((geoB['numNodes'],1),dtype=float) 
    Y = np.zeros((1,geoB['numNodes']),dtype=float)
    #lBid = np.where(np.absolute(geoB['nodes'][:,1]- 0)<10**(-8))[0] # Node indices left side of duct
    #rBid = np.where(np.absolute(geoB['nodes'][:,0]- 0.2)<10**(-8))[0] # Node indices right side of duct
    fBid = np.where(np.absolute(geoB['nodes'][:,0]- 0)<10**(-8))[0] # Node indices front of duct
    eBid = np.where(np.absolute(geoB['nodes'][:,0]- 3.4)<10**(-8))[0] # Node indices end side of duct
    # fill in vector entries
    vs[fBid] = conf['vBC_x0']
    Y[0,eBid] = 0#conf['YBC_xMax'] # column vector for velocity || TO DO: Discuss difference to COMSOL solution due to neg. admittance ||
    Y = np.diag(Y[0]) # diagonal matriz for admittance

    ## SOLVER ##
    
    # BEM equation: (H-GY)p=Gvs
    b = np.matmul(G,vs) # multiplication otherwise elementwise, =- works
    A = H - np.matmul(G,Y)
    p = np.linalg.solve(A, b)

    ## FIELD POINT EVALUATION ## 

    if evaluateFieldPoints:
        numFP = conf['FPcoord'].shape[0]
        
        # initialize
        g = np.zeros((numFP,geoB['numNodes']),dtype=complex) # single layer potential
        h = np.zeros((numFP,geoB['numNodes']),dtype=complex) # double layer potential

        # matriz assembly
        for fp in range(numFP): # field point loop
            for el in range(geoB['numElements']): # element loop
                # Regular Gauss integration
                g_el,h_el,__ = regularIntegration(geoA,geoB,conf,conf['FPcoord'][fp,:],el)

                # fill matrices with element vectors
                g[fp,geoB['numNodPerEl']*el:geoB['numNodPerEl']*(el+1)] = sk*g_el.T
                h[fp,geoB['numNodPerEl']*el:geoB['numNodPerEl']*(el+1)] = h_el.T
                
        # solver
        # BEM FP equation: p(y)=g^T(y)*vs+g^T(y)*Y*p(x)-h^T(y)*p(x)
        p_fp = np.matmul(g,vs)+np.matmul((np.matmul(g,Y)-h),p)
        p_fp_array[:,f] = p_fp[:,0]


    ## CHECKS ##
    #row_sum = np.sum(H,axis=1) # Check for 0Hz: should be nearly 0 
    #p_abs = np.absolute(p) #Check: should be close to rho*c for Y=1/rho*c and 0 for standing wave at Y=0
    
    ## VALIDATION ##
    p_analytic = planeWave1Dduct(conf,evalx)

    ## SAVE RESULTS ##
    p_array[:,f] = p[:,0]  
    p_analytic_array[:,f] = p_analytic[:,0]
    
# POSTPROCESSING #

p_abs_array = np.absolute(p_array)
p_abs_anal_array = np.absolute(p_analytic_array)

# 2D line plot for all frequencies 
figName = 'Acoustic pressure'# for ' + str(conf['frq']) + 'Hz'
pyplot.plot(evalx,p_array[idx,:].real,'r',evalx,p_array[idx,:].imag,'b',evalx,p_abs_array[idx,:],'g')
pyplot.plot(evalx,p_analytic_array.real,'ro',evalx,p_analytic_array.imag,'bo',evalx,p_abs_anal_array,'go')
pyplot.plot(conf['FPcoord'][:,0],p_fp_array.real,'rx',conf['FPcoord'][:,0],p_fp_array.imag,'bx',conf['FPcoord'][:,0],np.absolute(p_fp_array),'gx')
pyplot.xlabel('duct length x [m]')
pyplot.ylabel('acoustic pressure pa [Pa]')
pyplot.title(figName)                                               
#pyplot.legend(('Real(pa)','Imag(pa)','abs(pa)','fieldpoint'))
pyplot.show()

# 2D colorbar for one frequency
fig, (ax1, ax2, ax3) = pyplot.subplots(nrows=3, figsize=(16, 9))
fs = 16
cmap = 'viridis'
y_vec = np.linspace(0.0, 0.2, 10)
cntr1 = ax1.imshow(p[idx,:].real.T,
                   interpolation='nearest',
                   cmap=cmap,
                   extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                   origin='lower', aspect='auto')

fig.colorbar(cntr1, ax=ax1)
ax1.set_ylabel('duct height (m)',fontsize = fs)
ax1.set_title('acoustic sound pressure real part for ' + str(conf['frq']) + 'Hz in [Pa]',fontsize = fs)
cntr2 = ax2.imshow(p[idx,:].imag.T,
                   interpolation='nearest',
                   cmap=cmap,
                   extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                   origin='lower', aspect='auto')
fig.colorbar(cntr2, ax=ax2)
ax2.set_ylabel('duct height (m)',fontsize = fs)
ax2.set_title('... imaginary part [Pa]',fontsize = fs)
cntr3 = ax3.imshow(np.absolute(p[idx,:]).T,
                   interpolation='nearest',
                   cmap=cmap,
                   extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                   origin='lower', aspect='auto')
fig.colorbar(cntr3, ax=ax3)
ax3.set_title('... absolute value [Pa]',fontsize = fs)
ax3.set_xlabel('duct length (m)',fontsize = fs)
ax3.set_ylabel('duct height (m)',fontsize = fs)
pyplot.subplots_adjust(hspace=0.5)
pyplot.show()

#if __name__ == "__main__": # to call from terminal with arguments  (only possible if script is built of functions)
#    import sys
#    testcase = sys.argv[1]
#    main(testcase)

