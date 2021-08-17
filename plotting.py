#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 15:59:53 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
from auxiliaryFunctions import evaluateModelDimensions
from lossymatrices import transGlobtoLoc
import numpy as np
from matplotlib import pyplot
import matplotlib.lines as mlines
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import plotinpy as pnp

# import seaborn as sns
# matplotlib.rcParams['figure.dpi'] = 200
# print("Matplotlib backend: ", pyplot.get_backend()) # possible backends: MacOSX Qt5Agg Gtk3Agg TkAgg WxAgg Agg Qt5Cairo GTK3Cairo TkCairo WxCairo Cairo
# pyplot.switch_backend('TkAgg')   
    

def linePlotDuct(conf,evalx,idx,FPcoord,p_array,p_analytic_array,p_fp_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for all considered frequencies.
    Plot boundary values, and, if calculated, field point and analytical results.
    """
    
    # 2D line plot for all frequencies 
    fig,ax = pyplot.subplots( figsize=(12, 7))
    figName = 'Acoustic pressure for ' + str(conf['freqList']) + 'Hz at boundary'
    handles,labels = list(),list()
    if np.all(p_array): 
        p1a = ax.plot(evalx,p_array[idx,:].real,'r')
        p1b = ax.plot(evalx,p_array[idx,:].imag,'b')
        p1c = ax.plot(evalx,np.absolute(p_array[idx,:]),'g')
        handles += [p1a[0],p1b[0],p1c[0]]
        labels += ['p_real','p_imag','p_abs']
    if np.all(p_analytic_array): 
        p2a = ax.plot(evalx,p_analytic_array.real,'ro')
        p2b = ax.plot(evalx,p_analytic_array.imag,'bo')
        p2c = ax.plot(evalx,np.absolute(p_analytic_array),'go')
        handles += [p2a[0],p2b[0],p2c[0]]
        labels += ['p_ana_real','p_ana_imag','p_ana_abs']
    if np.all(p_fp_array):  
        p3a = ax.plot(FPcoord[:,0],p_fp_array.real,'rx-')
        p3b = ax.plot(FPcoord[:,0],p_fp_array.imag,'bx-')
        p3c = ax.plot(FPcoord[:,0],np.absolute(p_fp_array),'gx-')
        handles += [p3a[0],p3b[0],p3c[0]]
        labels += ['p_fp_real','p_fp_imag','p_fp_abs']
    ax.set_xlabel('x [m]')
    ax.set_ylabel('acoustic pressure pa [Pa]')
    ax.legend(handles, labels, loc='best')
    ax.set_title(figName)   
    pyplot.setp(ax.lines,linewidth=0.5,markersize=3)                                   
    pyplot.show()

    
def contourPlotDuct(conf,freq,evalx,idx,samplePoints,p_array,discCoord):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for one frequency.
    Plot boundary values as contourplot inside domain by interpolating in y direction
    """
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    y_vec = np.linspace(yMinMax[0], yMinMax[1], samplePoints)
    
    curFreq = conf['freqList'][freq]
    fig, (ax1, ax2, ax3) = pyplot.subplots(nrows=3, figsize=(16, 9))
    fs = 16
    cmap = cm.coolwarm
    cntr1 = ax1.imshow(p_array[(idx,),freq].real,
                       interpolation='lanczos',
                       cmap=cmap,
                       extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                       origin='lower', aspect='auto')
    fig.colorbar(cntr1, ax=ax1)
    ax1.set_ylabel('duct height [m]',fontsize = fs)
    ax1.set_title('acoustic pressure for ' + str(curFreq) + 'Hz interpolated from boundary values ...real part [Pa]',fontsize = fs)
    cntr2 = ax2.imshow(p_array[(idx,),freq].imag,
                       interpolation='lanczos',
                       cmap=cmap,
                       extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                       origin='lower', aspect='auto')
    fig.colorbar(cntr2, ax=ax2)
    ax2.set_ylabel('duct height [m]',fontsize = fs)
    ax2.set_title('... imaginary part [Pa]',fontsize = fs)
    cntr3 = ax3.imshow(np.absolute(p_array[(idx,),freq]),
                       interpolation='lanczos',
                       cmap=cmap,
                       extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                       origin='lower', aspect='auto')
    fig.colorbar(cntr3, ax=ax3)
    ax3.set_title('... absolute value [Pa]',fontsize = fs)
    ax3.set_xlabel('duct length [m]',fontsize = fs)
    ax3.set_ylabel('duct height [m]',fontsize = fs)
    pyplot.subplots_adjust(hspace=0.5)
    pyplot.show()
    
def plotResultsSurfaceLossless(fIdx,theta,p_array):
    '''
    Plot results on surface

    '''

    # plot of acoustic pressure
    pyplot.figure(0)
    pyplot.scatter(theta,np.abs(p_array))
    pyplot.xlabel('Angle, deg.')
    pyplot.ylabel('Acoustic pressure, Pa')
        
def plotResultsSurfaceLossy(conf,theta,fIdx,p_array,ph_array,vx_array,vy_array,vz_array,p_analytic_array,ph_analytic_array,v_t_analytic_array,v_n_analytic_array,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z):
    '''
    Results in case of losses
    '''
    
    curFreq = conf['freqList'][fIdx]
    fs = 16
    vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,vx_array[:,fIdx],vy_array[:,fIdx],vz_array[:,fIdx])

    # plot of acoustic pressure    
    figName = 'acoustic pressure for ' + str(curFreq) + 'Hz on the surface'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(theta,np.abs(p_array[:,fIdx]),'r*')
    if np.all(p_analytic_array): axB.plot(theta,np.abs(p_analytic_array[:,fIdx]),'b+')    
    axB.set_title(figName,fontsize = fs)
    axB.set_xlabel('theta angle [°]',fontsize = fs)
    axB.set_ylabel('acoustic pressure [Pa]',fontsize = fs)
    axB.legend(['BEM results','Analytical results'])
    pyplot.grid()
    pyplot.show() 
    
    # plot of thermal pressure
    figName = 'thermal pressure for ' + str(curFreq) + 'Hz on the surface'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(theta,np.abs(ph_array[:,fIdx]),'r*')
    if np.all(ph_analytic_array): axB.plot(theta,np.abs(ph_analytic_array[:,fIdx]),'b+')    
    axB.set_title(figName,fontsize = fs)
    axB.set_xlabel('theta angle [°]',fontsize = fs)
    axB.set_ylabel('thermal pressure [Pa]',fontsize = fs)
    axB.legend(['BEM results','Analytical results'])
    pyplot.grid()
    pyplot.show() 

    # plot of tangential viscous velocity
    figName = 'Tangential viscous velocity for ' + str(curFreq) + 'Hz on the surface'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(theta,np.abs(np.sqrt(vect1[:,None]**2+vect2[:,None]**2)),'r*')
    if np.all(v_t_analytic_array): axB.plot(theta,np.abs(v_t_analytic_array[:,fIdx]),'b+')    
    axB.set_title(figName,fontsize = fs)
    axB.set_xlabel('theta angle [°]',fontsize = fs)
    axB.set_ylabel('Magnitude [m/s]',fontsize = fs)
    axB.legend(['BEM results','Analytical results'])
    pyplot.grid()
    pyplot.show() 

    # plot of normal viscous velocity
    figName = 'Normal viscous velocity for ' + str(curFreq) + 'Hz on the surface'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(10, 10))
    axB.plot(theta,np.abs(vecn[:,None]),'r*')
    if np.all(v_n_analytic_array): axB.plot(theta,np.abs(v_n_analytic_array[:,fIdx]),'b+')    
    axB.set_title(figName,fontsize = fs)
    axB.set_xlabel('theta angle [°]',fontsize = fs)
    axB.set_ylabel('Magnitude [m/s]',fontsize = fs)
    axB.legend(['BEM results','Analytical results'])
    pyplot.grid()
    pyplot.show() 
    
def plot2ComplexMatrices(M1,M2,titleM1,titleM2,absOn):
    arg1 = np.real(M1)
    arg2 = np.imag(M1)
    arg3 = np.real(M2)
    arg4 = np.imag(M2)
    if absOn: 
        arg1 = np.abs(arg1)
        arg2 = np.abs(arg2)
        arg3 = np.abs(arg3)
        arg4 = np.abs(arg4)
    
    fig, axs = pyplot.subplots(nrows=2,ncols = 2, figsize=(14, 12))
    fs = 12
    font = {'family' : 'normal',
            'weight' : 'bold',
            'size'   : fs}
    
    pyplot.rc('font', **font)
    cmap = cm.coolwarm
    cntr1 = axs[0,0].imshow(arg1,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr1, ax=axs[0,0])
    axs[0,0].set_title(titleM1+' -> real')
    cntr2 = axs[0,1].imshow(arg2,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr2, ax=axs[0,1])
    axs[0,1].set_title(titleM1+' -> imag')
    cntr3 = axs[1,0].imshow(arg3,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr3, ax=axs[1,0])
    axs[1,0].set_title(titleM2+' -> real')
    cntr4 = axs[1,1].imshow(arg4,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr4, ax=axs[1,1])
    axs[1,1].set_title(titleM2+' -> imag')
    fig.tight_layout(h_pad=5)
    pyplot.show()
    pyplot.rcParams.update(pyplot.rcParamsDefault)
    
def plot8ComplexMatrices(matrices,titles):
    M1,M2,M3,M4,M5,M6,M7,M8 = [*matrices]
    t1,t2,t3,t4,t5,t6,t7,t8 = [*titles]
    
    arg1 = np.real(M1)
    arg2 = np.imag(M1)
    arg3 = np.real(M2)
    arg4 = np.imag(M2)
    arg5 = np.real(M3)
    arg6 = np.imag(M3)
    arg7 = np.real(M4)
    arg8 = np.imag(M4)
    arg9 = np.real(M5)
    arg10 = np.imag(M5)
    arg11 = np.real(M6)
    arg12 = np.imag(M6)
    arg13 = np.real(M7)
    arg14 = np.imag(M7)
    arg15 = np.real(M8)
    arg16 = np.imag(M8)
    
    fig, axs = pyplot.subplots(nrows=8,ncols = 2, figsize=(14, 48))
    fs = 12
    font = {'family' : 'normal',
            'weight' : 'bold',
            'size'   : fs}
    
    pyplot.rc('font', **font)
    cmap = cm.coolwarm
    cntr1 = axs[0,0].imshow(arg1,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr1, ax=axs[0,0])
    axs[0,0].set_title(t1+' -> real')
    cntr2 = axs[0,1].imshow(arg2,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr2, ax=axs[0,1])
    axs[0,1].set_title(t1+' -> imag')
    cntr3 = axs[1,0].imshow(arg3,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr3, ax=axs[1,0])
    axs[1,0].set_title(t2+' -> real')
    cntr4 = axs[1,1].imshow(arg4,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr4, ax=axs[1,1])
    axs[1,1].set_title(t2+' -> imag')
    cntr5 = axs[2,0].imshow(arg5,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr5, ax=axs[2,0])
    axs[2,0].set_title(t3+' -> real')
    cntr6 = axs[2,1].imshow(arg6,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr6, ax=axs[2,1])
    axs[2,1].set_title(t3+' -> imag')
    cntr7 = axs[3,0].imshow(arg7,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr7, ax=axs[3,0])
    axs[3,0].set_title(t4+' -> real')
    cntr8 = axs[3,1].imshow(arg8,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr8, ax=axs[3,1])
    axs[3,1].set_title(t4+' -> imag')
    cntr9 = axs[4,0].imshow(arg9,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr9, ax=axs[4,0])
    axs[4,0].set_title(t5+' -> real')
    cntr10 = axs[4,1].imshow(arg10,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr10, ax=axs[4,1])
    axs[4,1].set_title(t5+' -> imag')
    cntr11 = axs[5,0].imshow(arg11,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr11, ax=axs[5,0])
    axs[5,0].set_title(t6+' -> real')
    cntr12 = axs[5,1].imshow(arg12,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr12, ax=axs[5,1])
    axs[5,1].set_title(t6+' -> real')
    cntr13 = axs[6,0].imshow(arg13,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr13, ax=axs[6,0])
    axs[6,0].set_title(t7+' -> imag')
    cntr14 = axs[6,1].imshow(arg14,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr14, ax=axs[6,1])
    axs[6,1].set_title(t7+' -> imag')
    cntr15 = axs[7,0].imshow(arg15,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr15, ax=axs[7,0])
    axs[7,0].set_title(t8+' -> real')
    cntr16 = axs[7,1].imshow(arg16,
                       cmap=cmap,
                       aspect=1)
    fig.colorbar(cntr16, ax=axs[7,1])
    axs[7,1].set_title(t8+' -> imag')
    #fig.tight_layout(h_pad=5)
    pyplot.show()
    pyplot.rcParams.update(pyplot.rcParamsDefault)    
    
def gridPlotFPDuct(conf,FPcoord,fIdx,p_fp_array):
    """
    Plot coordinates of 2D field point grid in x/y direction.
    Plot real, imaginary and absolute acoustic pressure along x direction for one frequency.
    """
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(FPcoord)
    
    zPos = (zMinMax[0]+zMinMax[1])/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    
    # FP coord and values
    figA, (axA, axB) = pyplot.subplots(nrows=2, figsize=(16, 9))
    axA.plot(FPcoord[:,0],FPcoord[:,1],'x')
    axA.set_title('field point coordinates (z='+str(zPos)+'m)',fontsize = fs)
    axA.set_xlabel('duct length [m]',fontsize = fs)
    axA.set_ylabel('duct height [m]',fontsize = fs)
    axA.grid(which='major', axis='both')
    axB.plot(FPcoord[:,0],p_fp_array[:,fIdx].real,'rx')
    axB.plot(FPcoord[:,0],p_fp_array[:,fIdx].imag,'bx')    
    axB.set_title('acoustic pressure for ' + str(curFreq) + 'Hz at field points inside domain (z='+str(zPos)+'m)',fontsize = fs)
    axB.set_xlabel('duct length [m]',fontsize = fs)
    axB.set_ylabel('acoustic pressure [Pa]',fontsize = fs)
    axB.legend(['real(pa)', 'imag(pa)'])
    #[i.set_xlim(xMinMax[0],xMinMax[1])for i in [axA,axB]]
    #axA.set_ylim(yMinMax[0],yMinMax[1])
    #axB.set_ylim(np.min((p_fp_array[:,fIdx].real.min(),p_fp_array[:,fIdx].imag.min())), np.max((p_fp_array[:,fIdx].real.max(),p_fp_array[:,fIdx].imag.max())))
    pyplot.subplots_adjust(hspace=0.5)
    pyplot.show()

def contour2DPlotFPDuct(conf,FPcoord,fIdx,p_fp_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x/y direction for one frequency.
    Plot values of 2D fieldpoint grid in interior/exterior domain as interpolated contourplot
    (only works for evenly sampled interior/exterior square grid)
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(FPcoord)
    
    zPos = (zMinMax[0]+zMinMax[1])/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    
    try:
        # reshape into meshgrid format
        xx = FPcoord[:,0].reshape(len(np.unique(FPcoord[:,0])),-1)
        yy = FPcoord[:,1].reshape(len(np.unique(FPcoord[:,0])),-1)
        pFP = p_fp_array[:,fIdx].reshape(len(np.unique(FPcoord[:,0])),-1)
        
        # 2D contourplot
        fig, (ax1, ax2, ax3) = pyplot.subplots(nrows=3, figsize=(16, 9))
        cntr1 = ax1.contourf(xx,yy,pFP.real,cmap='seismic')
        fig.colorbar(cntr1, ax=ax1)
        ax1.set_ylabel('duct height [m]',fontsize = fs)
        ax1.set_title('acoustic pressure for ' + str(curFreq) + 'Hz at field points inside domain (z='+str(zPos)+'m) ...real part [Pa]',fontsize = fs)
        cntr2 = ax2.contourf(xx,yy,pFP.imag,cmap='seismic')
        fig.colorbar(cntr2, ax=ax2)
        ax2.set_ylabel('duct height [m]',fontsize = fs)
        ax2.set_title('... imaginary part [Pa]',fontsize = fs)
        cntr3 = ax3.contourf(xx,yy,np.absolute(pFP),cmap='seismic')
        fig.colorbar(cntr3, ax=ax3)
        ax3.set_title('... absolute value [Pa]',fontsize = fs)
        ax3.set_xlabel('duct length [m]',fontsize = fs)
        ax3.set_ylabel('duct height [m]',fontsize = fs)
        #[i.set_xlim(xx.min(), xx.max()) for i in [ax1,ax2,ax3]]
        #[i.set_ylim(yy.min(), yy.max()) for i in [ax1,ax2,ax3]]
        #pyplot.subplots_adjust(hspace=0.5)
        pyplot.show()
    except ValueError:
        print("Coudn't execute contour2DPlotFPDuct!")

def contour3DPlotFPDuct(conf,FPcoord,fIdx,p_fp_array): 
    """
    Plot real, imaginary and absolute acoustic pressure along x/y direction for one frequency.
    Plot values of 2D fieldpoint grid in interior/exterior domain as interpolated contourplot 
    with acoustic pressure as 3rd dimension.
    (only works for evenly sampled interior/exterior square grid)
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(FPcoord)
    
    zPos = (zMinMax[0]+zMinMax[1])/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    
    try:
        # reshape into meshgrid format
        xx = FPcoord[:,0].reshape(len(np.unique(FPcoord[:,0])),-1)
        yy = FPcoord[:,1].reshape(len(np.unique(FPcoord[:,0])),-1)
        pFP = p_fp_array[:,fIdx].reshape(len(np.unique(FPcoord[:,0])),-1)
        
        # 3D contourplot (3rd dimension given by pressure value)
        fig = pyplot.figure(figsize=(16, 9))
        ax = pyplot.axes(projection='3d')
        
        norm = pyplot.Normalize(pFP.real.min(), pFP.real.max())  # Normalize to [0,1]
        colors = cm.viridis(norm(pFP.real))
        rcount, ccount, _ = colors.shape
        surf = ax.plot_surface(xx, yy,pFP.real, rcount=rcount, ccount=ccount,
                           facecolors=colors, shade=False)
        surf.set_facecolor((.2,.2,.2,.2))
        surf2 = ax.plot_surface(xx, yy,pFP.imag,cmap='viridis', rstride=1, cstride=1, shade=True,
                       linewidth=20., antialiased=False)
        ax.set_title('real and imag acoustic pressure for ' + str(curFreq) + 'Hz at field points inside domain (z='+str(zPos)+'m)',fontsize = fs)
        ax.set_xlabel('duct length [m]',fontsize = fs)
        ax.set_ylabel('duct height [m]',fontsize = fs)
        ax.set_zlabel('acoustic pressure [Pa]',fontsize = fs) 
        fig.colorbar(surf2, shrink=0.5, aspect=10)
        pyplot.show()
    except ValueError:
        print("Coudn't execute contour3DPlotFPDuct!") 
    
def coordPlotFP(conf,FPcoord3D,constPlane):
    """
    Plot coordinates of 2D field point grid. 3rd constant direction (constPlane) 
    will be determined.
    """

    remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T

    # parameter for the plotting
    constPos = (FPcoord3D[constPlane,:].min()+FPcoord3D[constPlane,:].max())/2
    coords = ['x','y','z']
    fs = 16
    numPtsPerAngle = conf['numRadialPts']
    
    if conf['numThetaPts']>1 and (constPlane == 0 or constPlane == 1):        
        for i in range(conf['numThetaPts']):
            # 2D FP coord
            figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
            axA.plot(FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,0],FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,1],'rx')
            axA.set_title('field point coordinates ('+coords[constPlane]+'='+str(constPos)+'m)',fontsize = fs)
            axA.grid(which='major', axis='both')
            axA.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
            axA.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
            pyplot.show()    
    
    elif conf['numPhiPts']>1 and (constPlane == 2):        
        for i in range(conf['numPhiPts']):
            # 2D FP coord
            figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
            axA.plot(FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,0],FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,1],'rx')
            axA.set_title('field point coordinates ('+coords[constPlane]+'='+str(constPos)+'m)',fontsize = fs)
            axA.grid(which='major', axis='both')
            axA.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
            axA.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
            pyplot.show() 
    else:
        # 2D FP coord
        figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
        axA.plot(FPcoord[:,0],FPcoord[:,1],'rx')
        axA.set_title('field point coordinates ('+coords[constPlane]+'='+str(constPos)+'m)',fontsize = fs)
        axA.grid(which='major', axis='both')
        axA.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
        axA.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
        pyplot.show() 
        

def valuePlotFP(conf,FPcoord3D,fIdx,p_fp_array,p_analytic_array,constPlane,SphericalPoints):
    """
    Plot calculated and anaytical real, imaginary and absolute acoustic pressure for one frequency.
    3rd constant direction (constPlane) will be determined.
    Only works if fieldpoints are alligned (e.g. along radial line).
    """
    
    # parameters for the plotting
    coords = ['x','y','z']
    constPos = (FPcoord3D[constPlane,:].min()+FPcoord3D[constPlane,:].max())/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    numPtsPerAngle = conf['numRadialPts'] 

    if SphericalPoints: 
        remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
        FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
        # plotting according the selected constant coordinate
        if conf['numThetaPts']>1 and (constPlane == 0 or constPlane == 1): # x or y is constant in this case
            for i in range(conf['numThetaPts']):
                # coordinates of the points
                coord = (FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,0]**2 + FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,1]**2)**(1/2)
                
                # 2D FP values
                figName = 'acoustic pressure for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m) \n for the '+str(i+1)+'-th theta direction'
                figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
                axB.plot(coord,p_fp_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].real,'r',coord,p_fp_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].imag,'b',coord,np.abs(p_fp_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx]),'g')
                if np.all(p_analytic_array): axB.plot(coord,p_analytic_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].real,'ro',coord,p_analytic_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].imag,'bo',coord,np.abs(p_analytic_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx]),'go')    
               
                # legend of the axes
                axB.set_title(figName,fontsize = fs)
                axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
                axB.set_ylabel('Acoustic pressure [Pa]',fontsize = fs)
                
                # legend of the markers + real/imag/abs part
                leg1 = axB.legend(['real','imag','abs'], loc = 'upper right')
                analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                          markersize=None, label='Analytical solution')
                BEM_sol = mlines.Line2D([], [], color= None, marker='_', linestyle='None',
                                          markersize=None, label='BEM solution')            
                axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
                axB.add_artist(leg1) # to consider the first legend too
                pyplot.show() 
    
                        
        elif conf['numPhiPts']>1 and (constPlane == 2): # z is constant 
            for i in range(conf['numPhiPts']):
                # coordinates of the points
                coord = (FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,0]**2 + FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,1]**2)**(1/2)
                
                # 2D FP values
                figName = 'acoustic pressure for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m) \n for the '+str(i+1)+'-th phi direction'
                figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
                axB.plot(coord,p_fp_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].real,'r',coord,p_fp_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].imag,'b',coord,np.abs(p_fp_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx]),'g')
                if np.all(p_analytic_array): axB.plot(coord,p_analytic_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].real,'ro',coord,p_analytic_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx].imag,'bo',coord,np.abs(p_analytic_array[i*numPtsPerAngle:(i+1)*numPtsPerAngle,fIdx]),'go')    
                
                # legend of the axes
                axB.set_title(figName,fontsize = fs)
                axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
                axB.set_ylabel('Acoustic pressure [Pa]',fontsize = fs)
                
                # legend of the markers + real/imag/abs part
                leg1 = axB.legend(['real','imag','abs'], loc = 'upper right')
                analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                          markersize=None, label='Analytical solution')
                BEM_sol = mlines.Line2D([], [], color= None, marker='_', linestyle='None',
                                          markersize=None, label='BEM solution')            
                axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
                axB.add_artist(leg1) # to consider the first legend too
                pyplot.show() 
                
        else: # in this case no difference between if x, y or z is chosen
            # coordinates of the points
            coord = (FPcoord[:,0]**2 + FPcoord[:,1]**2)**(1/2)
            
            # 2D FP values
            figName = 'acoustic pressure for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m)'
            figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
            axB.plot(coord,p_fp_array[:,fIdx].real,'r',coord,p_fp_array[:,fIdx].imag,'b',coord,np.abs(p_fp_array[:,fIdx]),'g')
            if np.all(p_analytic_array): axB.plot(coord,p_analytic_array[:,fIdx].real,'ro',coord,p_analytic_array[:,fIdx].imag,'bo',coord,np.abs(p_analytic_array[:,fIdx]),'go')    
                
            # legend of the axes
            axB.set_title(figName,fontsize = fs)
            axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
            axB.set_ylabel('Acoustic pressure [Pa]',fontsize = fs)
            
            # legend of the markers + real/imag/abs part
            leg1 = axB.legend(['real','imag','abs'], loc = 'upper right')
            analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                      markersize=None, label='Analytical solution')
            BEM_sol = mlines.Line2D([], [], color= None, marker='_', linestyle='None',
                                      markersize=None, label='BEM solution')            
            axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
            axB.add_artist(leg1) # to consider the first legend too
            pyplot.show()
    
    else:
        
        FPcoord = np.concatenate(([FPcoord3D[0,:]],[FPcoord3D[1,:]],[FPcoord3D[2,:]]), axis=0).T
        
        # coordinates of the points
        coord = (FPcoord[:,0]**2 + FPcoord[:,1]**2 + FPcoord[:,2]**2)**(1/2)
        
        # 2D FP values
        figName = 'acoustic pressure for ' + str(curFreq) + 'Hz at fieldpoints'
        figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
        axB.plot(coord,p_fp_array[:,fIdx].real,'r*',coord,p_fp_array[:,fIdx].imag,'b*',coord,np.abs(p_fp_array[:,fIdx]),'g*')
        if np.all(p_analytic_array): axB.plot(coord,p_analytic_array[:,fIdx].real,'ro',coord,p_analytic_array[:,fIdx].imag,'bo',coord,np.abs(p_analytic_array[:,fIdx]),'go')    
       
        # legend of the axes
        axB.set_title(figName,fontsize = fs)
        axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
        axB.set_ylabel('Acoustic pressure [Pa]',fontsize = fs)
        
        # legend of the markers + real/imag/abs part
        leg1 = axB.legend(['real','imag','abs'], loc = 'upper right')
        analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                  markersize=None, label='Analytical solution')
        BEM_sol = mlines.Line2D([], [], color= None, marker='*', linestyle='None',
                                  markersize=None, label='BEM solution')            
        axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
        axB.add_artist(leg1) # to consider the first legend too
        pyplot.show() 
        
def valuePlotFP_velocity(conf,FPcoord3D,fIdx,v_fp_array,v_analytic_array,constPlane,SphericalPoints):
    """
    Plot calculated and anaytical the absolute viscous velocity for one frequency.
    3rd constant direction (constPlane) will be determined.
    Only works if fieldpoints are alligned (e.g. along radial line).
    """

    # parameters for the plotting
    coords = ['x','y','z']
    constPos = (FPcoord3D[constPlane,:].min()+FPcoord3D[constPlane,:].max())/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    numPtsPerAngle = conf['numRadialPts'] 

    if SphericalPoints: 
        remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
        FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
        # plotting according the selected constant coordinate
        if conf['numThetaPts']>1 and (constPlane == 0 or constPlane == 1): # x or y is constant in this case
            for i in range(conf['numThetaPts']):
                # coordinates of the points
                coord = (FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,0]**2 + FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,1]**2)**(1/2)
                
                # 2D FP values
                figName = 'Viscous velocity for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m) \n for the '+str(i+1)+'-th phi direction'
                figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
                axB.plot(coord,np.abs(v_fp_array[:,fIdx]),'g-*')
                axB.plot(coord,np.abs(v_analytic_array[:,fIdx]),'go')                
                
                # legend of the axes
                axB.set_title(figName,fontsize = fs)
                axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
                axB.set_ylabel('Magnitude [m/s]',fontsize = fs)
                
                # legend of the markers + real/imag/abs part
                leg1 = axB.legend(['abs'], loc = 'upper right')
                analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                          markersize=None, label='Analytical solution')
                BEM_sol = mlines.Line2D([], [], color= None, marker='*', linestyle='None',
                                          markersize=None, label='BEM solution')            
                axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
                axB.add_artist(leg1) # to consider the first legend too
                pyplot.show() 
    
                        
        elif conf['numPhiPts']>1 and (constPlane == 2): # z is constant 
            for i in range(conf['numPhiPts']):
                # coordinates of the points
                coord = (FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,0]**2 + FPcoord[i*numPtsPerAngle:(i+1)*numPtsPerAngle,1]**2)**(1/2)
                
                # 2D FP values
                figName = 'Viscous velocity for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m) \n for the '+str(i+1)+'-th phi direction'
                figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
                axB.plot(coord,np.abs(v_fp_array[:,fIdx]),'g-*')
                axB.plot(coord,np.abs(v_analytic_array[:,fIdx]),'go')                
                
                # legend of the axes
                axB.set_title(figName,fontsize = fs)
                axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
                axB.set_ylabel('Magnitude [m/s]',fontsize = fs)
                
                # legend of the markers + real/imag/abs part
                leg1 = axB.legend(['abs'], loc = 'upper right')
                analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                          markersize=None, label='Analytical solution')
                BEM_sol = mlines.Line2D([], [], color= None, marker='*', linestyle='None',
                                          markersize=None, label='BEM solution')            
                axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
                axB.add_artist(leg1) # to consider the first legend too
                pyplot.show() 
                
        else: # in this case no difference between if x, y or z is chosen
            # coordinates of the points
            coord = (FPcoord[:,0]**2 + FPcoord[:,1]**2)**(1/2)
            
            # 2D FP values
            figName = 'Viscous velocity for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m)'
            figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
            axB.plot(coord,np.abs(v_fp_array[:,fIdx]),'g-*')
            axB.plot(coord,np.abs(v_analytic_array[:,fIdx]),'go')    
                
            # legend of the axes
            axB.set_title(figName,fontsize = fs)
            axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
            axB.set_ylabel('Magnitude [m/s]',fontsize = fs)
            
            # legend of the markers + real/imag/abs part
            leg1 = axB.legend(['abs'], loc = 'upper right')
            analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                      markersize=None, label='Analytical solution')
            BEM_sol = mlines.Line2D([], [], color= None, marker='*', linestyle='None',
                                      markersize=None, label='BEM solution')            
            axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
            axB.add_artist(leg1) # to consider the first legend too
            pyplot.show()
    
    else:
        
        FPcoord = np.concatenate(([FPcoord3D[0,:]],[FPcoord3D[1,:]],[FPcoord3D[2,:]]), axis=0).T
        
        # coordinates of the points
        coord = (FPcoord[:,0]**2 + FPcoord[:,1]**2 + FPcoord[:,2]**2)**(1/2)
        
        # 2D FP values
        figName = 'Viscous velocity for ' + str(curFreq) + 'Hz at fieldpoints'
        figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
        axB.plot(coord,v_fp_array[:,fIdx].real,'r*',coord,v_fp_array[:,fIdx].imag,'b*',coord,np.abs(v_fp_array[:,fIdx]),'g*')
        axB.plot(coord,v_analytic_array[:,fIdx].real,'ro',coord,v_analytic_array[:,fIdx].imag,'bo',coord,np.abs(v_analytic_array[:,fIdx]),'go')    
       
        # legend of the axes
        axB.set_title(figName,fontsize = fs)
        axB.set_xlabel('Distance from the centre of the sphere [m]',fontsize = fs)
        axB.set_ylabel('Magnitude [m/s]',fontsize = fs)
        
        # legend of the markers + real/imag/abs part
        leg1 = axB.legend(['real','imag','abs'], loc = 'upper right')
        analytical_sol = mlines.Line2D([], [], color = None , marker='o', linestyle='None',
                                  markersize=None, label='Analytical solution')
        BEM_sol = mlines.Line2D([], [], color= None, marker='*', linestyle='None',
                                  markersize=None, label='BEM solution')            
        axB.legend(handles=[analytical_sol, BEM_sol], loc = 'lower right')
        axB.add_artist(leg1) # to consider the first legend too
        pyplot.show() 

        

def triSurf3DPlotFP(conf,FPcoord3D,fIdx,p_fp_array,constPlane,view):
    """
    Plot real, imaginary and absolute acoustic pressure for one frequency.
    3rd constant direction (constPlane) will be determined.
    Plot values of 2D fieldpoint grid in interior/exterior domain as interpolated contourplot 
    of (tri_surf) with acoustic pressure as 3rd dimension.
    """
    
    remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
    
    coords = ['x','y','z']
    constPos = (FPcoord3D[constPlane,:].min()+FPcoord3D[constPlane,:].max())/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    pFP = p_fp_array[:,fIdx]
    
    try:
        # 3D contourplot (3rd dimension given by pressure value)
        fig = pyplot.figure(figsize=(16, 9))
        ax = fig.add_subplot(111, projection='3d')  
        #ax.set_proj_type('ortho')   
        ax.plot_trisurf(FPcoord[:,0], FPcoord[:,1], pFP, cmap=cm.jet, linewidth=0.1)
        ax.set_title('acoustic pressure for ' + str(curFreq) + 'Hz at field points('+coords[constPlane]+'='+str(constPos)+'m)',fontsize = fs)
        ax.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
        ax.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
        ax.set_zlabel('acoustic pressure [Pa]',fontsize = fs)     
        ax.view_init(45, view) #to get top view
        pyplot.show()
    
    except RuntimeError:
        print("Coudn't execute triSurf3DPlotFP!")
        
def valuePlotOneSideMM(conf,fIdx,discCoord_plane,p_array_plane,without):
    """
    Plot the repartition of the surface pressure along the waveguide. 
    Need to have ONLY the pressure at these nodes: discCoord_plane and 
    p_array_plane need therefore to be previously computed.
    The solid line show the analytical solution if the duct was empty and plain (i.e. a unit plane wave)
    """
    # get the current frequency
    curFreq = conf['freqList'][fIdx]
    
    # coordinates along the waveguide
    x = discCoord_plane[:,0]
    xmin = np.min(x) # minimal value for x. Needed for plotting the solid line
    xmax = np.max(x) # maxima value for x. Needed for plotting the solid line 
    
    # parameter for the plotting
    fs = 16
    
    # creation of the plot
    figName = 'Repartition of the acoustic pressure ' + str(without) + ' losses for ' + str(curFreq) + 'Hz \n on the upper surface (z=0) along the metamaterial'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(x,np.real(p_array_plane),'b*')    
    
    # legend of the axes
    axB.set_title(figName,fontsize = fs)
    axB.set_xlabel('x [m]',fontsize = fs)
    axB.set_ylabel('Magnitude [Pa]',fontsize = fs)  
    
    # horizontal lines
    pyplot.hlines(1, xmin, xmax,colors='red')
    pyplot.hlines(-1, xmin, xmax,colors='red')  
    pyplot.grid()
    pyplot.show()
        
def errorFreqPlot(freqList,eps,epsRel,title):
    
    fs = 16
    figA, (axA,axB) = pyplot.subplots(nrows=2, figsize=(16, 9))
    axA.plot(freqList,epsRel,'rx-',linewidth=0.1)
    axA.set_title('Error 2-Norm of ' + title,fontsize = fs)
    axA.set_ylabel('relative error',fontsize = fs)
    axB.plot(freqList,eps,'bx-',linewidth=0.1)
    axB.set_xlabel('Frequency [Hz]',fontsize = fs)
    axB.set_ylabel('absolute error',fontsize = fs)
    pyplot.show()
    
def singleValueFreqPlot(freqList,p_abs,p_analytic_abs):
    
    fs = 16
    figA, (axA) = pyplot.subplots(nrows=1, figsize=(16, 9))
    axA.plot(freqList,p_analytic_abs,'r')
    axA.plot(freqList,p_abs,'b')
    axA.set_title('Comparison absolute surface pressure',fontsize = fs)
    axA.set_ylabel('analytic / mean numerical [Pa]',fontsize = fs)
    axA.set_xlabel('Frequency [Hz]',fontsize = fs)
    pyplot.legend(['p_analytic','p_numerical'])  
    pyplot.show()
    
    
def diffErrorPlot(freqList,epsDiff,epsRelDiff):
    
    # to call for error measures:
    # diffErrorPlot(freqList,eps-epsTelles,epsRel-epsRelTelles)
    
    fs = 16
    figA, (axA,axB) = pyplot.subplots(nrows=2, figsize=(9, 6))
    axA.plot(freqList,epsRelDiff,'k')
    axA.set_title('Difference in error 2-Norm of acoustic pressure',fontsize = fs)
    axA.set_ylabel('relative error',fontsize = fs)
    axA.legend(['wO - with trafo'])
    axB.plot(freqList,epsDiff,'k')
    axB.set_xlabel('frequency [Hz]',fontsize = fs)
    axB.set_ylabel('absolute error',fontsize = fs)
    pyplot.show()
    
    
def simpleBarChart(values,labels,saveName):
    
    # to call for error measures:
    # epsValues = [epsQwOT[0],epsQwOTdGP[0],epsQwOTFP[0],epsQwOTFPdGP[0],epsTwOT[0],epsTwOTdGP[0],epsTwOTFP[0],epsTwOTFPdGP[0]]
    # epsRelValues = [epsRelQwOT[0],epsRelQwOTdGP[0],epsRelQwOTFP[0],epsRelQwOTFPdGP[0],epsRelTwOT[0],epsRelTwOTdGP[0],epsRelTwOTFP[0],epsRelTwOTFPdGP[0]]
    # labels = ('QwOT', 'QwOTdGP','QwOTFP','QwOTFPdGP','TwOT', 'TwOTdGP','TwOTFP','TwOTFPdGP')
    # simpleBarChart(epsValues,labels,"simpleAbsErrorBar.png")
    # simpleBarChart(epsRelValues,labels,"simpleRelErrorBar.png")
    
    fig, ax = pyplot.subplots()
    y_pos = np.arange(len(labels))
    #couleur = ['#000000', '#dbb243', '#2e42d3', '#e54fe3', '#f23434'] 
    my_colors = 'rgbkymc'
    
    pyplot.title('Error 2-norm of acoustic pressure')
    if 'Rel' in saveName: pyplot.ylabel('relative error')
    else: pyplot.ylabel('absolute error')
    #pyplot.xlabel("Candidats")
    
    c_rects = pyplot.bar(y_pos, values, align='center', alpha=0.6, color = my_colors)
    
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation='vertical')
    
    #pyplot.savefig('election_presidentielle.png')
    
    # def autolabel(rects): # to add percentages of bars
    #     # attach some text labels
    #     for rect in rects:
    #         height = rect.get_height()
    #         ax.text(rect.get_x() + rect.get_width()/2., height + 1,
    #                 '%.1f' % float(height),
    #                 ha='center', va='bottom')
        
    # autolabel(c_rects)
    ax.set_ylim(0.98*np.min(values), 1.02*np.max(values))
    pyplot.savefig(saveName,bbox_inches='tight')
    pyplot.show()


def brokenBarChart(values1,values2,labels,saveName):
    
    # to call for error measures:
    # labels = ('Q', 'QdGP','QFP','QFPdGP','T', 'TdGP','TFP','TFPdGP')
    # epsValueswOT = [epsQwOT[0],epsQwOTdGP[0],epsQwOTFP[0],epsQwOTFPdGP[0],epsTwOT[0],epsTwOTdGP[0],epsTwOTFP[0],epsTwOTFPdGP[0]]
    # epsRelValueswOT = [epsRelQwOT[0],epsRelQwOTdGP[0],epsRelQwOTFP[0],epsRelQwOTFPdGP[0],epsRelTwOT[0],epsRelTwOTdGP[0],epsRelTwOTFP[0],epsRelTwOTFPdGP[0]]
    # epsValueswT = [epsQwT[0],epsQwTdGP[0],epsQwTFP[0],epsQwTFPdGP[0],epsTwT[0],epsTwTdGP[0],epsTwTFP[0],epsTwTFPdGP[0]]
    # epsRelValueswT = [epsRelQwT[0],epsRelQwTdGP[0],epsRelQwTFP[0],epsRelQwTFPdGP[0],epsRelTwT[0],epsRelTwTdGP[0],epsRelTwTFP[0],epsRelTwTFPdGP[0]]
    # #epsValueswT = [entry*0.5 for entry in epsValues]
    # brokenBarChart(epsValueswOT,epsValueswT,labels,"absErrorComparisonBarWithBreaks.png")
    # brokenBarChart(epsRelValueswOT,epsRelValueswT,labels,"relErrorComparisonBarWithBreaks.png")
    
    y_pos = np.arange(len(labels))
    # If we were to simply plot pts, we'd lose most of the interesting
    # details due to the outliers. So let's 'break' or 'cut-out' the y-axis
    # into two portions - use the top (ax) for the outliers, and the bottom
    # (ax2) for the details of the majority of our data
    f, (ax, ax2) = pyplot.subplots(2, 1, sharex=True)
    
    if 'rel' in saveName: ax.set_title('Relative error 2-norm of acoustic pressure')
    else: ax.set_title('Absolute error 2-norm of acoustic pressure')
    
    # plot the same data on both axes
    width = 0.35
    ax.bar(y_pos- width/2, values1, width,alpha=0.6, label='wO Telles')
    ax.bar(y_pos+ width/2, values2, width, alpha=0.6, label='w Telles')
    ax2.bar(y_pos- width/2, values1, width, alpha=0.6)
    ax2.bar(y_pos+ width/2, values2, width, alpha=0.6)
    
    # zoom-in / limit the view to different portions of the data
    ax.set_ylim(0.98*np.min(values1+values2), 1.02*np.max(values1+values2))  # outliers only
    ax.legend()
    ax2.set_ylim(0, 0.04*np.min(values1+values2))  # most of the data
    
    # hide the spines between ax and ax2
    ax.spines['bottom'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax.xaxis.tick_top()
    ax.tick_params(labeltop=False)  # don't put tick labels at the top
    ax2.xaxis.tick_bottom()
    
    # This looks pretty good, and was fairly painless, but you can get that
    # cut-out diagonal lines look with just a bit more work. The important
    # thing to know here is that in axes coordinates, which are always
    # between 0-1, spine endpoints are at these locations (0,0), (0,1),
    # (1,0), and (1,1).  Thus, we just need to put the diagonals in the
    # appropriate corners of each of our axes, and so long as we use the
    # right transform and disable clipping.
    
    d = .015  # how big to make the diagonal lines in axes coordinates
    # arguments to pass to plot, just so we don't keep repeating them
    kwargs = dict(transform=ax.transAxes, color='k', clip_on=False)
    ax.plot((-d, +d), (-d, +d), **kwargs)        # top-left diagonal
    ax.plot((1 - d, 1 + d), (-d, +d), **kwargs)  # top-right diagonal
    
    kwargs.update(transform=ax2.transAxes)  # switch to the bottom axes
    ax2.plot((-d, +d), (1 - d, 1 + d), **kwargs)  # bottom-left diagonal
    ax2.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  # bottom-right diagonal
    
    # What's cool about this is that now if we vary the distance between
    # ax and ax2 via f.subplots_adjust(hspace=...) or pyplot.subplot_tool(),
    # the diagonal lines will move accordingly, and stay right at the tips
    # of the spines they are 'breaking'
    
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation='vertical')
    pyplot.savefig(saveName,bbox_inches='tight')
    pyplot.show()


def simpleBarChartWithBreaks(values,saveName):
    
    # to call for error measures:
    # epsValues = [epsQwOT[0],epsQwOTdGP[0],epsQwOTFP[0],epsQwOTFPdGP[0],epsTwOT[0],epsTwOTdGP[0],epsTwOTFP[0],epsTwOTFPdGP[0]]
    # epsRelValues = [epsRelQwOT[0],epsRelQwOTdGP[0],epsRelQwOTFP[0],epsRelQwOTFPdGP[0],epsRelTwOT[0],epsRelTwOTdGP[0],epsRelTwOTFP[0],epsRelTwOTFPdGP[0]]
    # simpleBarChartWithBreaks(epsValues,"simpleAbsErrorBarWithBreaks.png")
    # simpleBarChartWithBreaks(epsRelValues,"simpleRelErrorBarWithBreaks.png")

    pyplot.figure()
    pnp.plot_bars_with_breaks(
        values,
        [(0.05*np.min(values), 0.95*np.min(values))],
        style="~~",
        numOn = False,
        style_inv=True,
        break_args={"hatch": '///'})
    pyplot.savefig(saveName)
    
    
def coordsPlot2D(cpCoord,GPcoord):
    
    pyplot.scatter(cpCoord[0],cpCoord[1],c='r', marker='x',s=30)
    pyplot.scatter(GPcoord[:,0,0],GPcoord[:,0,1], c='b', marker='o',s=15)
    pyplot.xlabel('x [m]')
    pyplot.ylabel('y [m]')
    pyplot.title("Geometrical 2D Gauss and collocation point coordinates")
    pyplot.legend(['CP','GPs'])
    
    
def coordsPlot3D(cpCoord,GPcoord):
    
    fig = pyplot.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter3D(cpCoord[0],cpCoord[1],cpCoord[2],c='r', marker='x',s=30)
    ax.scatter3D(GPcoord[:,0,0],GPcoord[:,0,1],GPcoord[:,0,2], c='b', marker='o',s=8)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_title("Geometrical 3D Gauss and collocation point coordinates")
    ax.legend(['CP','GPs'])
    ax.view_init(30, 135)
    
    
def contMeshPlot(contMesh,eltype,nodeNumOn,centerPteNumOn,NormOn,TangOn,view,scalingFactor):
    
    a_num_nodes = np.asarray(range(contMesh['numNodes']))+1
    a_nodes = contMesh['nodes']
    a_elements = contMesh['elements']
    a_el_centerpoints = contMesh['elcenterpoint']
    a_el_normalvectors = contMesh['elnodalnvec'][0,:,:].transpose()
    a_t1 = contMesh['elnodaltvec1'][0,:,:].transpose()
    a_t2 = contMesh['elnodaltvec2'][0,:,:].transpose()
               
    fig1 = pyplot.figure()
    ax = fig1.add_subplot(111, projection='3d')

    '''shift graph in plot window so that it is somewhat in the middle'''
    fig1.subplots_adjust(left=-0.6, right=0.6, bottom=-0.6, top=0.6)

    '''extract X, Y and Z coordinates from node coordinates'''
    X = a_nodes[:,0]
    Y = a_nodes[:,1]
    Z = a_nodes[:,2]

    '''plot now only the nodes'''
    ax.scatter3D(X, Y, Z, c='tab:blue', marker='o', depthshade=False, s=8)
    '''
    to label the individual nodes correctly uniformly, we have to distinguish
    between single digits and double digits. We insert a space before the single
    digits so that the labels have equal distance to the nodes.
    '''
    
    if nodeNumOn:
        for i in range(len(a_num_nodes)):
            if a_num_nodes[i] < 10:
                label=' %d' %a_num_nodes[i]
            else:
                 label = '%d' %a_num_nodes[i]
            '''shift the text a bit so that it fits nicely to the nodes'''
            ax.text(X[i]+0.01, Y[i]+0.01, Z[i]-0.01, label, c='tab:blue', fontdict={'weight': 'ultralight'})

    '''
    now plot all the elements. For that we connect the first node in the element
    to the second, the second to the third, the third to the fourth. We also need
    to reconnect the fourth to the first. For that we extract all the respective
    indices and pass them together to the second ax.plot3D command.
    '''
    for k in a_elements:
                
        ax.plot3D(X[k], Y[k], Z[k], c='tab:blue', linewidth=0.8)
        if eltype == "quad":
            index=np.asarray([k[-1], k[0]])
            ax.plot3D(X[index], Y[index], Z[index], c='tab:blue', linewidth=0.8)
        
    for k in range(len(a_el_centerpoints)):
        
        if centerPteNumOn: 
            '''again distinguish between single and double digits'''
            if k<9:
                label = ' %d' % (k+1)
            else:
                label = '%d' % (k+1)
                
            ax.text(a_el_centerpoints[k,0]+0.01, a_el_centerpoints[k,1]+0.01, a_el_centerpoints[k,2]-0.01,       \
                    label, c='tab:red', fontdict={'weight': 'ultralight'})
        
    
        '''
        now plot the normal vectors of the elements. For that we loop over all centerpoints
        and give quiver the starting points (centerpoints) and the components of the
        vector (normalvectors) as an input. This resulting vector has length 1
        (because the normal vectors are normed to 1) which is why we scale them
        appropriately to a desired length
        '''
        
        if NormOn: 
            '''plot center nodes'''
            ax.scatter3D(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2], c='tab:red', marker='o', depthshade=False, s=6)
        
            ax.quiver(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2],     \
                      a_el_normalvectors[k,0], a_el_normalvectors[k,1], a_el_normalvectors[k,2],  \
                      length=scalingFactor, color='tab:red', linewidth=0.5)
                
        '''
        now plot the tangential vectors of the elements. For that we loop over all centerpoints
        and give quiver the starting points (centerpoints) and the components of the
        vector (normalvectors) as an input. This resulting vector has length 1
        (because the tangential vectors are normed to 1) which is why we scale them
        appropriately to a desired length
        '''
                
        if TangOn:
            
            if NormOn==False:
                '''plot center nodes'''
                ax.scatter3D(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2], c='tab:red', marker='o', depthshade=False, s=6)
                
            ax.quiver(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2],     \
                      a_t1[k,0], a_t1[k,1], a_t1[k,2], length=scalingFactor, color='tab:red', linewidth=0.5)
            ax.quiver(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2],     \
                      a_t2[k,0], a_t2[k,1], a_t2[k,2], length=scalingFactor, color='tab:red', linewidth=0.5)

    ax.set_xlabel('x', labelpad=6)
    ax.set_ylabel('y', labelpad=6)
    ax.set_zlabel('z')

    '''Leaves space between axis and graph'''
    ax.use_sticky_edges = False

    '''Remove gray background'''
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    '''Remove gray leftover edge lines'''
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    ax.view_init(15, view)
    
    return ax



def discMeshPlot(contMesh,discMesh,eltype,nodeNumOn,discNodeNumOn,NormOn,TangOn,view,scalingFactor):

    '''
    most parts are similar or same as for the continuous plot which is why
    only the new parts are commented.
    '''

    b_nodes = discMesh['nodes']
    b_nodalnvec = discMesh['nodalnvec']
    b_t1 = discMesh['nodaltvec1']
    b_t2 = discMesh['nodaltvec2']
    font = {'weight': 'ultralight',
            'size': 8}

    ax2 = contMeshPlot(contMesh,eltype,nodeNumOn,False,False,False,view,scalingFactor)
    
    ax2.scatter3D(b_nodes[:,0],b_nodes[:,1], b_nodes[:,2], c='k', marker='o', depthshade=False, s=4)
    
    for k in range(len(b_nodes)):

        if discNodeNumOn:
            '''
            This time we have 3 digit numbers which is why we insert up to two empty spaces.'''
            if k<9:
                label = '  %d' % (k+1)
            elif 9<=k<=98:
                label = ' %d' % (k+1)
            else:
                label = '%d' % (k+1)

            ax2.text(b_nodes[k,0]+0.01, b_nodes[k,1]+0.01, b_nodes[k,2]-0.01,       \
                         label, c='k', fontdict=font)

        if NormOn:
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_nodalnvec[k,0], b_nodalnvec[k,1], b_nodalnvec[k,2],       \
                       length=scalingFactor/2, color='k', linewidth=0.5)
                
        if TangOn:
            
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_t1[k,0], b_t1[k,1], b_t1[k,2],                     \
                       length=scalingFactor/2, color='k', linewidth=0.5)
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_t2[k,0], b_t2[k,1], b_t2[k,2],                     \
                       length=scalingFactor/2, color='k', linewidth=0.5)
                

def contMeshPlotDuct(contMesh,eltype,nodeNumOn,centerPteNumOn,NormOn,TangOn,scalingFactor):
    
    a_num_nodes = np.asarray(range(contMesh['numNodes']))+1
    a_nodes = contMesh['nodes']
    a_elements = contMesh['elements']
    a_el_centerpoints = contMesh['elcenterpoint']
    a_el_normalvectors = contMesh['elnodalnvec'][0,:,:].transpose()
    a_t1=contMesh['elnodaltvec1'][0,:,:].transpose()
    a_t2=contMesh['elnodaltvec2'][0,:,:].transpose()
               
    fig1 = pyplot.figure()
    ax = fig1.add_subplot(111, projection='3d')

    '''shift graph in plot window so that it is somewhat in the middle'''
    #fig1.subplots_adjust(left=-0.6, right=1.6, bottom=-0.6, top=0.6)

    '''extract X, Y and Z coordinates from node coordinates'''
    X = a_nodes[:,0]
    Y = a_nodes[:,1]
    Z = a_nodes[:,2]

    '''plot now only the nodes'''
    ax.scatter3D(X, Y, Z, c='tab:blue', marker='o', depthshade=False, s=8)
    '''
    to label the individual nodes correctly uniformly, we have to distinguish
    between single digits and double digits. We insert a space before the single
    digits so that the labels have equal distance to the nodes.
    '''
    
    if nodeNumOn:
        for i in range(len(a_num_nodes)):
            if a_num_nodes[i] < 10:
                label=' %d' %a_num_nodes[i]
            else:
                 label = '%d' %a_num_nodes[i]
            '''shift the text a bit so that it fits nicely to the nodes'''
            ax.text(X[i]-0.08, Y[i]-0.01, Z[i]+0.02, label, c='tab:blue', fontdict={'weight': 'ultralight'})

    '''
    now plot all the elements. For that we connect the first node in the element
    to the second, the second to the third, the third to the fourth. We also need
    to reconnect the fourth to the first. For that we extract all the respective
    indices and pass them together to the second ax.plot3D command.
    Attention!! here it is very important to know wether the data is generated
    in Matlab or Python. In Matlab, arrays start at 1, so it is necessary to
    write X[k-1], Y[k-1], Z[k-1], X[index-1], Y[index-1], Z[index-1]. Otherwise
    the the connections will be across other elements resulting in a total mess.
    '''
    for k in a_elements:
                
        ax.plot3D(X[k], Y[k], Z[k], c='tab:blue', linewidth=0.8)
        if eltype == "quad":
            index=np.asarray([k[-1], k[0]])
            ax.plot3D(X[index], Y[index], Z[index], c='tab:blue', linewidth=0.8)
        
    for k in range(len(a_el_centerpoints)):
        
        if centerPteNumOn: 
            '''again distinguish between single and double digits'''
            if k<9:
                label = ' %d' % (k+1)
            else:
                label = '%d' % (k+1)
                
            '''
            The following cases are just cosmetics for the plot, to avoid that the labels
            for the given vectors are placed unfortunately (e.g. the vector going through etc.)
            For vectors where we do not specifically define the shift of the label relative to
            the center node position, we have a default case. It is not guaranteed that these
            cases are valid or optimal for every mesh configurations. If in doubt, one can
            just simply comment out the if and elif clause and adjust the else clause globally
            for every vector.
            The first case corresponds to the normalvector [1 0 0], i.e the right wall.
            The second case for the normal vector [0 1 0], i.e. the back wall.
            '''
            if a_el_normalvectors[k,0] == 1:
                ax.text(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2]+0.02,       \
                        label, c='tab:red', fontdict={'weight': 'ultralight'})
            elif a_el_normalvectors[k,1] == -1:
                ax.text(a_el_centerpoints[k,0]-0.02, a_el_centerpoints[k,1]+0.03, a_el_centerpoints[k,2]-0.02,       \
                        label, c='tab:red', fontdict={'weight': 'ultralight'})
    
            elif a_el_normalvectors[k,2] == 1:
                ax.text(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2]-0.02,       \
                        label, c='tab:red', fontdict={'weight': 'ultralight'})
            else:
                ax.text(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2]-0.02,       \
                        label, c='tab:red', fontdict={'weight': 'ultralight'})
    
        '''
        now plot the normal vectors of the elements. For that we loop over all centerpoints
        and give quiver the starting points (centerpoints) and the components of the
        vector (normalvectors) as an input. This resulting vector has length 1
        (because the normal vectors are normed to 1) which is why we scale them
        appropriately to a desired length (here:0.1)
        '''
        
        if NormOn: 
            '''plot center nodes'''
            ax.scatter3D(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2], c='tab:red', marker='o', depthshade=False, s=6)
        
            ax.quiver(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2],     \
                      a_el_normalvectors[k,0], a_el_normalvectors[k,1], a_el_normalvectors[k,2],  \
                      length=scalingFactor, color='tab:red', linewidth=0.5)


        if TangOn:
            
            if NormOn==False:
                '''plot center nodes'''
                ax.scatter3D(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2], c='tab:red', marker='o', depthshade=False, s=6)
                
            ax.quiver(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2],     \
                      a_t1[k,0], a_t1[k,1], a_t1[k,2], length=scalingFactor, color='tab:red', linewidth=0.5)
            ax.quiver(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2],     \
                      a_t2[k,0], a_t2[k,1], a_t2[k,2], length=scalingFactor, color='tab:red', linewidth=0.5)

    '''
    Set the corresponding limits of the individual axes. Highly problem specific as
    the percentages have a great influence on the appearance if the proportions of the
    axes change.
    '''
    # ax.set_xlim(-0.03*X.max(), 1.03*X.max())
    # ax.set_ylim(-0.25*Y.max(), 1.25*Y.max())
    # ax.set_zlim(-0.5*Z.max(), 1.5*Z.max())

    ax.set_xlabel('x', labelpad=6)
    ax.set_ylabel('y', labelpad=6)
    ax.set_zlabel('z')
    
    # xMinMax,yMinMax,zMinMax = evaluateModelDimensions(contMesh['nodes'])
    # minLim = np.min(np.concatenate((xMinMax,yMinMax,zMinMax)))
    # maxLim = np.max(np.concatenate((xMinMax,yMinMax,zMinMax)))
    # ax.set_xlim(minLim,maxLim)
    # ax.set_ylim(0.2*minLim,0.2*maxLim)
    # ax.set_zlim(0.2*minLim,0.2*maxLim)
    
    ax.set_xticks((0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0))
    ax.set_yticks((0, 0.1, 0.2))
    ax.set_zticks((0, 0.1, 0.2))

    '''
    This would normally set the direction and length of the axis ticks. unfortunately
    this does not yet work for 3D plots in matplotlib, maybe in the next patch.
    '''
    ax.tick_params(axis="x", direction="out", length=6)
    ax.tick_params(axis="y", direction="out", length=6)
    ax.tick_params(axis="z", direction="out", length=6)

    '''
    This line is necessary, since matplotlib does not allow equal scaling of the
    axes. So we have to manually set the scaling of the axes. Also highly problem
    deüendent. Very difficult to tune in combination with view() and subplots_adjust()'''
    ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag([2.5, 0.5, 0.5, 1]))

    '''Leaves space between axis and graph'''
    ax.use_sticky_edges = False

    '''Remove gray background'''
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    '''Remove gray leftover edge lines'''
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')
    '''Remove default background grid'''
    ax.grid(False)
    '''
    Adjust the viewing angle onto graph. Very difficult to tune with get_proj,
    subplots_adjust and the shift of the labels.
    '''
    ax.view_init(35, 240)
    
    return ax



def discMeshPlotDuct(contMesh,discMesh,eltype,nodeNumOn,discNodeNumOn,NormOn,TangOn,scalingFactor):

    '''
    most parts are similar or same as for the continuous plot which is why
    only the new parts are commented.
    '''

    b_nodes = discMesh['nodes']
    b_nodalnvec = discMesh['nodalnvec']
    b_t1 = discMesh['nodaltvec1']
    b_t2 = discMesh['nodaltvec2']
    font = {'weight': 'ultralight',
            'size': 8}

    ax2 = contMeshPlotDuct(contMesh,eltype,nodeNumOn,False,False,scalingFactor)
    
    ax2.scatter3D(b_nodes[:,0],b_nodes[:,1], b_nodes[:,2], c='k', marker='o', depthshade=False, s=4)
    
    for k in range(len(b_nodes)):

        if discNodeNumOn:
            '''
            This time we have 3 digit numbers which is why we insert up to two empty spaces.'''
            if k<9:
                label = '  %d' % (k+1)
            elif 9<=k<=98:
                label = ' %d' % (k+1)
            else:
                label = '%d' % (k+1)


            if b_nodalnvec[k,0] == 1:
                ax2.text(b_nodes[k,0]+0.06, b_nodes[k,1], b_nodes[k,2]-0.015,       \
                          label, c='k', fontdict=font)
            elif b_nodalnvec[k,0] == -1:
                ax2.text(b_nodes[k,0]-0.12, b_nodes[k,1], b_nodes[k,2],       \
                          label, c='k', fontdict=font)

            elif b_nodalnvec[k,1] == 1:
                ax2.text(b_nodes[k,0]-0.04, b_nodes[k,1]+0.07, b_nodes[k,2]-0.02,       \
                          label, c='k', fontdict=font)
            elif b_nodalnvec[k,1] == -1:
                ax2.text(b_nodes[k,0], b_nodes[k,1]-0.04, b_nodes[k,2]-0.01,       \
                          label, c='k', fontdict=font)

            elif b_nodalnvec[k,2] == 1:
                ax2.text(b_nodes[k,0]-0.04, b_nodes[k,1], b_nodes[k,2]+0.06,       \
                          label, c='k', fontdict=font)
            elif b_nodalnvec[k,2] == -1:
                ax2.text(b_nodes[k,0]-0.01, b_nodes[k,1], b_nodes[k,2]-0.075,       \
                          label, c='k', fontdict=font)
            #special corner node case. Problem dependend, but not necessary
            elif k==216 or k==218 or k==219:
                ax2.text(b_nodes[k,0], b_nodes[k,1]-0.04, b_nodes[k,2]-0.015,       \
                          label, c='k', fontdict=font)
            else:
                ax2.text(b_nodes[k,0], b_nodes[k,1]-0.04, b_nodes[k,2]-0.01,       \
                         label, c='k', fontdict=font)
                    
        if NormOn:
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_nodalnvec[k,0], b_nodalnvec[k,1], b_nodalnvec[k,2],       \
                       length=scalingFactor/2, color='k', linewidth=0.5)
                
        if TangOn:
            
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_t1[k,0], b_t1[k,1], b_t1[k,2],                     \
                       length=scalingFactor/2, color='k', linewidth=0.5)
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_t2[k,0], b_t2[k,1], b_t2[k,2],                     \
                       length=scalingFactor/2, color='k', linewidth=0.5)
                