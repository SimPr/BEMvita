#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 15:59:53 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
from configurationFunctions import evaluateModelDimensions
import numpy as np
from matplotlib import pyplot
#from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
#import seaborn as sns

def linePlotDuct(conf,evalx,idx,FPcoord,p_array,p_analytic_array,p_fp_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for all considered frequencies.
    Plot boundary values, and, if calculated, field point and analytical results.
    """
    
    # 2D line plot for all frequencies 
    figName = 'Acoustic pressure for ' + str(conf['freqList']) + 'Hz at boundary'
    pyplot.plot(evalx,p_array[idx,:].real,'r',evalx,p_array[idx,:].imag,'b',evalx,np.absolute(p_array[idx,:]),'g')
    if np.all(p_analytic_array): pyplot.plot(evalx,p_analytic_array.real,'ro',evalx,p_analytic_array.imag,'bo',evalx,np.absolute(p_analytic_array),'go')
    if np.all(p_fp_array):  pyplot.plot(FPcoord[:,0],p_fp_array.real,'rx',FPcoord[:,0],p_fp_array.imag,'bx')
    pyplot.xlabel('duct length x [m]')
    pyplot.ylabel('acoustic pressure pa [Pa]')
    pyplot.title(figName)                                               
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
    
def gridPlotFPDuct(conf,FPcoord,fIdx,p_fp_array,discCoord):
    """
    Plot coordinates of 2D field point grid in x/y direction.
    Plot real, imaginary and absolute acoustic pressure along x direction for one frequency.
    """
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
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

def contour2DPlotFPDuct(conf,FPcoord,fIdx,p_fp_array,discCoord):
    """
    Plot real, imaginary and absolute acoustic pressure along x/y direction for one frequency.
    Plot values of 2D fieldpoint grid in interior/exterior domain as interpolated contourplot
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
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

def contour3DPlotFPDuct(conf,FPcoord,fIdx,p_fp_array,discCoord): 
    """
    Plot real, imaginary and absolute acoustic pressure along x/y direction for one frequency.
    Plot values of 2D fieldpoint grid in interior/exterior domain as interpolated contourplot 
    with acoustic pressure as 3rd dimension.
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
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
    
def coordPlotFP(conf,FPcoord3D,p_fp_array,zeroPlane,discCoord):
    """
    Plot coordinates of 2D field point grid. 3rd constant direction (zeroPlane) 
    will be determined.
    """

    remainingIdx = np.where(np.array([0,1,2]) != zeroPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    coords = ['x','y','z']
    zPos = 0
    fs = 16
    
    # 2D FP coord
    figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axA.plot(FPcoord[:,0],FPcoord[:,1],'rx')
    axA.set_title('field point coordinates ('+coords[zeroPlane]+'='+str(zPos)+'m)',fontsize = fs)
    axA.grid(which='major', axis='both')
    axA.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
    axA.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
    pyplot.show()    

def valuePlotFP(conf,FPcoord3D,fIdx,p_fp_array,zeroPlane,discCoord):
    """
    Plot real, imaginary and absolute acoustic pressure for one frequency.
    3rd constant direction (zeroPlane) will be determined.
    Only works if fieldpoints are alligned (e.g. along radial line).
    """
    
    remainingIdx = np.where(np.array([0,1,2]) != zeroPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    coords = ['x','y','z']
    zPos = 0
    curFreq = conf['freqList'][fIdx]
    fs = 16
    
    # 2D FP values
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(FPcoord[:,0],p_fp_array[:,fIdx].real,'xr')
    axB.plot(FPcoord[:,0],p_fp_array[:,fIdx].imag,'xb')    
    axB.set_title('acoustic pressure for ' + str(curFreq) + 'Hz at field points inside domain ('+coords[zeroPlane]+'='+str(zPos)+'m)',fontsize = fs)
    axB.set_xlabel('x coordinate [m]',fontsize = fs)
    axB.set_ylabel('acoustic pressure [Pa]',fontsize = fs)
    axB.legend(['real(pa)', 'imag(pa)'])
    pyplot.show()  

def triSurf3DPlotFP(conf,FPcoord3D,fIdx,p_fp_array,zeroPlane,discCoord,view):
    """
    Plot real, imaginary and absolute acoustic pressure for one frequency.
    3rd constant direction (zeroPlane) will be determined.
    Plot values of 2D fieldpoint grid in interior/exterior domain as interpolated contourplot 
    of (tri_surf) with acoustic pressure as 3rd dimension.
    """
    
    remainingIdx = np.where(np.array([0,1,2]) != zeroPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    coords = ['x','y','z']
    zPos = 0
    curFreq = conf['freqList'][fIdx]
    fs = 16
    pFP = p_fp_array[:,fIdx]
    
    # 3D contourplot (3rd dimension given by pressure value)
    fig = pyplot.figure(figsize=(16, 9))
    ax = fig.add_subplot(111, projection='3d')  
    #ax.set_proj_type('ortho')   
    ax.plot_trisurf(FPcoord[:,0], FPcoord[:,1], pFP, cmap=cm.jet, linewidth=0.1)
    ax.set_title('acoustic pressure for ' + str(curFreq) + 'Hz at field points inside domain ('+coords[zeroPlane]+'='+str(zPos)+'m)',fontsize = fs)
    ax.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
    ax.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
    ax.set_zlabel('acoustic pressure [Pa]',fontsize = fs)     
    ax.view_init(45, view) #to get top view
    pyplot.show()



