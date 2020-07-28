#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 15:59:53 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
from configurationFunctions import evaluateModelDimensions
import numpy as np
from matplotlib import pyplot
from matplotlib import cm
#import seaborn as sns

def linePlot(conf,evalx,idx,p_array,p_analytic_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for all considered frequencies.
    Plot boundary values, and, if calculated, analytical results.
    """
    
    # 2D line plot for all frequencies 
    figName = 'Acoustic pressure for ' + str(conf['freqList']) + 'Hz at boundary'
    pyplot.plot(evalx,p_array[idx,:].real,'r',evalx,p_array[idx,:].imag,'b',evalx,np.absolute(p_array[idx,:]),'g')
    if np.all(p_analytic_array): pyplot.plot(evalx,p_analytic_array.real,'ro',evalx,p_analytic_array.imag,'bo',evalx,np.absolute(p_analytic_array),'go')
    pyplot.xlabel('duct length x [m]')
    pyplot.ylabel('acoustic pressure pa [Pa]')
    pyplot.title(figName)                                               
    pyplot.show()

    
def contourPlot(conf,freq,evalx,idx,y_vec,p_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for one frequency.
    Plot boundary values as contourplot inside domain by interpolating in y direction
    """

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
    
def gridPlotFP(conf,freq,p_fp_array,discCoord):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for one frequency.
    Plot fieldpoint values as contourplot in interior/exterior domain
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    zPos = (zMinMax[0]+zMinMax[1])/2
    curFreq = conf['freqList'][freq]
    fs = 16
    
    # reshape into meshgrid format
    xx = conf['FPcoord'][:,0].reshape(len(np.unique(conf['FPcoord'][:,0])),-1)
    yy = conf['FPcoord'][:,1].reshape(len(np.unique(conf['FPcoord'][:,0])),-1)
    pFP = p_fp_array[:,freq].reshape(len(np.unique(conf['FPcoord'][:,0])),-1)
    
    # FP coord an values
    figA, (axA, axB) = pyplot.subplots(nrows=2, figsize=(16, 9))
    axA.plot(conf['FPcoord'][:,0],conf['FPcoord'][:,1],'x')
    axA.set_title('field point coordinates (z='+str(zPos)+'m)',fontsize = fs)
    axA.set_xlabel('duct length [m]',fontsize = fs)
    axA.set_ylabel('duct height [m]',fontsize = fs)
    axA.grid(which='major', axis='both')
    axB.plot(conf['FPcoord'][:,0],p_fp_array[:,freq].real,'xr')
    axB.plot(conf['FPcoord'][:,0],p_fp_array[:,freq].imag,'xb')    
    axB.set_title('acoustic pressure for ' + str(curFreq) + 'Hz at field points inside domain (z='+str(zPos)+'m)',fontsize = fs)
    axB.set_xlabel('duct length [m]',fontsize = fs)
    axB.set_ylabel('acoustic pressure [Pa]',fontsize = fs)
    axB.legend(['real(pa)', 'imag(pa)'])
    [i.set_xlim(xMinMax[0],xMinMax[1])for i in [axA,axB]]
    axA.set_ylim(yMinMax[0],yMinMax[1])
    axB.set_ylim(np.min((p_fp_array[:,freq].real.min(),p_fp_array[:,freq].imag.min())), np.max((p_fp_array[:,freq].real.max(),p_fp_array[:,freq].imag.max())))
    pyplot.subplots_adjust(hspace=0.5)
    pyplot.show()
    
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
    [i.set_xlim(xx.min(), xx.max()) for i in [ax1,ax2,ax3]]
    [i.set_ylim(yy.min(), yy.max()) for i in [ax1,ax2,ax3]]
    pyplot.subplots_adjust(hspace=0.5)
    pyplot.show()
    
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



