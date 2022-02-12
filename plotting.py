#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 15:59:53 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
from auxiliaryFunctions import evaluateModelDimensions
import numpy as np
from matplotlib import pyplot
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import plotinpy as pnp

# import seaborn as sns
# matplotlib.rcParams['figure.dpi'] = 200
# print("Matplotlib backend: ", pyplot.get_backend()) # possible backends: MacOSX Qt5Agg Gtk3Agg TkAgg WxAgg Agg Qt5Cairo GTK3Cairo TkCairo WxCairo Cairo
# pyplot.switch_backend('TkAgg')   
 
######## GENERAL BOUNDARY- AND FIELD-RESULTS PLOTTING ######################### 
       
def singleValueFreqPlot(freqList,p_abs,p_analytic_abs):
    
    fs = 16
    figA, (axA) = pyplot.subplots(nrows=1, figsize=(16, 9))
    axA.plot(freqList,p_abs,'b')
    if np.all(p_analytic_abs): axA.plot(freqList,p_analytic_abs,'r')
    axA.set_title('Comparison absolute surface pressure',fontsize = fs)
    axA.set_ylabel('analytic / mean numerical [Pa]',fontsize = fs)
    axA.set_xlabel('Frequency [Hz]',fontsize = fs)
    pyplot.legend(['p_numerical','p_analytic'])  
    
    
def line2DPlotFP(conf,FPcoord3D,fIdx,p_fp_array,p_analytic_array,constPlane):
    """
    Plot calculated and anaytical real, imaginary and absolute acoustic pressure for one frequency
    along a line.
    Constant coordinate direction (constPlane) will be determined.
    Only works if fieldpoints are alligned (e.g. along radial line) in 1st remaining
    coordinate direction while 2nd coordinate doesn't vary.
    """
    
    remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
      
    coords = ['x','y','z']
    constPos = (FPcoord3D[constPlane,:].min()+FPcoord3D[constPlane,:].max())/2
    curFreq = conf['freqList'][fIdx]
    
    # 2D FP values
    figName = 'Acoustic pressure for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m)'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(FPcoord[:,0],p_fp_array[:,fIdx].real,'r',FPcoord[:,0],p_fp_array[:,fIdx].imag,'b',FPcoord[:,0],np.abs(p_fp_array[:,fIdx]),'g')
    if np.all(p_analytic_array): axB.plot(FPcoord[:,0],p_analytic_array[:,fIdx].real,'ro',FPcoord[:,0],p_analytic_array[:,fIdx].imag,'bo',FPcoord[:,0],np.abs(p_analytic_array[:,fIdx]),'go')    
    axB.set_title(figName)
    axB.set_xlabel(str(coords[remainingIdx[0]])+' [m]')
    axB.set_ylabel('acoustic pressure [Pa]')
    axB.legend(['real','imag','abs'])
     
 
def triSurf3DPlotFP(curFreq,FPcoord3D,xFP,x_name,x_unit,constPlane,view):
    """
    Plot real and imaginary part of a complex physical quantity as interpolated 
    contourplot on a triangular field point mesh in interior/exterior domain for one
    given frequency. The quantity's value serves as 3rd dimension while the constant coordinate 
    direction (constPlane) will be omitted.
    """
    
    remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
    
    coords = ['x','y','z']
    constPos = (FPcoord3D[constPlane,:].min()+FPcoord3D[constPlane,:].max())/2
    
    try:
        maxPTP = max(np.ptp(FPcoord[:,1]),np.ptp(FPcoord[:,0]))
        ax1_aspect = max(np.ptp(FPcoord[:,0])/maxPTP,.2)
        ax2_aspect = max(np.ptp(FPcoord[:,1])/maxPTP,.2)
        # 3D contourplot (3rd dimension given by quantity value)
        fig = pyplot.figure(figsize=(16, 9))
        ax = fig.add_subplot(121, projection='3d') 
        ax.set_box_aspect((ax1_aspect,ax2_aspect ,.4))
        #ax.set_proj_type('ortho')   
        ax.plot_trisurf(FPcoord[:,0], FPcoord[:,1], xFP.real, cmap=cm.jet, linewidth=0.1)
        ax.set_title('Real ' + str(x_name) + ' for ' + str(curFreq) + 'Hz at field points ('+coords[constPlane]+'='+str(constPos)+'m)')
        ax.set_xlabel(coords[remainingIdx[0]]+' [m]')
        ax.set_ylabel(coords[remainingIdx[1]]+' [m]')
        ax.set_zlabel(str(x_name) + ' in ' + str(x_unit)) 
        ax.view_init(45, view) #to get top view
        ax.locator_params(axis='x',nbins=4)
        ax.locator_params(axis='y',nbins=4)
        axB = fig.add_subplot(122, projection='3d') 
        axB.set_box_aspect((ax1_aspect,ax2_aspect ,.4))
        axB.plot_trisurf(FPcoord[:,0], FPcoord[:,1], xFP.imag, cmap=cm.jet, linewidth=0.1)
        axB.set_title('Imag ' + str(x_name) + ' for ' + str(curFreq) + 'Hz at field points ('+coords[constPlane]+'='+str(constPos)+'m)')
        axB.set_xlabel(coords[remainingIdx[0]]+' [m]')
        axB.set_ylabel(coords[remainingIdx[1]]+' [m]')
        axB.set_zlabel(str(x_name) + ' in ' + str(x_unit)) 
        axB.view_init(45, view)   
        axB.locator_params(axis='x',nbins=4)
        axB.locator_params(axis='y',nbins=4)
        pyplot.subplots_adjust(hspace=0.5)
        
    
    except RuntimeError:
        print("Coudn't execute triSurf3DPlotFP!")

def quiver2DPlot(curFreq,FPcoord3D,xFP_xAbs,xFP_yAbs,xFP_zAbs,x_name,x_unit,view):
    """
    Plot a complex vectorial quantity for one
    given frequency on all 2D-planes.
    """
    
    # 2D vectorplot
    fig = pyplot.figure(figsize=(16, 4))
    ax1 = fig.add_subplot(131,aspect=1.)    
    ax1.quiver(FPcoord3D[:,0], FPcoord3D[:,1],xFP_xAbs,xFP_yAbs,color='r')
    ax1.set_xlabel('x [m]')
    ax1.set_ylabel('y [m]')
    ax1.grid(which='major', axis='both')
    ax2 = fig.add_subplot(132,aspect=1.)    
    ax2.quiver(FPcoord3D[:,0], FPcoord3D[:,2],xFP_xAbs,xFP_zAbs,color='r')
    ax2.set_xlabel('x [m]')
    ax2.set_ylabel('z [m]')
    ax2.grid(which='major', axis='both')
    ax3 = fig.add_subplot(133,aspect=1.)    
    ax3.quiver(FPcoord3D[:,1], FPcoord3D[:,2],xFP_yAbs,xFP_zAbs,color='r')
    ax3.set_xlabel('y [m]')
    ax3.set_ylabel('z [m]')
    ax3.grid(which='major', axis='both')
    #pyplot.subplots_adjust(hspace=0.5)
    fig.suptitle(str(x_name) + ' in ' + str(x_unit) + ' for ' + str(curFreq) + 'Hz at field points')
    
    
def quiver3DPlot(curFreq,FPcoord3D,xFP_xAbs,xFP_yAbs,xFP_zAbs,x_name,x_unit,view):
    """
    Plot a complex vectorial quantity for one
    given frequency in 3 dimensions.
    """
    
    # 3D vectorplot
    fig = pyplot.figure(figsize=(16, 9))
    ax = fig.add_subplot(111, projection='3d')    
    ax.quiver(FPcoord3D[:,0], FPcoord3D[:,1],FPcoord3D[:,2],xFP_xAbs,xFP_yAbs,xFP_zAbs,length=0.1, normalize=True)
    ax.set_title(str(x_name) + ' in ' + str(x_unit) + ' for ' + str(curFreq) + 'Hz at field points')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]') 
    ax.view_init(45, view) #to get top view   
    
    
######## DUCT SPECIFIC BOUNDARY- AND FIELD-RESULTS PLOTTING ################### 

def linePlotDuct(conf,evalx,idx,FPcoord,p_array,p_analytic_array,p_fp_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for all frequencies.
    Plot boundary values, and, if calculated, field point and analytical results.
    """
    
    # 2D line plot for all frequencies 
    fig,ax = pyplot.subplots( figsize=(12, 7))
    figName = 'Acoustic pressure for ' + str(conf['freqList']) + 'Hz at boundary'
    handles,labels = list(),list()
    if np.all(p_array): 
        p1a = ax.plot(evalx,p_array[idx,:].real,'r')
        p1b = ax.plot(evalx,p_array[idx,:].imag,'b')
        p1c = ax.plot(evalx,np.abs(p_array[idx,:]),'g')
        handles += [p1a[0],p1b[0],p1c[0]]
        labels += ['p_real','p_imag','p_abs']
    if np.all(p_analytic_array): 
        p2a = ax.plot(evalx,p_analytic_array.real,'ro')
        p2b = ax.plot(evalx,p_analytic_array.imag,'bo')
        p2c = ax.plot(evalx,np.abs(p_analytic_array),'go')
        handles += [p2a[0],p2b[0],p2c[0]]
        labels += ['p_ana_real','p_ana_imag','p_ana_abs']
    if np.all(p_fp_array):  
        p3a = ax.plot(FPcoord[:,0],p_fp_array.real,'rx-')
        p3b = ax.plot(FPcoord[:,0],p_fp_array.imag,'bx-')
        p3c = ax.plot(FPcoord[:,0],np.abs(p_fp_array),'gx-')
        handles += [p3a[0],p3b[0],p3c[0]]
        labels += ['p_fp_real','p_fp_imag','p_fp_abs']
    ax.set_xlabel('x [m]')
    ax.set_ylabel('acoustic pressure pa [Pa]')
    ax.legend(handles, labels, loc='best')
    ax.set_title(figName)   
    pyplot.setp(ax.lines,linewidth=0.5,markersize=3)                                   
    

    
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
    ax1.set_title('Acoustic pressure for ' + str(curFreq) + 'Hz interpolated from boundary values ...real part [Pa]',fontsize = fs)
    cntr2 = ax2.imshow(p_array[(idx,),freq].imag,
                       interpolation='lanczos',
                       cmap=cmap,
                       extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                       origin='lower', aspect='auto')
    fig.colorbar(cntr2, ax=ax2)
    ax2.set_ylabel('duct height [m]',fontsize = fs)
    ax2.set_title('... imaginary part [Pa]',fontsize = fs)
    cntr3 = ax3.imshow(np.abs(p_array[(idx,),freq]),
                       interpolation='lanczos',
                       cmap=cmap,
                       extent=[evalx.min(), evalx.max(), y_vec.min(), y_vec.max()],
                       origin='lower', aspect='auto')
    fig.colorbar(cntr3, ax=ax3)
    ax3.set_title('... absolute value [Pa]',fontsize = fs)
    ax3.set_xlabel('duct length [m]',fontsize = fs)
    ax3.set_ylabel('duct height [m]',fontsize = fs)
    pyplot.subplots_adjust(hspace=0.5)
    
    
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
        cntr3 = ax3.contourf(xx,yy,np.abs(pFP),cmap='seismic')
        fig.colorbar(cntr3, ax=ax3)
        ax3.set_title('... absolute value [Pa]',fontsize = fs)
        ax3.set_xlabel('duct length [m]',fontsize = fs)
        ax3.set_ylabel('duct height [m]',fontsize = fs)
        #[i.set_xlim(xx.min(), xx.max()) for i in [ax1,ax2,ax3]]
        #[i.set_ylim(yy.min(), yy.max()) for i in [ax1,ax2,ax3]]
        #pyplot.subplots_adjust(hspace=0.5)
        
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
        
    except ValueError:
        print("Coudn't execute contour3DPlotFPDuct!")   

######## ERROR PLOTS ##########################################################        
        
def errorFreqPlot(freqList,eps,epsRel):
    
    fs = 16
    figA, (axA,axB) = pyplot.subplots(nrows=2, figsize=(16, 9))
    axA.plot(freqList,epsRel,'rx-',linewidth=0.1)
    axA.set_title('Error 2-Norm of acoustic pressure',fontsize = fs)
    axA.set_ylabel('relative error',fontsize = fs)
    axB.plot(freqList,eps,'bx-',linewidth=0.1)
    axB.set_xlabel('Frequency [Hz]',fontsize = fs)
    axB.set_ylabel('absolute error',fontsize = fs)
    
    
    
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

######## MATRIX STRUCTURE PLOTS ###############################################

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
    
    pyplot.rcParams.update(pyplot.rcParamsDefault)        
    
######## GEOMETRY AND MESH PLOTS ##############################################
    
def contMeshPlot(contMesh,eltype,nodeNumOn,centerPteNumOn,NormOn,view,scalingFactor):
    
    a_num_nodes = contMesh['numNodes']
    a_num_elements = contMesh['numElements']
    a_nodes = contMesh['nodes']
    a_elements = contMesh['elements']
        
    fig1 = pyplot.figure(figsize=(16,9))
    ax = fig1.add_subplot(111, projection='3d')

    '''extract X, Y and Z coordinates from node coordinates and set aspect ratios'''
    X = a_nodes[:,0]
    Y = a_nodes[:,1]
    Z = a_nodes[:,2]
    
    maxPTP = max(np.ptp(X),np.ptp(Y),np.ptp(Z))
    ax1_aspect = max(np.ptp(X)/maxPTP,.2)
    ax2_aspect = max(np.ptp(Y)/maxPTP,.2)
    ax3_aspect = max(np.ptp(Z)/maxPTP,.3)
    
    ax.set_box_aspect((ax1_aspect,ax2_aspect ,ax3_aspect))

    '''plot now only the nodes'''
    ax.scatter3D(X, Y, Z, c='tab:blue', marker='o', depthshade=False, s=8)
    '''
    to label the individual nodes correctly uniformly, we have to distinguish
    between single digits and double digits. We insert a space before the single
    digits so that the labels have equal distance to the nodes.
    '''
    
    if nodeNumOn:
        for i in range(a_num_nodes):
            if i < 10:
                label=' %d' %i
            else:
                 label = '%d' %i
            '''shift the text a bit so that it fits nicely to the nodes'''
            ax.text(X[i]+0.01, Y[i]+0.01, Z[i]-0.01, label, c='tab:blue', fontdict={'weight': 'ultralight'})

    '''
    now plot all the elements. For that we connect the first node in the element
    to the second, the second to the third, etc. We also need
    to reconnect the last corner node to the first corner node. For that we extract all the respective
    indices and pass them together to the second ax.plot3D command.
    '''
    for k in a_elements:
                
        if len(k) == 6: k = k[:3] # for only connecting the outer edges of the element
        if len(k) in [8,9]: k = k[:4]
        
        ax.plot3D(X[k], Y[k], Z[k], c='tab:blue', linewidth=0.8)
        index=np.asarray([k[-1], k[0]])
        ax.plot3D(X[index], Y[index], Z[index], c='tab:blue', linewidth=0.8)
        
    for k in range(a_num_elements):
        
        if centerPteNumOn:
            a_el_centerpoints = contMesh['elcenterpoint']

            '''again distinguish between single and double digits'''
            if k<9:
                label = ' %d' % (k+1)
            else:
                label = '%d' % (k+1)
            
            ax.scatter3D(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2], c='tab:red', marker='o', depthshade=False, s=6)       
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
            a_el_normalvectors = contMesh['elnodalnvec']

            idx = a_elements[k]
            ax.quiver(X[idx], Y[idx], Z[idx],     \
                      a_el_normalvectors[:,0,k], a_el_normalvectors[:,1,k], a_el_normalvectors[:,2,k],  \
                      length=scalingFactor, color='tab:red', linewidth=0.5)
                
        # if TangOn: 
        #     a_el_tang1vectors = contMesh['elnodaltvec1']
        #     a_el_tang2vectors = contMesh['elnodaltvec2']
               
        #     idx = a_elements[k]
        #     ax.quiver(X[idx], Y[idx], Z[idx],     \
        #               a_el_tang1vectors[:,0,k], a_el_tang1vectors[:,1,k], a_el_tang1vectors[:,2,k],  \
        #               length=scalingFactor/2, color='tab:red', linewidth=0.5)
                

        #     ax.quiver(X[idx], Y[idx], Z[idx],     \
        #               a_el_tang2vectors[:,0,k], a_el_tang2vectors[:,1,k], a_el_tang2vectors[:,2,k],  \
        #               length=scalingFactor/2, color='tab:red', linewidth=0.5)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title("Continuous mesh visualization (as linear elements)")

    ax.view_init(45, view)
    
    return ax

def discMeshPlot(contMesh,discMesh,eltype,nodeNumOn,discNodeNumOn,NormOn,TangOn,view,scalingFactor):

    '''
    most parts are similar or same as for the continuous plot which is why
    only the new parts are commented.
    '''

    b_nodes = discMesh['nodes']
    font = {'weight': 'ultralight',
            'size': 8}

    ax2 = contMeshPlot(contMesh,eltype,nodeNumOn,False,False,view,scalingFactor)
    
    ax2.set_title("Discontinuous mesh visualization (as linear elements)")
    
    ax2.scatter3D(b_nodes[:,0],b_nodes[:,1], b_nodes[:,2], c='k', marker='o', depthshade=False, s=4)
    
    for k in range(discMesh['numNodes']):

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
            b_nodalnvec = discMesh['nodalnvec']
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_nodalnvec[k,0], b_nodalnvec[k,1], b_nodalnvec[k,2],       \
                       length=scalingFactor/2, color='k', linewidth=0.5)
                
        if TangOn:
            b_nodaltvec1 = discMesh['nodaltvec1']
            b_nodaltvec2 = discMesh['nodaltvec2']
            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_nodaltvec1[k,0], b_nodaltvec1[k,1], b_nodaltvec1[k,2],       \
                       length=scalingFactor/4, color='k', linewidth=0.5)

            ax2.quiver(b_nodes[k,0], b_nodes[k,1], b_nodes[k,2],            \
                       b_nodaltvec2[k,0], b_nodaltvec2[k,1], b_nodaltvec2[k,2],       \
                       length=scalingFactor/4, color='k', linewidth=0.5)

def coord2DPlot(FPcoord3D,constPlane):
    """
    Plot coordinates of 2D field point grid. 3rd constant direction (constPlane) 
    will be excluded from plotting.
    """

    remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T

    coords = ['x','y','z']
    
    # 2D FP coord
    figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axA.plot(np.round(FPcoord[:,0],8),np.round(FPcoord[:,1],8),'rx')
    axA.set_title('Point visualization 2D')
    axA.grid(which='major', axis='both')
    axA.set_xlabel(coords[remainingIdx[0]]+' [m]')
    axA.set_ylabel(coords[remainingIdx[1]]+' [m]')
     
    
def coord3DPlot(FPcoord3D):
    """
    Plot coordinates of 3D field points.
    """

    fig = pyplot.figure(figsize=(16, 9))
    axA = fig.add_subplot(111, projection='3d')
    axA.scatter3D(np.round(FPcoord3D[:,0],8),np.round(FPcoord3D[:,1],8),np.round(FPcoord3D[:,2],8),c='r',marker='x',depthshade=False)
    axA.set_title('Point visualization 3D')
    axA.grid(which='major', axis='both')
    axA.set_xlabel('x [m]')
    axA.set_ylabel('y [m]')
    axA.set_zlabel('z [m]')
    axA.view_init(45, -45)
    
    

def coordsComp2DPlot(cpCoord,GPcoord):
    
    pyplot.scatter(cpCoord[0],cpCoord[1],c='r', marker='x',s=30)
    pyplot.scatter(GPcoord[:,0,0],GPcoord[:,0,1], c='b', marker='o',s=15)
    pyplot.xlabel('x [m]')
    pyplot.ylabel('y [m]')
    pyplot.title("Geometrical 2D Gauss and collocation point coordinates")
    pyplot.legend(['CP','GPs'])
    
    
def coordsComp3DPlot(cpCoord,GPcoord):
    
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
    

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################
    
def multiFreq1DAbsPlot(freqList,FPcoord1D,coord1D,coord_name,coord_unit,x_array,x_analytic_array,x_fp_array,x_name,x_unit):
    """
    General routine to plot absolute value of a complex physical quantity 
    along a given direction for a all available frequencies.
    Plot boundary solution values, and, if calculated, field point and analytical results.
    Remark: If only certain entries of the solution arrays wrt coordinates or 
    frequencies should be plotted (like in the interior duct case)
    the input arrays need to be adapted when calling the plotting function.
    """
    
    # 2D line plot for all frequencies 
    fig,ax = pyplot.subplots( figsize=(9, 9))
    figName = 'Absolute ' + str(x_name) + ' for ' + str(freqList) + 'Hz'
    handles,labels = list(),list()
    if np.all(x_array): # if numerical solution available
        p1 = ax.plot(coord1D,np.abs(x_array),'r*')
        handles += [p1[0]]
        labels += ['num_abs']
    if np.all(x_analytic_array): # if analytical solution available
        p2 = ax.plot(coord1D,np.abs(x_analytic_array),'b+')
        handles += [p2[0]]
        labels += ['ana_abs']
    if np.all(x_fp_array):  # if field point solution available
        p3 = ax.plot(FPcoord1D,np.abs(x_fp_array),'gx')
        handles += [p3[0]]
        labels += ['fp_abs']
    ax.set_xlabel(str(coord_name) + ' in ' + str(coord_unit))
    ax.set_ylabel('Magnitude of ' + str(x_name) + ' in ' + str(x_unit))
    ax.legend(handles, labels, loc='best')
    ax.set_title(figName)   
    #pyplot.setp(ax.lines,linewidth=0.5,markersize=3) 
    pyplot.grid()                                  
    
    
    
def multiFreq1DPlot(freqList,FPcoord1D,coord1D,coord_name,coord_unit,x_array,x_analytic_array,x_fp_array,x_name,x_unit):
    """
    General routine to plot real, imaginary and absolute value of a physical quantity 
    along a given direction for all available frequencies.
    Plot boundary solution values, and, if calculated, field point and analytical results.
    Remark: iI only certain entries of the solution arrays wrt coordinates or 
    frequencies should be plotted (like in the interior duct case)
    the input arrays need to be adapted when calling the plotting function.
    """
    
    # 2D line plot for all frequencies 
    fig,ax = pyplot.subplots( figsize=(12, 7))
    figName = str(x_name) + ' for ' + str(freqList) + 'Hz'
    handles,labels = list(),list()
    if np.all(x_array): 
        p1a = ax.plot(coord1D,x_array.real,'r*')
        p1b = ax.plot(coord1D,x_array.imag,'b*')
        p1c = ax.plot(coord1D,np.abs(x_array),'g*')
        handles += [p1a[0],p1b[0],p1c[0]]
        labels += ['num_real','num_imag','num_abs']
    if np.all(x_analytic_array): 
        p2a = ax.plot(coord1D,x_analytic_array.real,'r+')
        p2b = ax.plot(coord1D,x_analytic_array.imag,'b+')
        p2c = ax.plot(coord1D,np.abs(x_analytic_array),'g+')
        handles += [p2a[0],p2b[0],p2c[0]]
        labels += ['ana_real','ana_imag','ana_abs']
    if np.all(x_fp_array):  
        p3a = ax.plot(FPcoord1D,x_fp_array.real,'rx')
        p3b = ax.plot(FPcoord1D,x_fp_array.imag,'bx')
        p3c = ax.plot(FPcoord1D,np.abs(x_fp_array),'gx')
        handles += [p3a[0],p3b[0],p3c[0]]
        labels += ['fp_real','fp_imag','fp_abs']
    ax.set_xlabel(str(coord_name) + ' in ' + str(coord_unit))
    ax.set_ylabel(str(x_name) + ' in ' + str(x_unit))
    ax.legend(handles, labels, loc='best')
    ax.set_title(figName)   
    #pyplot.setp(ax.lines,linewidth=0.5,markersize=3)                                   
    pyplot.grid()
    


from matplotlib.backends.backend_pdf import PdfPages

def multipage(filename, figs=None, dpi=200):
    pp = PdfPages("./out/"+filename)
    if figs is None:
        figs = [pyplot.figure(n) for n in pyplot.get_fignums()]
    for fig in figs:
        fig.savefig(pp, format='pdf')
    pp.close()
                