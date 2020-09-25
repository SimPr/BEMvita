#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 15:59:53 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
from configurationFunctions import evaluateModelDimensions
import numpy as np
from matplotlib import pyplot
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
#import seaborn as sns

#matplotlib.rcParams['figure.dpi'] = 200

def contMeshPlot(contMesh,eltype,nodeNumOn,centerPteNumOn,NormOn,TangOn,view,scalingFactor):
    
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
            # if a_el_normalvectors[k,0] == 1:
            #     ax.text(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2]+0.02,       \
            #             label, c='tab:red', fontdict={'weight': 'ultralight'})
            # elif a_el_normalvectors[k,1] == -1:
            #     ax.text(a_el_centerpoints[k,0]-0.02, a_el_centerpoints[k,1]+0.03, a_el_centerpoints[k,2]-0.02,       \
            #             label, c='tab:red', fontdict={'weight': 'ultralight'})
    
            # elif a_el_normalvectors[k,2] == 1:
            #     ax.text(a_el_centerpoints[k,0], a_el_centerpoints[k,1], a_el_centerpoints[k,2]-0.02,       \
            #             label, c='tab:red', fontdict={'weight': 'ultralight'})
            # else:
            ax.text(a_el_centerpoints[k,0]+0.01, a_el_centerpoints[k,1]+0.01, a_el_centerpoints[k,2]-0.01,       \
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

    # '''
    # Set the corresponding limits of the individual axes. Highly problem specific as
    # the percentages have a great influence on the appearance if the proportions of the
    # axes change.
    # '''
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
    
    # ax.set_xticks((0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0))
    # ax.set_yticks((0, 0.1, 0.2))
    # ax.set_zticks((0, 0.1, 0.2))

    # '''
    # This would normally set the direction and length of the axis ticks. unfortunately
    # this does not yet work for 3D plots in matplotlib, maybe in the next patch.
    # '''
    # ax.tick_params(axis="x", direction="out", length=6)
    # ax.tick_params(axis="y", direction="out", length=6)
    # ax.tick_params(axis="z", direction="out", length=6)

    # '''
    # This line is necessary, since matplotlib does not allow equal scaling of the
    # axes. So we have to manually set the scaling of the axes. Also highly problem
    # deüendent. Very difficult to tune in combination with view() and subplots_adjust()'''
    # ax.get_proj = lambda: np.dot(Axes3D.get_proj(ax), np.diag([1.2, 0.15, 0.5, 1]))

    # '''Leaves space between axis and graph'''
    ax.use_sticky_edges = False

    # '''Remove gray background'''
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    # '''Remove gray leftover edge lines'''
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')
    # '''Remove default background grid'''
    # ax.grid(False)
    # '''
    # Adjust the viewing angle onto graph. Very difficult to tune with get_proj,
    # subplots_adjust and the shift of the labels.
    # '''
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


            # if b_nodalnvec[k,0] == 1:
            #     ax2.text(b_nodes[k,0]+0.06, b_nodes[k,1], b_nodes[k,2]-0.015,       \
            #              label, c='k', fontdict=font)
            # elif b_nodalnvec[k,0] == -1:
            #     ax2.text(b_nodes[k,0]-0.12, b_nodes[k,1], b_nodes[k,2],       \
            #              label, c='k', fontdict=font)

            # elif b_nodalnvec[k,1] == 1:
            #     ax2.text(b_nodes[k,0]-0.04, b_nodes[k,1]+0.07, b_nodes[k,2]-0.02,       \
            #              label, c='k', fontdict=font)
            # elif b_nodalnvec[k,1] == -1:
            #     ax2.text(b_nodes[k,0], b_nodes[k,1]-0.04, b_nodes[k,2]-0.01,       \
            #              label, c='k', fontdict=font)

            # elif b_nodalnvec[k,2] == 1:
            #     ax2.text(b_nodes[k,0]-0.04, b_nodes[k,1], b_nodes[k,2]+0.06,       \
            #              label, c='k', fontdict=font)
            # elif b_nodalnvec[k,2] == -1:
            #     ax2.text(b_nodes[k,0]-0.01, b_nodes[k,1], b_nodes[k,2]-0.075,       \
            #              label, c='k', fontdict=font)
            # #special corner node case. Problem dependend, but not necessary
            # elif k==216 or k==218 or k==219:
            #     ax2.text(b_nodes[k,0], b_nodes[k,1]-0.04, b_nodes[k,2]-0.015,       \
            #              label, c='k', fontdict=font)
            #else:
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

       
    

def linePlotDuct(conf,evalx,idx,FPcoord,p_array,p_analytic_array,p_fp_array):
    """
    Plot real, imaginary and absolute acoustic pressure along x direction for all considered frequencies.
    Plot boundary values, and, if calculated, field point and analytical results.
    """
    
    # 2D line plot for all frequencies 
    pyplot.figure()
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

    constPos = (FPcoord3D[:,constPlane].min()+FPcoord3D[:,constPlane].max())/2
    coords = ['x','y','z']
    fs = 16
    
    # 2D FP coord
    figA, (axA) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axA.plot(FPcoord[:,0],FPcoord[:,1],'rx')
    axA.set_title('field point coordinates ('+coords[constPlane]+'='+str(constPos)+'m)',fontsize = fs)
    axA.grid(which='major', axis='both')
    axA.set_xlabel(coords[remainingIdx[0]]+' coordinate [m]',fontsize = fs)
    axA.set_ylabel(coords[remainingIdx[1]]+' coordinate [m]',fontsize = fs)
    pyplot.show()    

def valuePlotFP(conf,FPcoord3D,fIdx,p_fp_array,p_analytic_array,constPlane):
    """
    Plot calculated and anaytical real, imaginary and absolute acoustic pressure for one frequency.
    3rd constant direction (constPlane) will be determined.
    Only works if fieldpoints are alligned (e.g. along radial line).
    """
    
    remainingIdx = np.where(np.array([0,1,2]) != constPlane)[0]
    FPcoord = np.concatenate(([FPcoord3D[remainingIdx[0],:]],[FPcoord3D[remainingIdx[1],:]]), axis=0).T
      
    coords = ['x','y','z']
    constPos = (FPcoord3D[:,constPlane].min()+FPcoord3D[:,constPlane].max())/2
    curFreq = conf['freqList'][fIdx]
    fs = 16
    
    # 2D FP values
    figName = 'acoustic pressure for ' + str(curFreq) + 'Hz at fieldpoints ('+coords[constPlane]+'='+str(constPos)+'m)'
    figB, (axB) = pyplot.subplots(nrows=1, figsize=(9, 9))
    axB.plot(FPcoord[:,0],p_fp_array[:,fIdx].real,'r',FPcoord[:,0],p_fp_array[:,fIdx].imag,'b',FPcoord[:,0],np.abs(p_fp_array[:,fIdx]),'g')
    if np.all(p_analytic_array): axB.plot(FPcoord[:,0],p_analytic_array[:,fIdx].real,'ro',FPcoord[:,0],p_analytic_array[:,fIdx].imag,'bo',FPcoord[:,0],np.abs(p_analytic_array[:,fIdx]),'go')    
    axB.set_title(figName,fontsize = fs)
    axB.set_xlabel('x coordinate [m]',fontsize = fs)
    axB.set_ylabel('acoustic pressure [Pa]',fontsize = fs)
    axB.legend(['real','imag','abs'])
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
    constPos = (FPcoord3D[:,constPlane].min()+FPcoord3D[:,constPlane].max())/2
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

    ax2 = contMeshPlotDuct(contMesh,eltype,nodeNumOn,False,False,False,scalingFactor)
    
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

       

