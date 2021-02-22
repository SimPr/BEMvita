#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def evaluateModelDimensions(discCoord):
    
    bounds = [[discCoord[:,i].min(),discCoord[:,i].max()] for i in range(3)]
    xMinMax,yMinMax,zMinMax = [*bounds]

    return xMinMax,yMinMax,zMinMax

def getCartesianBoundaryIndices(locationVeloBC,locationAdmBC,discCoord):
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    BCindices = {
        'xMin': np.where(np.absolute(discCoord[:,0]- xMinMax[0])<10**(-8))[0], # node indices front side
        'xMax':  np.where(np.absolute(discCoord[:,0]- xMinMax[1])<10**(-8))[0], # node indices end side
        'yMint': np.where(np.absolute(discCoord[:,1]- yMinMax[0])<10**(-8))[0], # node indices left side
        'yMax': np.where(np.absolute(discCoord[:,1]- yMinMax[1])<10**(-8))[0], # node indices right side
        'zMin': np.where(np.absolute(discCoord[:,2]- zMinMax[0])<10**(-8))[0], # node indices bottom side
        'zMax': np.where(np.absolute(discCoord[:,2]- zMinMax[1])<10**(-8))[0], # node indices top side
        'all': np.arange(len(discCoord)), # all node indices
        'none': np.arange(0) # no node indices (empty array)
    }
    
    veloIdx = BCindices.get(locationVeloBC, 'Not supported boundary surface for structural velocity')
    admIdx = BCindices.get(locationAdmBC, 'Not supported boundary surface for admittance')
    
    return veloIdx,admIdx

def getTaggedBoundaryIndices(tagNameVeloBC,tagNameAdmBC,discMesh):
    
    tagVeloBC = discMesh['groupTags'][tagNameVeloBC][0]
    tagAdmBC = discMesh['groupTags'][tagNameAdmBC][0]
    
    veloIdx = np.argwhere(discMesh['nodeTags'] == tagVeloBC)[:,0]
    admIdx = np.argwhere(discMesh['nodeTags'] == tagAdmBC)[:,0]
    
    return veloIdx,admIdx


def getUnique1DIndices (coordDir,evaluationSurf,discCoord):
    
    
    IdxOnSurf,__ = getCartesianBoundaryIndices(evaluationSurf,'',discCoord)    
    evalCoord,tmpIdx = np.unique(np.round(discCoord[IdxOnSurf,coordDir],6),return_index=True)
    evalIdx = IdxOnSurf[tmpIdx]
    numPts = len(evalCoord)

    return evalCoord,evalIdx,numPts


def createCartesianFieldPointGrid(conf,discCoord):
    """
    generate x,y grid of fieldpoints to analyze domain solution
    z coordinate chosen at midpoint in z direction
    resolution according to an minimum of 6 elements per wavelength
    if this results in less than 2 field points per direction, resolution will be doubled
    exterior domains will be 8 times the system dimensions
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)

    # number of FPs per wavelength
    minDis = .025 # tbd: implement near singularity treatment to allow integration closer to boundary
    lambdaMin = 343./conf['freqList'].max() # tbd: use correct c accord to material 
    spacingFP = lambdaMin/6  # spacing of field points
    
    # get model dim in x,y direction
    xRange = xMinMax[1]-xMinMax[0]
    yRange = yMinMax[1]-yMinMax[0]
    
    if conf['IntExt'] == 1: # generate grid of FPs in interior domain       
        
        factor = (1, 4)[spacingFP > 0.5*(xRange-2*minDis)] # if-else statement to avoid less than 2 FPs per dir
        xFP = np.arange(xMinMax[0]+.025, xMinMax[1]-.025, spacingFP/factor)
        factor = (1, 4)[spacingFP > 0.5*(yRange-2*minDis)]
        yFP = np.arange(yMinMax[0]+.025, yMinMax[1]-.025, spacingFP/factor)
        
    else: # generate grid of FPs in exterior domain 
        
        xMP = (xMinMax[0]+xMinMax[1])/2 # center domain in model midpoint
        xRange = xRange*4 # set ext domain size to 8x model dim
        yMP = (yMinMax[0]+yMinMax[1])/2
        yRange = yRange*4
        xFP = np.arange(xMP-xRange, xMP+xRange, spacingFP)
        yFP = np.arange(yMP-yRange, yMP+yRange, spacingFP)      
    
    # combine x,y spacing as grid and store coord
    xx, yy = np.meshgrid(xFP, yFP, sparse=False)
    numFP = xx.shape[0]*xx.shape[1]
    FPcoord = np.zeros((numFP,3),dtype=float)
    FPcoord[:,0] = xx.T.reshape(numFP,)
    FPcoord[:,1] = yy.T.reshape(numFP,)
    FPcoord[:,2] = (zMinMax[0]+zMinMax[1])/2 
        
    return numFP, FPcoord


def createCartesianFieldPointLine(coordValues,coord,discCoord):
    
    numFP = len(coordValues)
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    # get middle values of model dimensions
    remainingIdx = np.where(np.array([0,1,2]) != coord)[0]
    midPoints = np.array([(xMinMax[1]+xMinMax[0])/2,(yMinMax[1]+yMinMax[0])/2,(zMinMax[1]+zMinMax[0])/2])
      
    FPcoord = np.zeros((numFP,3),dtype=float)
    FPcoord[:,coord] = coordValues 
    FPcoord[:,remainingIdx[0]] = midPoints[remainingIdx[0]]
    FPcoord[:,remainingIdx[1]] = midPoints[remainingIdx[1]]

    return numFP, FPcoord


def samplePolarCoords(R,Rmax,numRadialPts,numTangentialPts,intExt):
    
    # calculate angle spacing inside the sphere
    dtheta = 360./numTangentialPts				
    theta = np.arange(0.,360.,dtheta)
    theta = theta*np.pi/180.	
    
    if intExt == 1: # generate grid of FPs in interior domain
        dRadius = R/numRadialPts
        radii = np.arange(R,0.,-dRadius)
    else:
        dRadius = (Rmax-R)/numRadialPts
        radii = np.arange(R,Rmax,dRadius)
        
    numPts = numRadialPts*numTangentialPts
        
    return theta,radii,numPts


def createSphericalFieldPointLine(R,Rmax,numRadialPts,numTangentialPts,zeroPlane,intExt):
    
    theta,radii,numFP = samplePolarCoords(R,Rmax,numRadialPts,numTangentialPts,intExt)
    	
    FPcoord = np.zeros((3,numFP),dtype=float)
    FPcoord[zeroPlane,:] = 0  
    remainingIdx = np.where(np.array([0,1,2]) != zeroPlane)[0]
    
    # calculating coordinates of field points
    for i in range(numTangentialPts):
        FPcoord[remainingIdx[0],i*numRadialPts:(i+1)*numRadialPts] = radii*np.cos(theta[i])
        FPcoord[remainingIdx[1],i*numRadialPts:(i+1)*numRadialPts] = radii*np.sin(theta[i])

    return numFP,FPcoord.T