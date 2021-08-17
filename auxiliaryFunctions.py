#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

##### ELEMENT TYPE  ###########################################################

def getElementType(elementShape,numPhysNodes):
    """
    Determines the equivalent element type of the discontinous physical mesh (for use in 
    vtkExport), according to its shape and number of physical nodes per element, 
    following the meshio naming convention (https://github.com/nschloe/meshio/blob/master/meshio/_common.py)
    
    [in]   elementShape         Element shape of continous geometry
    [in]   numPhysNodes         Number of discontinous nodes, i.e. collocation points per element
    
    [out]  equivElementType     Equivalent element type of discontinous mesh
    """
    
    if (elementShape,numPhysNodes) == ('quadrilateral',1): equivElementType = 'vertex'
    elif (elementShape,numPhysNodes) == ('quadrilateral',4): equivElementType = 'quad'
    elif (elementShape,numPhysNodes) == ('quadrilateral',8): equivElementType = 'quad8'
    elif (elementShape,numPhysNodes) == ('quadrilateral',9): equivElementType = 'quad9'
    elif (elementShape,numPhysNodes) == ('triangular',1): equivElementType = 'vertex'
    elif (elementShape,numPhysNodes) == ('triangular',3): equivElementType = 'triangle'
    elif (elementShape,numPhysNodes) == ('triangular',6): equivElementType = 'triangle6'   
    
    return equivElementType

##### INDICES FOR BOUNDARY CONDITIONS #########################################

def transformationCoordinates(conf,discCoord):
    """
    If a transformation is applied this function compute the original coordinates
    of the model from the transformed coordinates

    [in]   discCoord                TRANSFORMED space coordinates of discontinous physical nodes
    
    [out]  discCoord_real           Real space coordinates of discontinous physical nodes (without any transformation)  

    """
    discCoord_real = np.zeros((len(discCoord),3),dtype=float)
    
    # get the applied transformation matrix    
    transformation_matrix = conf['transformation_matrix']
    transformation_matrix_inv = np.linalg.inv(transformation_matrix) 
 
    # compute the real discontinuous coordinates i.e. the ones without any transformation
    for i in range(len(discCoord)):
        discCoord_real[i,:] = np.matmul(transformation_matrix_inv,discCoord[i,:]) 
        
    return discCoord_real

def evaluateModelDimensions(discCoord):
    """
    Evaluates the three dimensional model dimensions in x, y and z coordinate
    direction according to its physical mesh.
    
    [in]   discCoord                Real space coordinates of discontinous physical nodes
    
    [out]  xMinMax,yMinMax,zMinMax  List of minimum and maximum physical node positions in x,y,z direction                                 
    """
       
    bounds = [[discCoord[:,i].min(),discCoord[:,i].max()] for i in range(3)]
    xMinMax,yMinMax,zMinMax = [*bounds]
    
    return xMinMax,yMinMax,zMinMax

def getCartesianBoundaryIndices(conf,locationVeloBC,locationAdmBC,discCoord):
    """
    Determines the indices of the discontinous nodes, which are positioned at a certain
    model boundary (for later application of Robin/Neumann boundary condition).
    
    [in]   locationVeloBC   Location for velocity boundary condition (w.r.t cartesian coordinate values) 
    [in]   locationAdmBC    Location for admittance boundary condition (w.r.t cartesian coordinate values)
    [in]   discCoord        Real space coordinates of discontinous physical nodes
    
    [out]  veloIdx          Discontinous node indices for velocity boundary condition
    [out]  admIdx           Discontinous node indices for admittance boundary condition               
    """
    
    # if a rotation is applied compute the real discontinuous coordinates
    if conf['rotation_model'] == True:
        discCoord = transformationCoordinates(conf,discCoord)
    
    # evaluate of the characteristics of the model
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
    """
    Determines the indices of the discontinous nodes which belong to a tagged group of elements
    forming a model boundary (for later application of Robin/Neumann boundary condition).
    Note: The element groups and tags need to be created in the geometrical mesh generation process, 
    e.g. in gmsh.
    
    [in]   tagNameVeloBC   Tag of boundary element group for velocity boundary condition
    [in]   tagNameAdmBC    Tag of boundary element group for admittance boundary condition
    [in]   discMesh        Dictionary containing the discontinous physical mesh properties
    
    [out]  veloIdx         Discontinous node indices for velocity boundary condition
    [out]  admIdx          Discontinous node indices for admittance boundary condition               
    """
    
    tagVeloBC = discMesh['groupTags'][tagNameVeloBC][0]
    tagAdmBC = discMesh['groupTags'][tagNameAdmBC][0]
    
    veloIdx = np.argwhere(discMesh['nodeTags'] == tagVeloBC)[:,0]
    admIdx = np.argwhere(discMesh['nodeTags'] == tagAdmBC)[:,0]
    
    return veloIdx,admIdx

def getUnique1DIndices(conf,coordDir,evaluationSurf,discCoord):
    """
    Finds the discontinous nodes, positioned on a certain model surface,
    which have unique coordinates in a certain 1D direction.
    Note: Only tested for duct problem.
    
    [in]   coordDir         1D direction, in which nodes shall be unique
    [in]   evaluationSurf   Surface on which nodes are positioned
    [in]   discCoord        Real space coordinates of discontinous physical nodes
    
    [out]  evalCoord        Unique 1D node coordinates
    [out]  evalIdx          Indicies of the unique discontinous nodes      
    [out]  numPts           Number of unique nodes
    """
    
    
    IdxOnSurf,__ = getCartesianBoundaryIndices(conf,evaluationSurf,'',discCoord)    
    evalCoord,tmpIdx = np.unique(np.round(discCoord[IdxOnSurf,coordDir],6),return_index=True)
    evalIdx = IdxOnSurf[tmpIdx]
    numPts = len(evalCoord)

    return evalCoord,evalIdx,numPts

def getIndicesWG(conf,discCoord):
    """
    Finds the discontinuous nodes of the upper surface of the waveguide (application for the metamaterial).
    Only adapted for simple geometry like a duct. The tested model is from the DTU team.
    To be adapted aas needed.
    The dimensions of the metamaterial are available here: http://dx.doi.org/10.1142/S0218396X17500060

    [in]   discCoord        Real space coordinates of discontinous physical nodes]
    
    [out]  discCoordWG      Real space coordinates from a specific characteristic (here for the waveguide)

    """
    # if a rotation is applied compute the real discontinuous coordinates
    if conf['rotation_model'] == True:
        discCoord = transformationCoordinates(conf,discCoord)    
    
    # number of physical nodes per element
    numPhysNodes = conf['numPhysNodes']
    
    # choose only the indices of the NODES where the z-coordinates of the waveguide fulfill a certain condition
    indices = np.where(discCoord[:,2]>=-10**(-8)) # get the upper surface of the MM
    
    # save the indices of the elements where the nodes respect the condition described above
    size = len(indices[0])
    number_element = np.floor(size/numPhysNodes).astype(int)
    elements = np.zeros((number_element, numPhysNodes),dtype=float)
    
    for i in range(number_element): # renumbering of the elements                                                                 
        elements[i,:] = range(numPhysNodes*i,numPhysNodes*(i+1))
        
    # get the wanted coordinates
    discCoord_plane = discCoord[indices]
    
    return indices,elements,discCoord_plane

##### GRID/LINE FOR POST-PROCESSING ###########################################

def createCartesianFieldPointGrid(conf,discCoord):
    """
    Generates a cartesian 2D grid of fieldpoints to analyze the interior or exterior domain solution 
    in x and y coordinate direction. The z coordinate will be set constant as the mid value
    between the minimum and maximum of the model's z dimensions. The grid resolution is set 
    according to an minimum of 6 elements per wavelength. If this results in less than 2 
    fieldpoints per direction, the resolution will be doubled. For exterior problems the grid
    domain will be spanned over 8 times the model's x/y dimensions.
    Note: Only tested for duct problem.
    
    [in]   conf             Dictionary including all model configuration parameters
    [in]   discCoord        Real space coordinates of discontinous physical nodes
    
    [out]  numFP            Number of fieldpoints in cartesian 2D grid
    [out]  FPcoord          3D real space coordinates of fieldpoints in cartesian 2D grid
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)

    # number of FPs per wavelength
    minDis = .025 # tbd: implement near singularity treatment to allow integration closer to boundary
    lambdaMin = 343./conf['freqList'].max() # tbd: use correct c accord to material 
    spacingFP = lambdaMin/6  # spacing of field points
    
    # get model dim in x,y direction
    xRange = xMinMax[1]-xMinMax[0]
    yRange = yMinMax[1]-yMinMax[0]
    
    if conf['intExt'] == 1: # generate grid of FPs in interior domain       
        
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

def createCartesianFieldPointLine(conf,coordValues,coord,discCoord):
    """
    Generates a cartesian line of fieldpoints to analyze the interior solution. 
    While the coordinates in one model dimension are prescribed, the remaining 
    coordinates will be set constant as the mid value between the minimum and maximum.
    Note: Only tested for duct problem.
    
    [in]   conf             Dictionary including all model configuration parameters
    [in]   coordValues      Prescribed 1D real space coordinate values
    [in]   coord            Coordinate direction which is prescribed
    [in]   discCoord        Real space coordinates of discontinous physical nodes
    
    [out]  numFP            Number of fieldpoints on line
    [out]  FPcoord          3D real space coordinates of fieldpoints on line
    """    
    numFP = len(coordValues)
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(discCoord)
    
    # get middle values of model dimensions
    remainingIdx = np.where(np.array([0,1,2]) != coord)[0]
    midPoints = np.array([(xMinMax[1]+xMinMax[0])/2,(yMinMax[1]+yMinMax[0])/2,(zMinMax[1]+zMinMax[0])/2])
      
    FPcoord = np.zeros((numFP,3),dtype=float)
    FPcoord[:,coord] = coordValues 
    FPcoord[:,remainingIdx[0]] = midPoints[remainingIdx[0]]
    FPcoord[:,remainingIdx[1]] = midPoints[remainingIdx[1]]
    
    if conf['intExt'] == -1:
        minMaxArray = [xMinMax,yMinMax,zMinMax]
        coordMin = minMaxArray[coord][0]
        FPcoord[:,coord] = coordMin-(FPcoord[:,coord]-coordMin)
        
    return numFP, FPcoord

def pointsSurfaceSphere(conf,discMesh):
    """
    Generates the points all over the surface of the sphere
    
    [in]   discMesh     Dictionary containing the discontinuous mesh properties
    
    [out]  theta        Angles of the surface points
    [out]  r            Distance of the points from the center (should be the same. The values depend on the geometrical discretization of the sphere) 
    
    """
    
    # get the global coordinates of the surface nodes
    nodes = discMesh['nodes']
    
    # compute the radius of each surface node
    r = np.sqrt(nodes[:,0]**2+nodes[:,1]**2+nodes[:,2]**2)
    
    # compute corresponding theta angle
    theta = np.arccos(nodes[:,2]/r)
    
    # give the 'ideal' radius
    r = conf['radius']
    
    return theta,r

def transformationCartesianToSpherical(FPcoord):
    """
    Transform the points written in the global coordinate system into the 
    spherical coordinate systems (r, theta, phi)
    
    [in]   FPcoord      Field point coordinates writen in the global coordinate system (x/y/z)
    
    [out]  theta        Angles of the surface points
    [out]  r            Distance of the points from the center (should be the same. The values depend on the geometrical discretization of the sphere) 
    [out]  numPts       Number of points
    """
    
    # compute the radius of each surface node
    r = np.sqrt(FPcoord[:,0]**2+FPcoord[:,1]**2+FPcoord[:,2]**2)
    
    # compute corresponding theta angle
    theta = np.arccos(FPcoord[:,2]/r)
    
    # number of points
    numPts = len(FPcoord)

    return theta, r, numPts  

def samplePolarCoords(conf,buffer,plotVelocity):
    """
    Generates a polar 2D grid of points to analytically/numerically analyze 
    the interior or exterior domain solution. The grid will be sampled according
    to the required number of points in radial and tangential direction. For exterior
    problems a maximum radius to span the field point domain must be given.
    If the number of tangential points is set to 1, the 2D grid collapses to a
    1D line of points.
    Remark : the PHYSICS convention is used here. See : https://en.wikipedia.org/wiki/Spherical_coordinate_system
    Note: Only tested for sphere problem.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   buffer       Minimum distance between model boundary and nearest fieldpoint
    [in]   plotVelocity Boolean in order to choose if the (viscous) velocity has to be plotted
    
    [out]  phi          First angular coordinates of the evaluation points 
    [out]  theta        Second angular coordinates of the evaluation points
    [out]  radii        Radial coordinates of the evaluation points
    [out]  numPts       Number of evaluation points
    """
    
    # depending on the choosen constant coordinates, the angular discretization
    # is not the same
    if conf['constCoord'] == 0: # x is the constant coordinate
        # calculate the corresponding angle which is constant
        phi = 90*np.pi/180
        
        # calculate theta angle spacing
        dtheta = 360./conf['numThetaPts']		
        theta = np.arange(0.,360.,dtheta)
        theta = theta*np.pi/180.
        
    elif conf['constCoord'] == 1: # y is the constant coordinate
        # calculate the corresponding angle which is constant
        phi = 0 

        # calculate theta angle spacing
        dtheta = 360./conf['numThetaPts']		
        theta = np.arange(0.,360.,dtheta)
        theta = theta*np.pi/180.
    
    else: # z is the constant coordinate
        # calculate the corresponding angle which is constant
        theta = 90*np.pi/180     

        # calculate phi angle spacing
        dphi = 360./conf['numPhiPts']		
        phi = np.arange(0.,360.,dphi)
        phi = phi*np.pi/180.	
    
    if conf['intExt'] == 1: # generate grid of FPs in interior domain
        dRadius = (conf['radius']-buffer)/conf['numRadialPts']
        radii = np.arange((conf['radius']-buffer),0.,-dRadius)
    else:
        if plotVelocity: # one has to be in the viscous boundary layer in order to see the effects
            dRadius = (10*conf['delta_v']+conf['radius']-(conf['radius']+buffer))/conf['numRadialPts']
            radii = np.arange(conf['radius']+buffer,conf['radius']+10*conf['delta_v'],dRadius)
        else:
            dRadius = (conf['maxRadius']-(conf['radius']+buffer))/conf['numRadialPts']
            radii = np.arange(conf['radius']+buffer,conf['maxRadius'],dRadius)
    
    if conf['constCoord'] == 0 or conf['constCoord'] == 1:
        numPts = conf['numRadialPts']*conf['numThetaPts']
    else:
        numPts = conf['numRadialPts']*conf['numPhiPts']
        
    return theta,phi,radii,numPts

def createSphericalFieldPoints(conf,buffer,plotVelocity):
    """
    Generates a 2D grid of fieldpoints to analyze the interior or exterior domain solution. 
    While one coordinate will be set constant as the mid value between the minimum and maximum 
    of the model's dimension, the other two coordinated will be sampled in a polar manner.
    Note: Only tested for sphere problem.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   buffer       Minimum distance between model boundary and nearest fieldpoint
    [in]   plotVelocity Boolean in order to choose if the (viscous) velocity has to be plotted
    
    [out]  numFP        Number of fieldpoints in polar 2D grid
    [out]  FPcoord      3D real space coordinates of fieldpoints in polar 2D grid
    """
    
    # get the evaluation points
    theta,phi,radii,numFP = samplePolarCoords(conf,buffer,plotVelocity)
    	
    FPcoord = np.zeros((3,numFP),dtype=float)
    FPcoord[conf['constCoord'],:] = 0  
    remainingIdx = np.where(np.array([0,1,2]) != conf['constCoord'])[0]
    
    if conf['constCoord'] == 0 or conf['constCoord'] == 1: # x or y is the constant coordinate        
        # calculating coordinates of field points in the x-z or y-z plane
        for i in range(conf['numThetaPts']):
            FPcoord[remainingIdx[0],i*conf['numRadialPts']:(i+1)*conf['numRadialPts']] = radii*np.sin(theta[i])
            FPcoord[remainingIdx[1],i*conf['numRadialPts']:(i+1)*conf['numRadialPts']] = radii*np.cos(theta[i])
    else: # z is the constant coordinate
        # calculating coordinates of field points in the x-y plane
        for i in range(conf['numPhiPts']):
            FPcoord[remainingIdx[0],i*conf['numRadialPts']:(i+1)*conf['numRadialPts']] = radii*np.cos(phi[i])
            FPcoord[remainingIdx[1],i*conf['numRadialPts']:(i+1)*conf['numRadialPts']] = radii*np.sin(phi[i])
        
    return numFP,FPcoord.T

def shiftIntoSameOrigin(fpMesh,contMesh):
    """
    Shifts fieldpoint mesh into same coordinate origin as model geometry (otherwise
    fieldpoints wount be positioned in interior or exterior domain).
    Note: Only works, if coordinate systems are not rotated towards each other.
    
    [in]   fpMesh       Dictionary containing an additional continous mesh, whose nodes will be used as fieldpoints
    [in]   contMesh     Dictionary containing the continous geometrical mesh properties
    
    [out]  fpMesh       Updated feldpoint mesh with shifted real space coordinates
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(fpMesh['nodes'])
    midPointsFP = np.array([(xMinMax[1]+xMinMax[0])/2,(yMinMax[1]+yMinMax[0])/2,(zMinMax[1]+zMinMax[0])/2])

    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(contMesh['nodes'])
    midPointsGeo = np.array([(xMinMax[1]+xMinMax[0])/2,(yMinMax[1]+yMinMax[0])/2,(zMinMax[1]+zMinMax[0])/2])

    diff = midPointsGeo - midPointsFP
    fpMesh['nodes'] += diff
    
    return fpMesh



##### HANKEL FUNCTIONS FOR ANALYTICAL SOLUTION WITH LOSSES ####################

def hankel_firstkind(X):
    """
    Compute the value of the Hankel function of first kind and first order and
    its derivative.
    
    [in]   X             Argument of the function
    
    [out]  h1            Value of the Hankel function at point (or array) X
    [out]  dh1           Value of the derivative of the Hankel function at point (or array) X
    """

    h1 = np.exp(1j*X)/X*(1./(1j*X)-1);
    dh1 = np.exp(1j*X)/X*(-1j+2./X+2*1j/(X**2));

    return h1,dh1

def hankel_firstkind_mod(X,Xn):
    """
    Compute the value of the Hankel function of first kind and first order and
    its derivative. This is modified in order to avoir huge values.
    
    [in]   X             Argument of the function
    
    [out]  h1            Value of the Hankel function at point (or array) X
    [out]  dh1           Value of the derivative of the Hankel function at point (or array) X
    """

    h1 = np.exp(1j*(X-Xn))/X*(1./(1j*X)-1);
    dh1 = np.exp(1j*(X-Xn))/X*(-1j+2./X+2*1j/(X**2));

    return h1,dh1

##### PRODUCT DENSE MATRIX WITH SPARSE MATRIX #################################

def product_sparse_dense(A,S,D):
    """
    Perform the product between a sparse matrix S and a dense matrix D and write
    the result into a given matrix A
    
    [in]   A             Matrix where to write the result
    [in]   S             Sparse matrix
    [in]   D             Dense matrix
    """
    
    # perform row by row product 
    for i in range(len(A)):
        indices = S[i,:].nonzero() # indices of the row where the elements are non equal to 0
        A[i,:] += (S[i,indices[1]].dot(D[indices[1],:]))[0] # choose only the relevant terms

def product_dense_sparse(A,D,S):
    """
    Perform the product between a dense matrix D and a sparse matrix S and write
    the result into a given matrix A
    
    [in]   A             Matrix where to write the result
    [in]   S             Sparse matrix
    [in]   D             Dense matrix
    """
    
    # perform row by row product 
    for i in range(S.shape[1]):
        indices = S[:,i].nonzero() # indices of the row where the elements are non equal to 0
        if S.shape[1]>=2:
            A[:,i][:,None] = (D[:,indices[0]] @ S[indices[0],i]) # choose only the relevant terms  
        else:
            A[:] = D[:,indices[0]] @ S[indices[0],i]
            
    