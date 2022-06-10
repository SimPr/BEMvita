#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 12:02:50 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def getElementType(elementShape,numPhysNodes):
    """
    Determines the equivalent element type of the discontinuous physical mesh (for use in 
    vtkExport), according to its shape and number of physical nodes per element, 
    following the meshio naming convention (https://github.com/nschloe/meshio/blob/master/meshio/_common.py)
    
    [in]   elementShape         Element shape of continuous geometry
    [in]   numPhysNodes         Number of discontinuous nodes, i.e. collocation points per element
    [out]  equivElementType     Equivalent element type of discontinuous mesh
    """
    
    if (elementShape,numPhysNodes) == ('quadrilateral',1): equivElementType = 'vertex'
    elif (elementShape,numPhysNodes) == ('quadrilateral',4): equivElementType = 'quad'
    elif (elementShape,numPhysNodes) == ('quadrilateral',8): equivElementType = 'quad8'
    elif (elementShape,numPhysNodes) == ('quadrilateral',9): equivElementType = 'quad9'
    elif (elementShape,numPhysNodes) == ('triangular',1): equivElementType = 'vertex'
    elif (elementShape,numPhysNodes) == ('triangular',3): equivElementType = 'triangle'
    elif (elementShape,numPhysNodes) == ('triangular',6): equivElementType = 'triangle6'   
    
    return equivElementType

def evaluateModelDimensions(discCoord):
    """
    Evaluates the three dimensional model dimensions in x, y and z coordinate
    direction according to its physical mesh.
    
    [in]   discCoord                Real space coordinates of discontinuous physical nodes
    [out]  xMinMax,yMinMax,zMinMax  List of minimum and maximum physical node positions in x,y,z direction                                 
    """
    
    bounds = [[discCoord[:,i].min(),discCoord[:,i].max()] for i in range(3)]
    xMinMax,yMinMax,zMinMax = [*bounds]

    return xMinMax,yMinMax,zMinMax

def getCartesianBoundaryIndices(locationVeloBC,locationAdmBC,discCoord):
    """
    Determines the indices of the discontinuous nodes, which are positioned at a certain
    model boundary (for later application of Robin/Neumann boundary condition).
    
    [in]   locationVeloBC   Location for velocity boundary condition (w.r.t cartesian coordinate values) 
    [in]   locationAdmBC    Location for admittance boundary condition (w.r.t cartesian coordinate values)
    [in]   discCoord        Real space coordinates of discontinuous physical nodes
    [out]  veloIdx          Discontinuous node indices for velocity boundary condition
    [out]  admIdx           Discontinuous node indices for admittance boundary condition               
    """
    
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
    Determines the indices of the discontinuous nodes which belong to a tagged group of elements
    forming a model boundary (for later application of Robin/Neumann boundary condition).
    Note: The element groups and tags need to be created in the geometrical mesh generation process, 
    e.g. in gsmh.
    
    [in]   tagNameVeloBC   Tag of boundary element group for velocity boundary condition
    [in]   tagNameAdmBC    Tag of boundary element group for admittance boundary condition
    [in]   discMesh        Dictionary containing the discontinuous physical mesh properties
    [out]  veloIdx         Discontinuous node indices for velocity boundary condition
    [out]  admIdx          Discontinuous node indices for admittance boundary condition               
    """
    
    tagVeloBC = discMesh['groupTags'][tagNameVeloBC][0]
    tagAdmBC = discMesh['groupTags'][tagNameAdmBC][0]
    
    veloIdx = np.argwhere(discMesh['nodeTags'] == tagVeloBC)[:,0]
    admIdx = np.argwhere(discMesh['nodeTags'] == tagAdmBC)[:,0]
    
    return veloIdx,admIdx


def getUnique1DIndices (coordDir,evaluationSurf,discCoord):
    """
    Finds the discontinuous nodes, positioned on a certain model surface,
    which have unique coordinates in a certain 1D direction.
    Note: Only tested for duct problem.
    
    [in]   coordDir         1D direction, in which nodes shall be unique
    [in]   evaluationSurf   Surface on which nodes are positioned
    [in]   discCoord        Real space coordinates of discontinuous physical nodes
    [out]  evalCoord        Unique 1D node coordinates
    [out]  evalIdx          Indicies of the unique discontinuous nodes      
    [out]  numPts           Number of unique nodes
    """
    
    
    IdxOnSurf,__ = getCartesianBoundaryIndices(evaluationSurf,'',discCoord)    
    evalCoord,tmpIdx = np.unique(np.round(discCoord[IdxOnSurf,coordDir],6),return_index=True)
    evalIdx = IdxOnSurf[tmpIdx]
    numPts = len(evalCoord)

    return evalCoord,evalIdx,numPts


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
    [in]   discCoord        Real space coordinates of discontinuous physical nodes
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
    [in]   discCoord        Real space coordinates of discontinuous physical nodes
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

def createPolarFieldPoints(conf,buffer):
    """
    Generates a polar 2D grid of points to analytically/numerically analyze 
    the interior or exterior domain solution. The grid will be sampled according
    to the required number of points in radial and tangential direction. For exterior
    problems a maximum radius to span the field point domain must be given.
    If the number of tangential points is set to 1, the 2D grid collapses to a
    1D line of points.
    Note: Only tested for sphere problem.
    
    [in]    conf         Dictionary including all model configuration parameters
    [in]    buffer       Minimum distance between model boundary and nearest fieldpoint
    [out]   radii        Radial distance of the evaluation points from the cartesian coordinate origin
    [out]   phi          Anglular coordinates of the evaluation points (in radians)
    [out]   numPts       Number of evaluation points
    """
   
    # calculate angle spacing
    dPhi = 360./conf['numTangentialPts']		
    phi = np.arange(0.,360.,dPhi) + conf['phaseShift']
    phi = phi*np.pi/180	
    
    if conf['intExt'] == 1: # generate grid of FPs in interior domain
        dRadius = (conf['radius']-buffer)/conf['numRadialPts']
        radii = np.arange((conf['radius']-buffer),0.,-dRadius)
    else:
        dRadius = (conf['maxRadius']-(conf['radius']+buffer))/conf['numRadialPts']
        radii = np.arange(conf['radius']+buffer,conf['maxRadius'],dRadius)
       
    numFP = conf['numRadialPts']*conf['numTangentialPts']
        
    return radii,phi,numFP

def createPolarFieldPointsInCartesianCoords(conf,buffer):
    """
    Generates a 2D grid of fieldpoints to analyze the interior or exterior domain solution. 
    While one coordinate will be set constant as the mid value between the minimum and maximum 
    of the model's dimension, the other two coordinates will be sampled in a polar manner. 
    The angular distance phi is referenced from the first axis of the remaining 
    2D coordinate system, e.g. from x=0 for fieldpoints on the xy - plane with z being set
    constant. To start at another axis of the 2D plane, define phaseShift in conf.
    Note: Only tested for sphere problem.
    
    [in]   conf         Dictionary including all model configuration parameters
    [in]   buffer       Minimum distance between model boundary and nearest fieldpoint
    [out]  numFP        Number of fieldpoints in polar 2D grid
    [out]  FPcoord      3D real space coordinates of fieldpoints in polar 2D grid
    """
    radii,phi,numFP = createPolarFieldPoints(conf,buffer)
    	
    FPcoord = np.zeros((3,numFP),dtype=float)
    remainingIdx = np.where(np.array([0,1,2]) != conf['constCoord'])[0]
    
    # calculating coordinates of field points
    for i in range(conf['numTangentialPts']):
        FPcoord[remainingIdx[0],i*conf['numRadialPts']:(i+1)*conf['numRadialPts']] = radii*np.cos(phi[i])
        FPcoord[remainingIdx[1],i*conf['numRadialPts']:(i+1)*conf['numRadialPts']] = radii*np.sin(phi[i])

    return numFP,FPcoord.T

def shiftIntoSameOrigin(fpMesh,contMesh):
    """
    Shifts fieldpoint mesh into same coordinate origin as model geometry (otherwise
    fieldpoints wount be positioned in interior or exterior domain).
    Note: Only works, if coordinate systems are not rotated towards each other.
    
    [in]   fpMesh       Dictionary containing an additional continuous mesh, whose nodes will be used as fieldpoints
    [in]   contMesh     Dictionary containing the continuous geometrical mesh properties
    [out]  fpMesh       Updated feldpoint mesh with shifted real space coordinates
    """
    
    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(fpMesh['nodes'])
    midPointsFP = np.array([(xMinMax[1]+xMinMax[0])/2,(yMinMax[1]+yMinMax[0])/2,(zMinMax[1]+zMinMax[0])/2])

    xMinMax,yMinMax,zMinMax = evaluateModelDimensions(contMesh['nodes'])
    midPointsGeo = np.array([(xMinMax[1]+xMinMax[0])/2,(yMinMax[1]+yMinMax[0])/2,(zMinMax[1]+zMinMax[0])/2])

    diff = midPointsGeo - midPointsFP
    fpMesh['nodes'] += diff
    
    return fpMesh

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################
from scipy.sparse import diags, linalg, csc_matrix, lil_matrix
from multiprocessing import Process, Queue
import resource
import time
import sys
from memory_profiler import profile
profMemory = True

def conditionalDecorator(dec,cond):
    """
    Apply a decorator to a function depending on weather a given condition is true.
    
    [in]   dec     Decorator (callable to return a replacement of a function)
    [in]   cond    Condition to decide if the following function should be decorated
    """
    def decorator(func):
        if not cond:
            # Return the unchanged, not decorated function
            return func
        return dec(func,precision=3)
    return decorator

#@conditionalDecorator(profile,profMemory)
def calcDiagMatrixFromScalar(scalar,m):
    """
    Create a sparse matrix with a specific value on the main diagonal.
    The matrix is square and of size m x m.
    
    [in]   scalar       Scalar quantity
    [in]   numNodes     Overall number of physical nodes
    [out]  diag_matrix  Sparse diagonal matrix with specific value on main diagonal
    """  
    
    diag_matrix = diags(scalar*np.ones(m),format="csc")
    
    return diag_matrix

#@conditionalDecorator(profile,profMemory)
def calcDiagMatrixFromArray(array):
    """
    Turn given 1D array into sparse diagonal matrix, where the array entries
    will be on the main diagonal. The matrix is square and of size length(array)^2.
    
    [in]   array        1D array of dimension (N,1)
    [out]  diag_matrix  Sparse diagonal matrix with array values on the main diagonal
    """  
    
    diag_matrix = diags(array[:,0],format="csc")
    
    return diag_matrix

class gmresCounter(object):
    def __init__(self, disp=True):
        self._disp = disp
        self.niter = 0
        self.maxIter = 1000
    def __call__(self, rk=None):
        self.niter += 1
        if self.niter > self.maxIter: 
            sys.exit("GMRES aborted, convergence to tolerance not achieved in %3i max. iterations!" % (self.maxIter))
        if self._disp:
            print('iter %3i\trk = %s' % (self.niter, str(rk)))        

@conditionalDecorator(profile,profMemory)
def gmresMatMat(A,B,nN):
    """
    Use sparse iterative solver GMRES, meant to solve a matrix-vector-multiplication A@x=b,
    for matrix-matrix-multiplications A@X = B by looping through matrix columns.
    Note: Uncomment callback input to display iteration progress.
    
    [in]    Sparse matrix A    
    [in]    Sparse matrix B
    [in]    Total number of discontinuous nodes 
    [out]   Sparse matrix-matrix-product X = A^(-1)@B
    """
    X = lil_matrix((nN,nN),dtype=complex)
    for n in range(nN): X[:,n] = csc_matrix(linalg.gmres(A,B[:,n].toarray())[0][:,None])#,callback=gmresCounter())
    
    return X.tocsc()

def calcSparsity(mat):
    """
    Calculate the sparsity (percentage of non-zero values) of a given matrix.
    
    [in]   M            Scipy sparse or numpy dense matrix
    """    
    
    if type(mat).__name__ in ["dok_matrix","lil_matrix","coo_matrix","csc_matrix","csc_matrix"]:       
        sparsity = 1.0 - (mat.count_nonzero() / float(mat.toarray().size))
        print("Sparsity: ",sparsity*100," %")
    elif type(mat).__name__ == "ndarray":        
        sparsity = 1.0 - (np.count_nonzero(mat) / float(mat.size))
        print("Sparsity: ",sparsity*100," %")
    else:
        print('Error: ' + type(mat).__name__ + ' not supported format!')
    
def evalProcessTimeAndPeakMemory(module_name,func_name,func_inputs,n_iter):
    """
    Evaluate the wall-time and peak memory usage of a function call as 
    mean value of n_iter repetitions.
    Adapted from: https://gist.github.com/maciejkula/17d336eae88d3f3529dc
    and https://newbedev.com/total-memory-used-by-python-process
    
    [in]   module_name     Name of the module the function is imported from
    [in]   func_name       Name of the function which shell be analyzed
    [in]   func_inputs     Tuple of the required input variables for the function call
    [in]   n_iter          Number of iterations for memory and and evalation

    """
    
    def bench(queue,func,func_inputs):
        
        start_time = time.time()
        start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss # peak memory usage (kilobytes on Linux, bytes on Mac OS) 
        func(*func_inputs)
        stop_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stop_time = time.time()
        queue.put((float(stop_mem - start_mem), float(stop_time - start_time)))
    
    print('Calculating memory and time for matrix assembly as mean of %s runs' % (n_iter))

    process = Process()
    rss, elapsed = [], []
    module = __import__(module_name)
    func = getattr(module, func_name)

    for _ in range(n_iter):

        queue = Queue()
        process = Process(target=bench, args=(queue,func,func_inputs)) # process needs to be executed in separate function to get memory usage
        process.start()
        mem, tm = queue.get()
        rss.append(mem)
        elapsed.append(tm)
        process.join()

    print('Peak memory (MB): %s --- time (s) %s' % (np.mean(rss)*1e-6, np.mean(elapsed)))
    
def calcMatrixMemoryUsage(mat):
    """
    Calculate and print out memory usage of a given dense/sparse matrix.
    
    [in]   mat      Dense/sparse matrix of certain data type
    """    
    
    if type(mat).__name__ == "ndarray": 
        np_mem = mat.nbytes*1e-6
        print(f'Dense numpy array: {np_mem} MB')
    elif type(mat).__name__ in ["csr_matrix","csc_matrix"]:
        cs_mem = (mat.data.nbytes + mat.indptr.nbytes + mat.indices.nbytes)*1e-6
        print(f'Sparse csr/csc matrix: {cs_mem} MB')
        mtrx = mat.todense()
        mtrx_mem = (mtrx.nbytes + mtrx.__sizeof__())*1e-6
        print(f'To dense: {mtrx_mem} MB')
    elif type(mat).__name__ == "coo_matrix":    
        # data memory and overhead memory
        coo_mem = (sum(obj.nbytes for obj in [mat.data, mat.row, mat.col]) + sum(obj.__sizeof__() for obj in [mat, mat.data, mat.row, mat.col]))*1e-6
        print(f'Sparse coo_matrix: {coo_mem} MB')
        mtrx = mat.todense()
        mtrx_mem = (mtrx.nbytes + mtrx.__sizeof__())*1e-6
        print(f'To dense: {mtrx_mem} MB')
    else:
        print('Error: ' + type(mat).__name__ + ' not supported format!')