## Conventions

1. uses time harmonic ansatz exp(-ikx) for inward traveling and exp(ikx) for outward traveling wave
2. normal vectors always pointing into complementary domain

CP: collocation point (receiver point/for FP calc source point)

GP: gaussian point (source points)

FP: field point (Aufpunkt)

BC: boundary conditions

## Discussed

- understand different formats of Navier Stokes Eq.

  <img src="pics_docu/IMG_1047.JPG" alt="IMG_1047" width="200"/> 

- understand fluid properties and units for lossy formulation

  <img src="pics_docu/IMG_1048.JPG" alt="IMG_1048" width="200" /> 

- for singular integration number of GP can be set fix to e.g. 20, since distance criterion doesn't apply if CP is position on same element as GP

- How to install pip packages in anaconda?

  https://stackoverflow.com/questions/41060382/using-pip-to-install-packages-to-anaconda-environment

  https://docs.anaconda.com/anaconda/user-guide/tasks/integration/python-path/

  - Run `conda create -n venv_name` and `source activate venv_name`, where `venv_name` is the name of your virtual environment. 
  - Run `conda install pip`. This will install pip to your venv directory. 
  - Find your anaconda directory, and find the actual venv folder using `which python`. It should be somewhere like `/anaconda/envs/venv_name/`. 
  - Install new packages by doing `/anaconda/envs/venv_name/bin/pip install package_name`.
  
- How to clone branch on Linux VM:

  - delete folder if already existent
  - navigate into working directory
  - type "git clone https://gitlab.lrz.de/ge82qer/lossyfmbem.git"
  - enter LRZ gitLab username (ge82qer) and PW

- How to export gmsh with physical groups (for BCs)

  - load geometry/mesh file with entities (COMSOL export with domains!) boundary surface can only be selected as a whole
  - save all non .msh files as msh first
  - reopen >> geometry >> physical groups >> add >> surface >> click on surface >> chose name and numbering >> click "e"
  - export as ascii 2 with "save all elements" checked (creates file without name)
  - rename file as name.msh

- Whats difference between 2D/3D anayltical solution of sphere? 2D is cylinder

- how to calc memory usage of matrices: n x n x 128 bit /8 byte/bit * 10^-9 Giga byte/byte

- why do we differentiate between small integration distance between elements and on same element?

  - between elements r cannot get zero >> integral is only nearly singular and accuracy can be increased by using more gaussian points >> adaptive GP scheme + polynomtrafo
  - on same element distance r between GP and CP doesn't get zero either but integral itself is singular (defined over whole element area and not only in discrete points) >> regular gauss integration doesn't converge anymore by using more points >> other integration scheme needed, e.g. polartrafo to cancel out 1/r from Green's function with jacobian ~r

- what is influenced by normal vector direction and sign of time harmonic ansatz? 

  - fundamental solution (+ikr for neg. harmonic ansatz and -ikr for pos. ansatz)
  - derivation of fundamental solution -> G matrix
  - boundary condition (time derivation of euler eq.)

- Does node numbering vary for int and ext problems? 

  - no

- how to check direction of normal vector within code?  (ex. sphere mesh DTU and own c=+-0.5) 

  - not clear how to check
  - Steffen uses Ansys meshes with extra column for node numbering direction on element (0 for anticlockwise, 1 for clockwise) -> for wrong direction nodal vector needs to be multiplied with -1 while rest of calculation stays the same (not equal to calculation of exterior problem)
  - Christopher: just multiplying with -1 doesn't work because node connectivity will be messed up

- Does v have to change sign depending on where it is applied?

  - normally yes but just dependend on direction of normal vector, not on coordinate system

- difference of real part sign compared to comsol/openBEM solution? 

  - why does implementation of c0 (+= for interior and 1-c0 for exterior) differ from book formualtion? 

    - it doesn't differ >> double minus = plus due to - before integral and minus from G derivation

  - Why is analytical duct solution also wrong? 

    - both solutions are valid, there is no wrong or right, since complex number is just concept to solve pde -> conventation just must be followed throughout the whole code (Wu uses pos. time harmonic ansatz, OpenBEM/Comsol uses normal vector pointing inside domain)

  - minus v changes both, real and imag

  - no physical meaning in using minus Y to change sign of real part (anyways only works for duct)

  - maybe due to wrong node numbering direction, but J=t2xt1 makes formulation of c0 for int and ext problem right but produces nearly zero results

    - for treatment of wrong numbering see above

- how to change alpha dependend on order of polynomials/ frequency dependency

  - dependency of alpha written in marburg/schneider 2003

- freq. dependend admittance required?

  - no

- integral free term c nearly 1 for fieldpoints in interior domain + nearly 0 for exterior domain >> solution can't be divided by c0 if clipped plane is used, because some nodes will probably be outside domain (ex. Int Sphere) >> use library for checking position of fp relative to mesh (trimesh, also checks for holes!)

  - Steffen uses c0 as indicator wheather nodes needs to be removed or not (same problem apears for CHIEF method)

  <img src="pics_docu/image-20200828122933773.png" alt="image-20200828122933773" width="400" /> 

  <img src="pics_docu/image-20200828164802172.png" alt="image-20200828164802172" width="600" /> 

- how to treat nearly singular integrals for fieldpoints on elements

  - for fp inside element singular integration routine (standard polar transformation) needs to be used
  - for fp on corner polar trafo with 2 triangles could be used

- can integration order differ from element order (since integration function is shape function of disc nodes)? Or is int order determined by GP no? Different order of continous/discontinous mesh possible?

  Marburg/Kaltenbacher 2018

  - integration order determined by number of physical nodes (discontinous mesh) -> yes different order for cont/disc mesh (~ element/integration order) possible
  - GP number gives us interpolation order

- why does increasing no. of GPs helps for small distances between CP and GP on other element (distances become even smaller??) >> why below a certain distance mesh should be refined? what to do below D<0.05 (Telles1987 doesn't cover it?)? 

  - gauss interpolation has exponential convergence, higher order makes it converge faster (but not too high since only 16 decimals are considered)
  - using more elements makes the solution more smooth (Christopher: only for curved geometries?)
  - FP evaluation too close to boarder causes jump in c0 value >> maybe try Taylor expansion like method from Wendland (mathematician), Steffen never tried
  - maybe try different approach for quasi-singular integrals then Telles87 >> Sladek und Sladek (singular integrals book 1998)

- Is non-uniqueness treatment required? If yes, which method to chose. Burton Miller (>>hypersingular integrals >> how to implement hadamard regularisation)/CHIEF/dual surface method (adequat chief problem)? How to approximate non-unique frequency by hand?

  - hand approximation only possible for simple geometries

- variational form of integral eq. from Hamdi/Pierce 1993 same as hadamard regularisation for hypersingular integrals?

  - no, method from Hamdi/Pierce is Galerkin based

- Why does it produce same wrong sign of real acoustic pressure than code?

  - sign is not wrong but just a convention thing

- nodewise discretization of Y: already implemented or does formulation change?

  Marburg/Kaltenbacher 2018 

  - for continous elements nodewise discretization causes off diagonal entries
  - Steffen wasn't sure if same happens for disc elements >> Christopher: matrix will be block diagonal then

  <img src="pics_docu/image-20200901115452989.png" alt="image-20200901115452989" width="400" /> 

  

  <img src="pics_docu/image-20200901115549817.png" alt="image-20200901115549817" width="400" /> 

- why do we use discontinous meshes? 

  - Burton Miller possible
  - unique normal vector (higher order elements flatten the geometry, but on edges, e.g. from duct, problem remains
  - higher precision (Steffens paper)

- when to use higher oder elements?

  - for disc elements linear already give us accurate results

- Clarify why formula for analytical sphere solution from OpenBEM/Marbug2018 does not work but the one from Wu?

  <img src="pics_docu/image-20200828181530122.png" alt="image-20200828181530122" width="400" /> 

  - formula 130 from Marburg only for scattering problem with incident pressure and not for radiation problem with vr as exitation
  - explanation incident pressure field: Man hat irgendwo eine oder mehrere weitere Quellen im Gebiet , die ein Schallfeld emittieren. Meistens stammen inzidente Schallfelder von einfachen Elementarstrahlern oder sind ebene Schallwellen. In Gegensatz zu einem Abstrahlproblem, bei dem man eine Oberflächenschnelle vorgibt, ist man bei einem Streuproblem daran interessiert, wie ein inzidentes Schallfeld an einem Streukörper gestreut wird (natürlich kann auch gleichzeitig Abstrahlung und Streuung passieren: Siehe eine Platte, die durch einen Lausprecher angeregt schwingt und dann selber dadurch auch wieder Schall abstrahlt). Beim Streuproblem ist das inzidente Schallfeld quasi die rechte Seite, und die dazugehörigen Druckwerte an den Knoten entsprechen dann dem Schalldruck, den die inzidente Schallquelle im Freifeld erzeugen würde (also ohne Streukörper).)

## Done:

- understand derivation of BEM matrices and implement classic BEM

  <img src="pics_docu/IMG_1060 2.JPG" alt="IMG_1060 2" width="200" /> <img src="pics_docu/IMG_1061 2.JPG" alt="IMG_1061 2" width="200" /> <img src="pics_docu/IMG_1062 2.JPG" alt="IMG_1062 2" width="200" /> <img src="pics_docu/IMG_1065.JPG" alt="IMG_1065" width="200" /> <img src="pics_docu/IMG_1066.JPG" alt="IMG_1066" width="200" />

- understand/implement turning continous geometry into discontinous physical mesh using isoparametric concept

  <img src="pics_docu/IMG_1045 2.JPG" alt="IMG_1045 2" width="200" /> <img src="pics_docu/IMG_1046.JPG" alt="IMG_1046" width="200" />

- understand/implement jacobian, normal and tangential vectors according to Wu S. 53

  <img src="pics_docu/IMG_1044.JPG" alt="IMG_1044" width="200" /> 

- understand/implement shape/basis/integration/test functions

  <img src="pics_docu/image-20201002133155433.png" alt="image-20201002133155433" width="400" /> 

  <img src="pics_docu/IMG_1049.JPG" alt="IMG_1049" width="200" /> <img src="pics_docu/IMG_1050.JPG" alt="IMG_1050" width="200" /> <img src="pics_docu/IMG_1051.JPG" alt="IMG_1051" width="200" /> 

- understand/implement normal derivations of r and G

  <img src="pics_docu/IMG_1053 2.JPG" alt="IMG_1053 2" width="200" /> 

- understand/implement analytical duct solution and how it simplifies for certain BC

  <img src="pics_docu/IMG_1054.JPG" alt="IMG_1054" width="200" /> 

- understand/implement polar transformation + jacobians for singular integration

  <img src="pics_docu/IMG_1056.jpg" alt="IMG_1056" width="300" /> <img src="pics_docu/IMG_1057.jpg" alt="IMG_1057" width="300" /> <img src="pics_docu/IMG_1058.jpg" alt="IMG_1058" width="300" />

- understand/implement fieldpoint evaluation

  <img src="pics_docu/IMG_1059.jpg" alt="IMG_1059" width="200" /> 

- understand/implement triangle shape/int functions and mapping onto quad element

  <img src="pics_docu/IMG_1063-1639893.JPG" alt="IMG_1063" width="200" /> <img src="pics_docu/IMG_1064.JPG" alt="IMG_1064" width="200" />

- include continous boundary and domain 2D mesh as FP

- how to properly visualize discontinous boundary solution >> idea: use cont mesh nodes as fieldpoints (results wrong by factor 2 or 4 >> FP analysis must include integral free term calculation c(y)*p(y) = ... )

  <img src="pics_docu/image-20200827152915997.png" alt="image-20200827152915997" width="400" /> 

  Fig.: duct with linear quadrilateral/triangle elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, 1. exterior problem, 2./4. interior problem with fieldpoints on continous nodes of quad/tri elements, 3. interior problem with fieldpoints on centerpoint of quad element

  <img src="pics_docu/image-20200828112013445.png" alt="image-20200828112013445" width="600" /> 

  Fig.: sphere with linear triangle elements, 100 Hz, 0.1 m/s, right: interior problem with fieldpoints at boundary and inside domain, excitation at front, characteristic impedance on all elements, left: exterior problem with fieldpoints at boundary and outside domain, sound hard, excitation in all disc nodes

  <img src="pics_docu/image-20200828162018126.png" alt="image-20200828162018126" width="600" /> 



![ductIntQuad100Hz0001mPs_FPatCenter](pics_docu/ductIntQuad100Hz0001mPs_FPatCenter-8626522.png).![ductIntQuad100Hz0001mPs_FP](pics_docu/ductIntQuad100Hz0001mPs_FP-8626522.png)

![ductIntQuad100Hz0001mPs_FP](pics_docu/ductIntQuad100Hz0001mPs_FP.png) ![ductIntQuad100Hz0001mPs_FP001fromBound](pics_docu/ductIntQuad100Hz0001mPs_FP001fromBound-8626522.png) 

Marburg/Kaltenbacher 2018

<img src="pics_docu/image-20200827145317012.png" alt="image-20200827145317012" width="400" /> 

- delete considerLosses query --> extra branch for lossy implementation

- add "none" as option for boundary conditions

- create duct int ext meshes 

- Fig.: duct with linear quadrilateral elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, back: exterior problem with fieldpoints outside duct, front: interior problem with fieldpoints inside

  <img src="pics_docu/image-20200901201107177.png" alt="image-20200901201107177" width="600" /> 

- adapt Daniels plotting routine to visualize normal/tangential vectors

  <img src="pics_docu/sphereCoarse_contMesh.png" alt="sphereCoarse_contMesh" width="400" /><img src="pics_docu/sphereCoarse_discMesh.png" alt="sphereCoarse_discMesh" width="400" />

  <img src="pics_docu/image-20200907180501407.png" alt="image-20200907180501407" width="400" /> <img src="pics_docu/image-20200907180534036.png" alt="image-20200907180534036" width="400" />

- implement analytic solution of pulsating sphere + according plotting routine.

  Marburg/Kaltenbacher 2018

  <img src="pics_docu/image-20200828181615752.png" alt="image-20200828181615752" width="400" /> 

  Wu 2000:

<img src="pics_docu/image-20200903174922796.png" alt="image-20200903174922796" width="400" /> 

-> abs(p(r=R)) same as formula 129 from  

<img src="pics_docu/image-20200903175203056.png" alt="image-20200903175203056" width="200" /> 

since Wu uses opposite time harmonic ansatz and normal vector direction formula needs to be adapted to
$$
p = \frac{a^2}{r}\frac{-i\rho c k}{1-ika}e^{ik(r-a)} \cdot (-v_R)
$$

- create coarse/fine boundary meshes for car and airplane cabin

- implement and validate exterior domain solution (same results for duct as COMSOL)

  <img src="pics_docu/ductExt100Hz0001mPs_lineFP.png" alt="ductExt100Hz0001mPs_lineFP" width="400" /><img src="pics_docu/image-20200828184624596.png" alt="image-20200828184624596" width="400" />

- use python profiler to determine speed bottleneck >> cProfile (https://docs.python.org/3.4/library/profile.html#module-profile) + visualisation (https://jiffyclub.github.io/snakeviz/, https://github.com/nschloe/tuna)

  - run from working directory in terminal >> python -mcProfile -o program.prof main.py 'ductQuadMeshLin.msh'

    or from spyder >> cProfile.run("main('ductQuadMeshLin.msh')")

  - visualize from terminal >> snakeviz program.prof or >>tuna program.prof (not sure if this can be done within spyder)

  - alternative: use spyder internal profiler

- check speed improvement inside spyder 

  `from mainDuct import BEM3D`

  `%time BEM3D()`

- speed up code...

  - by using numba (https://numba.pydata.org, https://www.youtube.com/watch?v=x58W9A2lnQc&t=622s)

  - from numba import jit, njit, vectorize

    - numba cannot handle dictionaries and list comprehension -> use if/elif/else and numpy arrays
    - first executation always takes longer due to precompilations
    - from numba import jit, njit, vectorize
      - apply on shape/int functions
      - apply on functions for local coordinates
      - apply on kernel functions except integrations routines and matrix assembly
      - problem: compilation fails if input arrays are of different size (different number of GPs depending on element, if integration is done without loops)
  
- by avoiding loops:
  
  - eliminate 1 gauss loop by calculating weights and GP coords as all combinations of 1D arrays (using np.meshgrid) + create function for GP generation
    - totally avoid loops in singular/regular integration by doing operations on arrays
      - int/shape/mapping functions cannot be compiled anymore due to changing input size
      - try/catch needs to be added to Ni/dNi to handle scalar input from read mesh routine and array input from integration routines
  
- by avoiding code execution where not necessary
  
  - only perform singularity check if singularity not found yet
  
- speed improvement: 
  
  benchmark: 
  
  ```python
    # main options
    testcase = 'ductQuadMeshLin.msh'
    eltype,radius =  'quad', 0.5
    plotMesh = False
    material = 'air'
    locationVeloBC, locationAdmBC = 'xMin', 'xMax' # chose from front/end/right/left/bottom/top/all/none
    evaluateFieldPoints, fpGeometry = False, '....stl' 
    exportResults, exportName = False, '...'
    evaluateAnalytic = True
    anaCoord, anaLocation, radius, maxRadius, numRadialPts, numTangentialPts  = 0, 'zMax', 0.5, 20*radius, 40, 1
    plotResults, plotCoord, plotLocation, constPlane = True, 0, 'zMax', 2
    
    ...
    # plotting calls (duct specific)
    if evaluateAnalytic==False:
    # get unique coordinate and according index for analytic validation
      evalCoord,evalIdx,numAnPts = getUnique1DIndices (anaCoord,anaLocation,discMesh['nodes'])
    linePlotDuct(conf,evalCoord,evalIdx,FPcoord,p_array,p_analytic_array,p_fp_array)
    contourPlotDuct(conf,f,evalCoord,evalIdx,20,p_array,discMesh['nodes'])
    #gridPlotFPDuct(conf,FPcoord,f,p_fp_array)
    ...
  ```
   before using numba and avoiding GP loops:
  
  CPU times: user 11min 15s, sys: 19.7 s, total: 11min 34s 
  
  Wall time: 11min 21s
  
  after:
  
  CPU times: user 21.7 s, sys: 462 ms, total: 22.2 s
  Wall time: 20.8 s
  
  Wall time improvement x 32,74

- change mapping/int/shape function to be transposed and 2D 

  - transpose done
  - 2D could be done for shapeFunc but shapeFuncDeriv will be 3D anyways (numPerEl x 2 deriv directions x numCP)
  - keep it like this to keep it equal

- check int/shape function for correctness

  - entries with only scalar values need @lengthEqualizer
  - vector multiplication/**2 work well

- adapt FP calculation for if some FPs in complementary domain (p_fp/c0 not possible if c0 at some nodes ~0)

- restructure main script into function calls
  
- add root process function with possibilty to give testcase as sys arg >> can be called from terminal without using spyder
  
- invert normal vector and node numbering of COMSOL meshes (using trimesh library)

  ![carCabin_contMesh_inverted](pics_docu/carCabin_contMesh_inverted.png).![carCabin_contMesh](pics_docu/carCabin_contMesh.png)

- return most important outputs from main function

- fix FP calculation for multiple frequencies, using p_array[:,f] [:,None] instead of just last p

- extract domains for boundary conditions from input mesh

  - meshio can handle physical groups from gmsh. Comsol domains need to be formatted in gmsh first
  
- save and load working directories (as .npy or .mat)

  - save by using scipy.io.savemat(name,var) or np.save(name,var)
  - load by using wd = np.load(exportName+".npy")
  - access numpy object by using wd.item()['...']
  
- speed up code 

  Benchmark: (colloc point prints und countSing/Reg commented out)

  - ```python
    # main options (rest in configurationData.py)
    evaluateFieldPoints, fpGeometry = False, '....stl'
    exportResults, saveResults, exportName = False, False, 'testDuct'
    evaluateAnalytic = True
    evaluateError, plotError = True, False
    plotMesh = False
    plotResults, constPlane = False, 2 # constant coordinate for 2D plots of 3D model
    
    ## MAIN OPTIONS ##
    
    # model
    testcase = 'ductQuadMeshLin.msh'
    
    # field point sampling/analytic evaluation
    evalCoord, evalLocation,   = 0,'zMax'  # coordinate direction and unique position for analytic evaluation
      
    # analysis type
    intExt = 1 # 1/-1 for interior/exterior problem
    
    # integration properties
    elementType =  'quadrilateral' # element type: triangular/quadrilateral
    polynomialOrder = 1  # order for pressure approximation: 0/1/2 for constant/linear/quadratic
    numPhysNodes = 4 # number nodes for pressure approximation (depends on element type and order): 1/3/4/6/8/9
    
    # frequencies 
    freqList = np.arange(100,120,50) # for various freq ranges: np.concatenate((np.arange(),np.arange()))
    
    # boundary conditions
    locationVeloBC, locationAdmBC = 'xMin', 'xMax' # domains for boundary conditions, chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    #tagNameVeloBC, tagNameAdmBC = 'front', 'back' # name of geometrical element groups for BCs
    vBC = .001 # [m/s] structural velocity
    
    # material properties (air)
    c = 343. # [m/s] speed of sound
    rho = 1.3 # [kg/m^3] density
    ```

  - by calculating isoparametric GP coordinates only once and not inside each element loop:

    before:

    In [11]: from mainDuct import BEM3D

    In [12]: %time BEM3D()
    Calculation of acoustic pressure at physical nodes for 100 Hz started!
    Calculation of acoustic pressure at physical nodes for 100 Hz successful!
    Calculation of analytic solution for 100 Hz started!
    Calculation of analytic solution for 100 Hz successful!
    Absolute and relative L2 error: [0.00275667], [0.00618225]
    CPU times: user 15.8 s, sys: 161 ms, total: 15.9 s
    Wall time: 15.6 s

    after:

    Calculation of acoustic pressure at physical nodes for 100 Hz started!
    Calculation of acoustic pressure at physical nodes for 100 Hz successful!
    Calculation of analytic solution for 100 Hz started!
    Calculation of analytic solution for 100 Hz successful!
    Absolute and relative L2 error: [0.00275667], [0.00618225]
    CPU times: user 7.76 s, sys: 62 ms, total: 7.82 s
    Wall time: 7.69 s

    Wall time improvement x 2.03

  - by precalculation of shape / int / shape deriv functions for regular integration

    after:

    Calculation of acoustic pressure at physical nodes for 100 Hz started!
    Calculation of acoustic pressure at physical nodes for 100 Hz successful!
    Calculation of analytic solution for 100 Hz started!
    Calculation of analytic solution for 100 Hz successful!
    Absolute and relative L2 error: [0.00275667], [0.00618225]
    CPU times: user 5.73 s, sys: 0 ns, total: 5.73 s
    Wall time: 5.63 s

    Wall time improvement x 1.37


## To discuss:

- [ ] why do we use isoparametric concept? (only useful if elements are deformed?)

- [ ] What's 0th, 1st order solution (pulsating sphere vibrating on its 0th/1st order mode)?

- [ ] how to include source terms

  - split in incident and scattered pressure, be aware of correct sign of plane wave
  - monopole sources more complicated?
  - ask Koji

- [ ] why row sum should be nearly 0 for 100 Hz? (only for duct?)

  Marburg/Kaltenbacher 2018 (I didn't get Steffens explanation)

  <img src="pics_docu/image-20200903155703093.png" alt="image-20200903155703093" width="400" /> 

- [ ] how to manually calculate irregular frequencies?

## To do:

- [ ] why does analytic duct solution doesn't work if Y!=1/rho*c? Why does it produce same wrong sign of real acoustic pressure than code? It should work (try again, maybe look into Akusta and if not, send Steffen an example to check)

- [x] test code for car cabin model

  ```mesh, real, imag, abs pressure
      'right': np.where(np.absolute(discCoord[:,1]- yMinMax[0])<10**(-8))[0], # node indices left side
      'left': np.where(np.absolute(discCoord[:,1]- yMinMax[1])<10**(-1))[0], # node indices right side
      ...
      conf['vBC'] = .1 # [m/s] structural velocity
      ...
      locationVeloBC, locationAdmBC = 'right', 'left' # chose from front/end/right/left/bottom/top/all/none
  ```
  ![image-20201020153045960](pics_docu/image-20201020153045960.png) 

  mesh, real, imag, abs pressure

  <img src="pics_docu/image-20201020130936921.png" alt="image-20201020130936921" width="400" /><img src="pics_docu/image-20201020131206860.png" alt="image-20201020131206860" width="400" />

  <img src="pics_docu/image-20201020131321613.png" alt="image-20201020131321613" width="400" /><img src="pics_docu/image-20201020131341094.png" alt="image-20201020131341094" width="400" />

  - [ ] ==comparison to COMSOL== (definition on BC domains required)

- [x] generalize naming of BC positions since xMin is not always front etc. (carCabin model was rotated in standard coordinate system)

- [x] visualize nodes for BC application 

  - [x] check if node id in veloIdx/admIdx and color if so during discMeshPlot (doesn't give so much information >> implementation discarded)

    <img src="pics_docu/image-20201020153045960.png" alt="image-20201020153045960" width="400" />

  - [x] export BC values and discontinous geometry as point cload to paraview

    https://vtk.org/Wiki/VTK/Writing_VTK_files_using_python

    ```
     from pyevtk.hl import pointsToVTK
     import numpy as np
     npoints = 100
     x = np.random.rand(npoints)
     y = np.random.rand(npoints)
     z = np.random.rand(npoints)
     pressure = np.random.rand(npoints)
     temp = np.random.rand(npoints)
     pointsToVTK("./points", x, y, z, data = {"temp" : temp, "pressure" : pressure})
    ```

<img src="pics_docu/image-20201020193722943.png" alt="image-20201020193722943" width="400" /><img src="pics_docu/image-20201020193817639.png" alt="image-20201020193817639" width="400" />

<img src="pics_docu/image-20201021175119881.png" alt="image-20201021175119881" width="800" /> 

- [ ] use trimesh library to invert normal vectors

  - fix problem for cabin_seat meshes >> meshes are just too big with 230 k cont nodes (doesn't fit in memory)
  - look for possibilty to export stl ascii instead of binary
  - test for higher oder elements
  - use same procedure to convert quad meshes

- [ ] speed up code...

  - by looking for ideas in kirkup python implementation

  - by using numba

    - enable complilation for functions with changing input array size

  - by avoiding loops:

    - calculate relative distances from CP to el / GP number all at once
    - perform sing check for all cps at once
    - calculate arrays with weights and etas for all possible num GPs + according shape/int functions, save results and reuse for each iteration
    - eliminate loops in readMesh routine
    - eliminate tri loop in singular integration

  - by avoiding code execution where not necessary

    - only import shape/int/local coord functions according to element type

    ```python
    def NiDiscTriangle(alpha,eta): return np.array(
    [[(1-etaX-etaY-alpha)/(1-3*alpha)],
    [(etaX-alpha)/(1-3*alpha)],
    [(etaY-alpha)/(1-3*alpha)]])
    
    def run(etype, intFunc):
        ...
        for ne ..:
            for ni ..:
                for ni:
                    for ni:
                        y = intFunc(alpha, eta)     
    __main__:   
    	if eltype == 'triangle': run(..., NiDiscTriangle)
    ```

    - create singleDOF Ni/dNi functions for readmesh routine to avoid try/catch execution for each element

  - by avoiding dictionaries / if lists

    - avoid accessing dictionaries for disc/contMesh and conf within loops --> turn conf into text file to import in all modules

- [ ] implement polynom transformation for GPs Telles87

  

  <img src="pics_docu/image-20200827145615975.png" alt="image-20200827145615975" width="400" /> 

  Marburg/Kaltenbacher 2018

  <img src="pics_docu/image-20200827150035584.png" alt="image-20200827150035584" width="400" /> 

  

  <img src="pics_docu/image-20200827150156990.png" alt="image-20200827150156990" width="400" />  

  - [x] doesn't work, transformed GP coordinates are >1! AKUSTA has different sign of denominator of a,b,c >> typo in book!

    <img src="pics_docu/IMG_1067-1665840.jpg" alt="IMG_1067" width="200" /> 

  - [x] clarify what etaS is (local coordinates of closest GP / corner point to singularity?)

    - akusta says: x-Ort des Punktes auf dem aktuellen Element, der den kleinsten Abstand zum Kollokationsknoten hat

    - Steffen uses equidistant grid (including element borders) with number of GP depending on distance to CP and picks grid point clostest to singularity as eta_S 

    - normally a nonlinear optimization problem must be solved to find accurate postion

    - better than Telles' trafo is just increasing number of GP close to singularity which is possible since we do not depend on continous grid

    - works for etaS beeing local coordinate of corner node clostest to CP

      ![GP_trafo_quadDuct_result](pics_docu/GP_trafo_quadDuct_result.png) 

  - [ ] ==implement Steffen's grid approach for eta_S==

  - [ ] do calculation in both local directions

  - [x] plot gauss point positions before/after transformation

    <img src="pics_docu/GP_trafo_quadDuct.png" alt="GP_trafo_quadDuct" width="300" /> 

    ==right like this? why is the transformation so symmetric and not only in the relevant corner?==

    for triangle element corner local coordinates of corner nodes are inside element? does tri/quad mapping correct this afterwords? result seems to be right

    ![GP_trafo_triDuct_result](pics_docu/GP_trafo_triDuct_result.png) 

    <img src="pics_docu/GP_trafo_triDuct_DOF1.png" alt="GP_trafo_triDuct_DOF1" width="300" /> <img src="pics_docu/GP_trafo_triDuct_DOF2.png" alt="GP_trafo_triDuct_DOF2" width="300" /><img src="pics_docu/GP_trafo_triDuct_DOF3.png" alt="GP_trafo_triDuct_DOF3" width="300" /> 

  - [ ] ==field point analysis on continous nodes doesn't work anymore besides commenting out D > 0.04 --> fix by enabling singular Integration for corner nodes!==

  - [x] evaluate speed with Telles transformation
  
    ```python
    # main options
    testcase = 'ductQuadMeshLin.msh'
    eltype,radius =  'quad', 0.5
    plotMesh = False
    material = 'air'
    locationVeloBC, locationAdmBC = 'xMin', 'xMax' # chose from front/end/right/left/bottom/top/all/none
    evaluateFieldPoints, fpGeometry = False, '....stl' 
    exportResults, exportName = False, '...'
    evaluateAnalytic = False
    anaCoord, anaLocation, radius, maxRadius, numRadialPts, numTangentialPts  = 0, 'zMax', 0.5, 20*radius, 40, 1
    plotResults, plotCoord, plotLocation, constPlane = False, 0, 'zMax', 2
    ```
  ```
  speed:
  
    ​	**with Telles**
  
  ​	CPU times: user 18.5 s, sys: 441 ms, total: 18.9 s
  ​	Wall time: 18.6 s
  
    ​	**wO Telles**
  
  ​	CPU times: user 16.6 s, sys: 516 ms, total: 17.1 s
  ​	Wall time: 16.8 s
  
  ​	algorithm gets slower since polynom trafo needs to be done addionally!
  
  - [x] evaluate error with Telles transformation:
  
    ```python
    # main options
    testcase = 'ductQuadMeshLin.msh'
    eltype =  'quad'
    #radius = 0.5
    plotMesh = False
    material = 'air'
    locationVeloBC, locationAdmBC = 'xMin', 'xMax' # chose from xMin/xMax/yMin/yMax/zMin/zMax/all/none
    evaluateFieldPoints, fpGeometry = True, '....stl' 
    exportResults, exportName = False, '...'
    evaluateAnalytic = True
    evaluateError = True
    anaCoord, anaLocation,   = 0, 'yMax' 
    #maxRadius, numRadialPts, numTangentialPts = 20*radius, 40, 1
    plotResults, plotCoord, plotLocation, constPlane = False, 0, 'yMax', 2
  ```
  **direct comparison error norm w/o and w Tellen trafo for 100Hz**	
  
  <img src="pics_docu/relErrorComparisonBarWithBreaks_duct_100Hz.png" alt="relErrorComparisonBarWithBreaks_duct_100Hz" width="400" /> <img src="pics_docu/absErrorComparisonBarWithBreaks_duct_100Hz.png" alt="absErrorComparisonBarWithBreaks_duct_100Hz" width="400" />
  
  nearly no difference, because discretization error is much larger than integration error (direct solver must be used, otherwise error will be according to iterative solver tolerance!)
  
    **relative comparison for 100 Hz:**
  
    ```python
    diffEpsValues = (np.array(epsValueswOT)-np.array(epsValueswT))/np.array(epsValueswOT)
  diffRelEpsValues = (np.array(epsRelValueswOT)-np.array(epsRelValueswT))/np.array(epsRelValueswOT)
    ```
  
  <img src="pics_docu/simpleErrorBar_Diff-3468339.png" alt="simpleErrorBar_Diff" width="400" /> <img src="pics_docu/simpleRelErrorBar_Diff-3468339.png" alt="simpleRelErrorBar_Diff" width="400" />
  
  doubling the GP number has nearly same effect than using poly trafo!
  
  ==for quad structure error increases through trafo?==
  
  
  
    **direct and relative comparison for tri duct with FP sample in middle for 50-500 Hz**
  
    ```python
  numFP, FPcoord = createCartesianFieldPointLine(evalCoord,anaCoord,discMesh['nodes'])
    ```
  
    <img src="pics_docu/image-20201022155013493.png" alt="image-20201022155013493" width="800" />	


```python
if evaluateError:
    eps, epsRel = boundaryError(p_analytic_array,p_fp_array,2) #p_array[evalIdx,:]
    print("Absolute and relative L2 error: "+ str(eps)+", "+str(epsRel)) 
    errorPlot(conf['freqList'],eps,epsRel)

figA, (axA,axB) = pyplot.subplots(nrows=2, figsize=(9, 6))
axA.plot(freqList,epsRel-epsRelTelles,'k')
axA.set_title('Difference in error 2-Norm of acoustic pressure',fontsize = fs)
axA.set_ylabel('relative error',fontsize = fs)
axA.legend(['wO - with trafo'])
axB.plot(freqList,eps-epsTelles,'k')
axB.set_xlabel('frequency [Hz]',fontsize = fs)
axB.set_ylabel('absolute error',fontsize = fs)
pyplot.show()
```

<img src="pics_docu/errorMeasures_TellesTrafo_QuadTri_50To500Hz.png" alt="errorMeasures_TellesTrafo_QuadTri_50To500Hz" width="400" /> <img src="pics_docu/DiffErrorMeasures_TellesTrafo_QuadTri_50To500Hz.png" alt="DiffErrorMeasures_TellesTrafo_QuadTri_50To500Hz" width="400" />



- [ ] evalDecisionCriterion / gaussianPoints

  - identify corner nodes >> write function dependent on element order and type
  - calculate R as distance from singularity (CP) to corner nodes (is the formula really defined as distance to corner nodes?, GP not possible since not defined yet)
  - calculate different R for 3 directions x,y,z
  - take minimum distance Rmin to be safe
  - calculate different h for 2 directions eta1,eta2 in local space using the corner nodes
  - calculate different D1/D2 for both local directions
  - use D1/D2 to determine required GP on element
  - rewrite code (meshgrid) to handle different GP numbers in both local directions

- [ ] add handling of D < 0.05 (according to AKUSTA) to polynom trafo and numGP functions

  ```Fortran
  if (dehi < dehklein) then
  	r = 0.008d0
    write(10,*) 'WARNUNG !!! Polynomtransformation obwohl Kolloknoten zu nah am Element!'
  ```

- [ ] find better way of handling quasi-singularities due to too little distances between GP and FP (e.g. Taylor expansion like method from Wendland (mathematician) to handle quasi-singularity or something from Sladek und Sladek (singular integrals book 1998)

- [ ] read and, if suitable, implement "quadrature by expansion (QBX)", https://arxiv.org/abs/1805.06106, https://github.com/mattwala/gigaqbx-2d-paper-codeß

- [ ] enable usage of FP mesh + sampled points >> vtk export + analytical validation

- [ ] tidy up code

  - split main function, so that FP evaluation/analytic/plotting/export can be done independently in case an error occurs or something shell be changes (e.g. BCs)>> use root process to call single functions and hand over outputs
  - return main outputs/matrices of each function
  - put all configurations at the beginning of main or load as config file for different testcases (so that one doesn't have to go through the whole could to comment things out)

- [ ] check for forbidden variable names

  - r and p cause error while debugging

  - ```python
    import keyword
    def is_keyword_or_builtin(name):
      return keyword.iskeyword(name) or name in dir(__builtins__)
    ```

- [ ] enable usage of singular integration (polar trafo) for FPs which are positioned on element, e.g. center points

- [ ] implement Cauchy Principal Value Integral (=polar trafo) for 2 triangles and according integration routine for FPs on corners of element

  Sgard/Atalla 2015 FEM BEM:

  <img src="pics_docu/image-20200827144929842.png" alt="image-20200827144929842" width="400" /> 

- [ ] fix problem of not seeing typora picture on git

- [ ] implement mesh check (e.g. trimesh library) to check for holes, etc.

- [ ] check direction of normal vector by c, then adapt normal vector in case its wrong

  - check really hard to do
  - maybe with convexity check from trimesh library?
  - or just use c0 as indicator. If negative turn normal vector and recalculate

- [ ] test higher order elements (no dNi_mapped for triangle6 jet!)

- [ ] complete implementation of int/Ni/dNi/dNi_mapped for all element types

- [ ] check if smaller complex/floats can be used (instead of 128) to reduce time/memory

- [ ] try changing value of Y for analytical duct solution: If it doesn't work look into Akusta/send Steffen an example to check

- [ ] enable nodewise discretization of BCs

- [ ] translate tri duct mesh into same origin as quad mesh

- [ ] improve memory usage by using scipy sparse arrays 

- [ ] add zeroPlane option to duct plotting routines (partially done by using sphere plotting routines)

- [ ] write function to translate/rotate model (otherwise x/y/z as zero plane or top/bottom for BC application don't fit)

- [ ] source term integration

- [ ] handle scattering problem

- [ ] include burton miller/CHIEF/Dual surface method (compare all in student thesis)

- [ ] Hypersingularity treatment via Hadamard regularisation (in case we will use Burton Miller)

- [ ] include continous volume mesh as FP 

- [ ] include vtk handling into spyder

- [ ] include handling of different element types

- [ ] enable combining options from "right/left/top..." (np.concatenate((rBid,lBid..)))

- [ ] convergence study fo duct and sphere compared to analytical solution for boundary and domain values (FEM 3D mesh as fieldpoints) (accuracy should increase according to computational effort depending on DOFs)

  <img src="pics_docu/image-20200827162929210.jpg" alt="image-20200827162929210" width="200" /> 

  Marburg/Kaltenbacher 2018:

  <img src="pics_docu/image-20200903181536219.png" alt="image-20200903181536219" width="400" /> 

  

- [ ] try variational form of integral eq. from Hamdi/Pierce 1993 (pros: regularizes hyper-singular integrals, symmetric matrix system after discretization, improves accuracy of the integral formulation

- [ ] lossy BEM 

  - [ ] test it for metadiffusor/plane double cfk hoeycomb wall >> effects of finiite dimensions/comparisson to infinite periodicity approach
  - [ ] hybrid method with boundary layer impedance model
  - [ ] analyse low/high frequency difference for thermoviscous effective radius
  - [ ] test it for porous media sample (from MRT) and compare with JCA

- [ ] Fast Multipole

- [ ] GPU acceleration (github: c. cecka >> wavey) + GPU hardware proposal with NVIDIA

- [ ] FSI

- [ ] supervise student theses

  <img src="pics_docu/lossyFMFSIBEM_projectPlan-4687466.svg" alt="lossyFMFSIBEM_projectPlan" width="800" /> 



