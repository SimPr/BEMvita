# Lossy FM BEM Code

### Conventions

1. uses time harmonic ansatz exp(-ikx) for inward traveling and exp(ikx) for outward traveling wave (right like this?)

2. normal vectors always pointing into complementary domain



## Done:

- clarify how to calc memory usage of matrices: n x n x 128 bit /8 byte/bit * 10^-9 Giga byte/byte

- include continous boundary and domain 2D mesh as field points - done

- how to properly visualize discontinous boundary solution >> idea: use cont mesh nodes as fieldpoints (results wrong by factor 2 or 4 >> field point analysis must include integral free term calculation c(y)*p(y) = ... )

  ![image-20200827152915997](file:///Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827152915997.png?lastModify=1598626071)

  Fig.: duct with linear quadrilateral/triangle elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, 1. exterior problem, 2./4. interior problem with fieldpoints on continous nodes of quad/tri elements, 3. interior problem with fieldpoints on centerpoint of quad element

  ![image-20200828112013445](file:///Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828112013445.png?lastModify=1598626071)

  Fig.: sphere with linear triangle elements, 100 Hz, 0.1 m/s, right: interior problem with fieldpoints at boundary and inside domain, excitation at front, characteristic impedance on all elements, left: exterior problem with fieldpoints at boundary and outside domain, sound hard, excitation in all disc nodes

  ![image-20200828162018126](file:///Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828162018126.png?lastModify=1598626071)



![ductIntQuad100Hz0001mPs_FPatCenter](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/ductIntQuad100Hz0001mPs_FPatCenter-8626522.png)



![ductIntQuad100Hz0001mPs_FP](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/ductIntQuad100Hz0001mPs_FP-8626522.png)

![ductIntTri100Hz0001mPs_FP](file:///Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/ductIntTri100Hz0001mPs_FP.png?lastModify=1598626071)

![ductIntQuad100Hz0001mPs_FP001fromBound](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/ductIntQuad100Hz0001mPs_FP001fromBound-8626522.png)

Marburg/Kaltenbacher 2018

<img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827145317012.png" alt="image-20200827145317012" style="zoom:90%;" />

- delete considerLosses query --> extra branch for lossy implementation

- add "none" as option for boundary conditions

- create duct int ext meshes 

- Fig.: duct with linear quadrilateral elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, back: exterior problem with fieldpoints outside duct, front: interior problem with fieldpoints inside

  ![image-20200901201107177](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200901201107177.png)

- adapt Daniels plotting routine to visualize normal/tangential vectors

  ![sphereCoarse_contMesh](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/sphereCoarse_contMesh.png)

  ![sphereCoarse_discMesh](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/sphereCoarse_discMesh.png)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200907180501407.png" alt="image-20200907180501407"  />

  ![image-20200907180534036](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200907180534036.png)

  

- clarify: Whats difference between 2D/3D anayltical solution of sphere? 2D is cylinder

- implement analytic solution of pulsating sphere + according plotting routine. Clarify why formula from OpenBEM/Marbug2018 does not work but the one from Wu?

  Wu 2000:

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200903174922796.png" alt="image-20200903174922796"  />

  -> abs(p(r=R)) same as formula 129 from Marburg 

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200903175203056.png" alt="image-20200903175203056" style="zoom: 50%;" />

  Marburg/Kaltenbacher 2018

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828181615752.png" alt="image-20200828181615752" style="zoom:50%;" />

  ​																												...

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828181530122.png" alt="image-20200828181530122" style="zoom:50%;" />

-> formula 130 only for scattering problem with incident pressure and not for radiation problem with vr as exitation! (Exp. incident pressure field: Man hat irgendwo eine oder mehrere weitere Quellen im Gebiet , die ein Schallfeld emittieren. Meistens stammen inzidente Schallfelder von einfachen Elementarstrahlern oder sind ebene Schallwellen. In Gegensatz zu einem Abstrahlproblem, bei dem man eine Oberflächenschnelle vorgibt, ist man bei einem Streuproblem daran interessiert, wie ein inzidentes Schallfeld an einem Streukörper gestreut wird (natürlich kann auch gleichzeitig Abstrahlung und Streuung passieren: Siehe eine Platte, die durch einen Lausprecher angeregt schwingt und dann selber dadurch auch wieder Schall abstrahlt). Beim Streuproblem ist das inzidente Schallfeld quasi die rechte Seite, und die dazugehörigen Druckwerte an den Knoten entsprechen dann dem Schalldruck, den die inzidente Schallquelle im Freifeld erzeugen würde (also ohne Streukörper).)

- create coarse/fine boundary meshes for car and airplane cabin

- Implment and validate exterior domain solution (same results for duct as COMSOL)

  ![ductExt100Hz0001mPs_lineFP](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/ductExt100Hz0001mPs_lineFP.png)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828184624596.png" alt="image-20200828184624596" style="zoom: 40%;" />

- install pip packages in anaconda (https://stackoverflow.com/questions/41060382/using-pip-to-install-packages-to-anaconda-environment,https://docs.anaconda.com/anaconda/user-guide/tasks/integration/python-path/):

  - Run `conda create -n venv_name` and `source activate venv_name`, where `venv_name` is the name of your virtual environment. 
  - Run `conda install pip`. This will install pip to your venv directory. 
  - Find your anaconda directory, and find the actual venv folder. It should be somewhere like `/anaconda/envs/venv_name/`. 
  - Install new packages by doing `/anaconda/envs/venv_name/bin/pip install package_name`.

- use python profiler to determine speed bottleneck >> cProfile (https://docs.python.org/3.4/library/profile.html#module-profile) + visualisation (https://jiffyclub.github.io/snakeviz/, https://github.com/nschloe/tuna)

  - run from working directory in terminal >> python -mcProfile -o program.prof main.py 'ductQuadMeshLin.msh'

    or from spyder >> cProfile.run("main('testcase')",filename='BEMpyStats')

  - visualize from terminal >> snakeviz program.prof or >>tuna program.prof (not sure if this can be done within spyder)

  - alternative: use spyder internal profiler

- speed up code ...

  - by using numba (https://numba.pydata.org, https://www.youtube.com/watch?v=x58W9A2lnQc&t=622s)

    - numba cannot handle dictionaries and list comprehension -> use if/elif/else and numpy arrays
    - first executation always takes longer due to precompilations
    - check improvement with %time main()
    - from numba import jit, njit, vectorize
      - apply on shape/int functions
      - apply on functions for local coordinates
      - apply on kernel functions except integrations routines and matrix assembly
      - problem: compilation fails if input arrays are of different size (different number of gauss points depending on element, if integration is done without loops)

  - by avoiding loops:

    - eliminate 1 gauss loop by calculating weights and GP coords as all combinations of 1D arrays (using np.meshgrid) + create function for gauss point generation
    - ##calculate relative distances from cp to el and GP number all at once
    - ##perform sing check for all cps at once
    - ##save arrays with weights and etas for all possible num GPs to following shape/int functions

  - by avoiding code execution where not necessary

    - only perform singularity check if singularity not found yet
    - ##only import right shape/int/local coord functions

  - by avoiding dictionaries / if lists

    - ##avoid accessing dictionaries for disc/contMesh and conf within loops --> turn conf into text file to import in all modules

  - to do: 

    push single GP loop solution

    correct g_el,h_e,c_el initialization

    eliminate GP loop in sing integration

    change int/shape func to be transposed and 2D 

    create singleDOF functions for readmesh routine (later on eliminate loops here as well)

    check int/shape func for correctness (entries with only scalar values, array multiplications)

    enable complilation again

## To be discussed:

- what is influenced by normal vector direction and sign of time harmonic ansatz? 
  - fundamental solution (+ikr for neg. harmonic ansatz and -ikr for pos. ansatz)
  - derivation of fundamental solution -> G matrix
  - boundary condition (time derivation of euler eq.)
- Does node numbering vary for int and ext problems? 
  - no
- how to check direction of normal vector within code?  (ex. sphere mesh DTU and own c=+-0.5) 
  - not clear how to check, Steffen uses Ansys meshes with extra column for node numbering direction on element (0 for anticlockwise, 1 for clockwise) -> for wrong direction nodal vector needs to be multiplied with -1 while rest of calculation stays the same (not equal to calculation of exterior problem)

- Does v have to change sign depending on where it is applied?
  - normally yes but just dependend on direction of normal vector, not on coordinate system

- difference of real part sign compared to comsol/openBEM solution? 

  - why does implementation of c0 (+= for interior and 1-c0 for exterior) differ from book formualtion? 
    - on left side there is an - missing?

  - Why is analytical duct solution also wrong? 
    - both solutions are valid, there is no wrong or right, since complex number is just concept to solve pde -> conventation just must be followed throughout the whole code (Wu uses pos. time harmonic ansatz, OpenBEM/Comsol uses normal vector pointing inside domain)

  - minus v changes real and imag
    - jep

  - minus Y only works for duct
    - no physical meaning in this

  - maybe due to wrong node numbering direction, but J=t2xt1 makes formulation of c0 for int and ext problem right but produces nearly zero results

    - for treatment of wrong numbering see above

    <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/sphereExt100Hz0001mPs_lineFPAN_Wu_wrongReal.png" alt="sphereExt100Hz0001mPs_lineFPAN_Wu_wrongReal" style="zoom: 67%;" />

- how to change alpha dependend on order of polynomials/ frequency dependency

  - dependency of alpha written in marburg/schneider 2003

- freq. dependend admittance required?

  - no

- integral free term c nearly 1 for fieldpoints in interior domain + nearly 0 for exterior domain >> solution can't be divided by c0 if clipped plane is used, because some nodes will probably be outside domain (ex. Int Sphere) >> use library for checking position of fp relative to mesh (trimesh, also checks for holes!)

  - Steffen uses c0 as indicator wheather nodes needs to be removed or node (same problem apears for CHIEF method)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828122933773.png" alt="image-20200828122933773" style="zoom: 50%;" />

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828164802172.png" alt="image-20200828164802172" style="zoom: 50%;" />

- how to treat nearly singular integrals for fieldpoints on elements (polartrafo with 2 triangles?)

  Sgard/Atalla 2015 FEM BEM:

  - could be done (Steffen was not convinced?)

  ![image-20200827144929842](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827144929842.png)

- can integration order differ from element order (since integration function is shape func of disc nodes)? Or is int order determined by gauss point no? Different order of continous/discontinous mesh possible?

  Marburg/Kaltenbacher 2018

  	- integration order determined by number of physical nodes (discontinous mesh) -> yes different order for cont/disc mesh (~ element/integration order) possible
  	- gauss point number gives us interpolation order

  ![image-20200827145615975](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827145615975.png)

- why does increasing no. of gauss points helps for small distances between cp and sp on other element (distances become even smaller??) >> why below a certain distance mesh should be refined? what to do below D<0.05 (Telles1987 doesn't cover it?)? 

  - gauss interpolation hax exponential convergence, higher order makes it converge faster (but not too hugh since only 16 decimals are considered)
  - Feldpunktauswertung nah am Rand erzeugt falsche Ergebnisse wegen c0 Sprung -> maybe try  Taylor expansion like method from Wendland (mathematician), Steffen never tried
  - Telles method straight forward implementation from formula -> evtl. andere Transformation (polar?) Sladek und Sladek (singular integrals book 1998)

  Marburg/Kaltenbacher 2018

  ![image-20200827150035584](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827150035584.png)

  ![image-20200827150156990](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827150156990.png)

- why do we differentiate between small integration distance between elements and on same element (essential the same??)?

  - ??

- Is non-uniqueness treatment required? If yes, which method to chose. Burton Miller (>>hypersingular integrals >> how to implement hadamard regularisation)/CHIEF/dual surface method (adequat chief problem)? How to approximate non-unique frequency by hand?

  - hand approximation only possible for simple geometries (ask Koji how to calculate that)

- variational form of integral eq. from Hamdi/Pierce 1993 same as hadamard regularisation for hypersingular integrals?

  - no, method from Hamdi/Pierce is Galerkin based

- why does analytic duct solution doesn't work if Y!=1/rho*c? Why does it produce same wrong sign of real acoustic pressure than code?

  - it should work (try again, maybe look into Akusta and if not, send Steffen an example to check)

- nodewise discretization of Y: already implemented or does formulation change?

  Marburg/Kaltenbacher 2018 

  - for continous elements nodewise discretization causes off diagonal entries
  - Steffen wasn't sure if same happens for disc elements (block matrices)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200901115452989.png" alt="image-20200901115452989" style="zoom: 50%;" />

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200901115549817.png" alt="image-20200901115549817" style="zoom:50%;" />

- why row sum should be nearly 0 for 100 Hz? (only for duct?)

  Marburg/Kaltenbacher 2018

  ![image-20200903155703093](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200903155703093.png)

- why do we use discontinous meshes? 

  - Burton Miller possible
  - unique normal vector (higher order elements flatten the geometry, but on edges, e.g. from duct, problem remains
  - higher precision (Steffens paper)

- when to use higher oder elements?

  - for disc elements linear already give us accurate results

- why do we use isoparametric concept? (only useful if elements are deformed?)

  - ??

- how to include source terms

  - split in incident and scattered pressure, be aware of correct sign of plane wave
  - monopole sources more complicated?
  - ask Koji

- What's 0th, 1st order solution (pulsating sphere vibrating on its 0th/1st order mode)?

  - ??

## To do:

- ##fix problem of not seeing typora picture on git
- ##check direction of normal vector by c, than adapt normal vector in case its wrong
- ##test quadratic elements
- ##check if smaller complex/floats can be used (instead of 128) to reduce time/memory
- ##translate tri duct mesh into same origin as quad mesh
- ##implement mesh check (e.g. trimesh library) to check for holes and fieldpoints, which are outside considered domain >> adapt fieldpoint calculation (p_fp/c0 not possible if c0 at some nodes ~0)

- ##test code for car cabin

- ##restructure main script into function calls (partially done)

- accelerate code by elimating for loops (based on Kirkup python git code)

- improve memory usage by using scipy sparse arrays 

- ##add zeroPlane option to duct plotting routines (partially done by using sphere plotting routines)

- ##source term integration

- handle scattering problem

- include burton miller/CHIEF/Dual surface method (compare all in student thesis)

- ##Cauchy Principal Value Integral (=polar trafo) for 2 triangles

- ##further adaptive gauss point scheme from Telles1987

- Hypersingularity treatment via Hadamard regularisation (in case we will use Burton Miller)

- include continous volume mesh as field points 

- ##include vtk handling into spyder

- nodewise discretization of Y

- ##extract domains for boundary conditions from input mesh

- include handling of different element types

- ##enable combining options from "right/left/top..." (np.concatenate((rBid,lBid..)))

- convergence study fo duct and sphere compared to analytical solution for boundary and domain values (FEM 3D mesh as fieldpoints) (accuracy should increase according to computational effort depending on DOFs)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827162929210.jpg" alt="image-20200827162929210" style="zoom:20%;" />

  Marburg/Kaltenbacher 2018:

  ![image-20200903181536219](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200903181536219.png)

  

- lossy BEM

- Fast Multipole

- FSI

- EVP

- GPU acceleration (numba ccecka wavey) + GPU Antrag mit NVIDIA

- try variational form of integral eq. from Hamdi/Pierce 1993 (pros: regularizes hyper-singular integrals, symmetric matrix system after discretization, improves accuracy of the integral formulation) 

HIWI?

