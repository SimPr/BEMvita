# Lossy FM BEM Code

## Done:

- include continous boundary and domain 2D mesh as field points - done

- how to properly visualize discontinous boundary solution >> idea: use cont mesh nodes as fieldpoints (results wrong by factor 2 or 4 >> field point analysis must include integral free term calculation c(y)*p(y) = ... )

  ![image-20200827152915997](file:///Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827152915997.png?lastModify=1598626071)

  Fig.: duct with linear quadrilateral/triangle elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, 1. exterior problem, 2./4. interior problem with fieldpoints on continous nodes of quad/tri elements, 3. interior problem with fieldpoints on centerpoint of quad element

  ![image-20200828112013445](file:///Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828112013445.png?lastModify=1598626071)

  Fig.: duct with linear quadrilateral elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, back: exterior problem with fieldpoints outside duct, front: interior problem with fieldpoints inside

  ![image-20200901201107177](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200901201107177.png)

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
- duct int ext meshes erzeugen

## To be discussed:

- how to include source terms

- exterior problem formulation: right like this?  (same results for duct as COMSOL)

  ![ductExt100Hz0001mPs_lineFP](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/ductExt100Hz0001mPs_lineFP.png)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828184624596.png" alt="image-20200828184624596" style="zoom: 40%;" />

- how to check direction of normal vector within code/what is influenced by convention (ex. sphere mesh DTU and own c=+-0.5, anticlockwise node numbering?)

- difference of real part sign compared to comsol/openBEM solution (neg. admittance)

- how to change alpha dependend on order of polynomials/ frequency dependency

- freq. dependend admittance required?

- integral free term c nearly 1 for fieldpoints in interior domain + nearly 0 for exterior domain >> solution can't be divided by c0 if clipped plane is used, because some nodes will probably be outside domain (ex. Int Sphere) >> use library for checking position of fp relative to mesh (trimesh, also checks for holes!)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828122933773.png" alt="image-20200828122933773" style="zoom: 50%;" />

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828164802172.png" alt="image-20200828164802172" style="zoom: 50%;" />

- how to treat nearly singular integrals for fieldpoints on elements (polartrafo with 2 triangles?)

  Sgard/Atalla 2015 FEM BEM:

  ![image-20200827144929842](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827144929842.png)

- can integration order differ from element order (since integration function is shape func of disc nodes)? Or is int order determined by gauss point no? Different order of continous/discontinous mesh possible?

  Marburg/Kaltenbacher 2018

  ![image-20200827145615975](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827145615975.png)

- why do we use discontinous meshes? (Burton Miller + unique normal vector? Why not just higher order elements?)

- when to use higher oder elements?

- why do we use isoparametric concept? (only useful if elements are deformed?)

- analytic solution of pulsating sphere (different for 2d (cylinder?) and 3D? What's 0th, 1st order solution?

  Marburg/Kaltenbacher 2018

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828181615752.png" alt="image-20200828181615752" style="zoom:50%;" />

  ​																												...

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200828181530122.png" alt="image-20200828181530122" style="zoom:50%;" />

- why does increasing no. of gauss points helps for small distances between cp and sp on other element (distances become even smaller??) >> why below a certain distance mesh should be refined? what to do below D<0.05 (Telles1987 doesn't cover it?)?

  Marburg/Kaltenbacher 2018

  ![image-20200827150035584](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827150035584.png)

  ![image-20200827150156990](/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827150156990.png)

- why do we differentiate between small integration distance between elements and on same element (essential the same??)?

- Is non-uniqueness treatment required? If yes, which method to chose. Burton Miller (>>hypersingular integrals >> how to implement hadamard regularisation)/CHIEF/dual surface method (adequat chief problem)? 

- How to approximate non-unique frequency by hand?

- variational form of integral eq. from Hamdi/Pierce 1993 same as hadamard regularisation for hypersingular integrals?

- nodewise discretization of Y: already implemented or does formulation change?

  Marburg/Kaltenbacher 2018

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200901115452989.png" alt="image-20200901115452989" style="zoom: 50%;" />

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200901115549817.png" alt="image-20200901115549817" style="zoom:50%;" />

- why row sum should be nearly 0 for 100 Hz? (only for duct?)

## To do:

- ##translate tri duct mesh into same origin as quad mesh
- ##implement mesh check (e.g. trimesh library) to check for holes and fieldpoints, which are outside considered domain >> adapt fieldpoint calculation (p_fp/c0 not possible if c0 at some nodes ~0)

- ##test code for car cabin

- ##restructure main script into function calls (partially done)

- accelerate code by elimating for loops (based on Kirkup python git code)

- improve memory usage by using scipy sparse arrays 

- ##implement analytic solution sphere + according plotting routine for numerical solution (surface pressure already correct)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/sphereExt100Hz01mPs_lineFP.png" alt="sphereExt100Hz01mPs_lineFP" style="zoom: 67%;" />

- ##add zeroPlane option to duct plotting routines (partially done by using sphere plotting routines)

- ##source term integration

- include burton miller/CHIEF/Dual surface method (compare all in student thesis)

- ##Cauchy Principal Value Integral (=polar trafo) for 2 triangles

- ##further adaptive gauss point scheme from Telles1987

- Hypersingularity treatment via Hadamard regularisation (in case we will use Burton Miller)

- include continous volume mesh as field points 

- ##include vtk handling into spyder

- nodewise discretization of Y

- ##extract domains for boundary conditions from input mesh

- include handling of different element types

- ##enable combining options from "right/left/top..." (#np.concatenate((rBid,lBid,fBid,eBid,bBid,tBid)))

- convergence study fo duct and sphere compared to analytical solution for boundary and domain values (FEM 3D mesh as fieldpoints) (accuracy should increase according to computational effort depending on DOFs)

  <img src="/Users/simonep/Documents/Arbeit/BEMCode/BEMpy/pics_docu/image-20200827162929210.jpg" alt="image-20200827162929210" style="zoom:20%;" />

- lossy BEM

- Fast Multipole

- FSI

- EVP

- GPU acceleration (numba ccecka wavey) + GPU Antrag mit NVIDIA

- try variational form of integral eq. from Hamdi/Pierce 1993 (pros: regularizes hyper-singular integrals, symmetric matrix system after discretization, improves accuracy of the integral formulation) 

HIWI?

