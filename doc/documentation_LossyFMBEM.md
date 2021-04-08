Installation

## Python packages

Development was done in Spyder IDE from Anaconda3 or Miniconda3.

Code written in Python 3.8. 

Required packages:

always available

- os
- sys

conda install ...

- pip
- numpy
- matplotlib
- scipy
- numba
- seaborn
- snakeviz

pip install ...

- tuna
- mpl_toolkits
- pyevtk
- meshio
- trimesh
- plotinpy

## Programs / environments

### Anaconda/ParaView/Gmsh/Typora

- conda environments (https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)

  - `conda create -n myenv python=3.8`
  - `conda activate myenv`

  - `conda config --set auto_activate_base false` (prevent activating base env, https://stackoverflow.com/questions/54429210/how-do-i-prevent-conda-from-activating-the-base-environment-by-default)
  - `conda install spyder jupyter-notebook anaconda-navigator`

- pip package installation in anaconda

  https://stackoverflow.com/questions/41060382/using-pip-to-install-packages-to-anaconda-environment

  https://docs.anaconda.com/anaconda/user-guide/tasks/integration/python-path/

  - Run `conda create -n venv_name` and `source activate venv_name`, where `venv_name` is the name of your virtual environment. 
  - Run `conda install pip`. This will install pip to your venv directory. 
  - Find your anaconda directory, and find the actual venv folder using `which python`. It should be somewhere like `/anaconda/envs/venv_name/`. 
  - Install new packages by doing `/anaconda/envs/venv_name/bin/pip install package_name`.

- How to export gmsh with physical groups (for BCs)

  - load geometry/mesh file with entities (COMSOL export with domains!) boundary surface can only be selected as a whole
  - save all non .msh files as msh first
  - reopen >> geometry >> physical groups >> add >> surface >> click on surface >> chose name and numbering >> click "e"
  - export as ascii 2 with "save all elements" checked (creates file without name)
  - rename file as name.msh

- use python profiler to determine speed bottleneck >> cProfile (https://docs.python.org/3.4/library/profile.html#module-profile) + visualisation https://jiffyclub.github.io/snakeviz/, https://github.com/nschloe/tuna)

  - run from working directory in terminal `python -mcProfile -o NAME.prof main.py 'NAME.msh'`

    or from spyder `cProfile.run("main('NAME.msh')")`

  - visualize from terminal `snakeviz NAME.prof` or `tuna NAME.prof` (not sure if this can be done within spyder)

  - alternative: use spyder internal profiler

- check speed improvement inside spyder 

  `from mainDuct import BEM3D`

  `%time BEM3D()`

- change matplotlib backend for opening figures while running code from terminal

  ```python
  # look up which backends are available (configured in matplotlibrc)
  # to get path of matplotlibrc:
  import matplotlib
  print(matplotlib.matplotlib_fname())
  # possible backends: MacOSX Qt5Agg Gtk3Agg TkAgg WxAgg Agg Qt5Cairo GTK3Cairo TkCairo WxCairo Cairo
  print("Matplotlib backend: ", pyplot.get_backend()) 
  pyplot.switch_backend('TkAgg') 
  ```

- numba package for speed improvement (https://numba.pydata.org, https://www.youtube.com/watch?v=x58W9A2lnQc&t=622s)

  from numba import jit, njit, vectorize

  - numba cannot handle dictionaries and list comprehension -> use if/elif/else and numpy arrays
  - first executation always takes longer due to precompilations
  - `from numba import jit, njit, vectorize`

- export point clouds to ParaView

  https://vtk.org/Wiki/VTK/Writing_VTK_files_using_python

  ```python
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

- see pictures from markdown file in git with proper size

  - include them with local reference path (Typora >> preferences >> image >> "./pics_docu")

  - make sure pictures get copied to local ref automatically

  - upload local ref to git as well

  - determine width of pictures

    example:  <img src="pics_docu/picName.png" alt="picName" width="600" />

### Git

- some useful git commands:

  `git remote` (prints all remotes, if there are none prints nothing)

  `git remote add origin ../remote` <name> <url> (normally online url, here: new folder created to simulate remote machine that holds source code)

  `git push origin master:master` <remote> <local branch>:<remote branch> (send local changes to remote)

  `git branch --set-upstream-to=origin/master` (tracks changes of remote branch)

  `git init --bare` (initialize local repository)

  `git clone ./remote demo2` <url> <folder name> (initialize local repository from other origin)

  `git clone —shallow` (clones just latest version without history)

  `git status ` (see all modifications)

  `git add -A` (add all changed files)

  `git add -p myfile.py` (interactive mode of add to chose changes you want to include, split s, yes y, no n etc.)

  `git commit -m 'message'` (short form for message to avoid going into editor)

  `git push` (push changes to orgin)

  `git pull` (update local repo branch from origin)

  `git diff--cached` (chose difference of for commiting chosen changes)

  `git checkout branch` (switch to other branch)

  `git checkout -b newBranch` (create new branch and switch to it)

  `git branch -d branch` (delete branch)

  `git rebase master`(rebase current branch onto last master commit)

  `git log --all --graph --decorate --oneline`

  `git checkout commitHash` (prefix of hash sufficient, change state of wd to status of prior commit)

  `git reset commitHash` (reset current branch to status of commit)

  `git diff commitHash HEAD myfile.py`(compute difference to last snapshot/with respect to HEAD or, if given, to defined hash)

  `git branch -vv` (list branches with some additional info)

  `git blame myfile.py` (who did what)

- clone branch on Linux VM:

  - delete folder if already existent
  - navigate into working directory
  - type `git clone https://gitlab.lrz.de/ge82qer/lossyfmbem.git`
  - enter LRZ gitLab username and PW-

- git ignore files that will not be shown by git status as new not added files in dir

  `nano ~/.gitignore`  include e.g. DS_Store or *.o

- merging (https://git-scm.com/book/en/v2/Git-Branching-Basic-Branching-and-Merging) >> creates merge commit, if no commit required do rebase

  1. push local commits to branches
  2. create a merge request on GitLab, e.g. merge feature branch into master (enable delete old branch) (https://docs.gitlab.com/ee/user/project/merge_requests/)
  3. approve merge request online
  4. pull changes to local repo

- undo a false rebase (https://stackoverflow.com/questions/134882/undoing-a-git-rebase)

  The easiest way would be to find the head commit of the branch as it was immediately before the rebase started in the reflog (https://git-scm.com/docs/git-reflog)

  `git reflog`

  and to reset the current branch to it (with the usual caveats about being absolutely sure before reseting with the `--hard` option).

  Suppose the old commit was `HEAD@{5}` in the ref log:

  `git reset --hard HEAD@{5}`

- commit changes to other branch

  `git stash`

  `git checkout otherbranch`

  `git stash pop`

- cherry picking (https://git-scm.com/docs/git-cherry-pick)

  example:

  `git cherry-pick master~4 master~2` apply the changes introduced by the fifth and third last commits pointed to by master and create 2 new commits with these changes

- revert merge push on master (https://stackoverflow.com/questions/7099833/how-to-revert-a-merge-commit-thats-already-pushed-to-remote-branch)

  - checkout the remote branch to local repo.
    `git checkout master`
  - copy the commit hash (i.e. id of the commit immediately before the wrong commit) from git log `git log -n5`
  - reset the branch to the commit hash copied in the previous step
    `git reset <commit-hash>`
  - run the `git status` to show all the changes that were part of the wrong commit.
  - simply run `git reset --hard` to revert all those changes.
  - force-push your local branch to remote and notice that your commit history is clean as it was before it got polluted (need to unprotect master branch before)
    `git push -f origin master`

### Wsl2 (Linux under Windows 10)

- activate wsl, set wsl2 as default, install ubuntu (https://docs.microsoft.com/en-us/windows/wsl/install-win10)
- install anaconda, spyder and jupyter-notebook in wsl2 terminal (https://medium.com/@macasaetjohn/setting-up-a-spyder-environment-with-wsl-bb83716a44f3)
- install oh-my-zsh, zsh-autosuggestions (https://github.com/zsh-users/zsh-autosuggestions) and fzf (https://github.com/junegunn/fzf)
- customize terminal appearance to see git repos etc. (https://blog.nillsf.com/index.php/2020/02/17/setting-up-wsl2-windows-terminal-and-oh-my-zsh/)
- include conda installation into zsh (https://medium.com/@sumitmenon/how-to-get-anaconda-to-work-with-oh-my-zsh-on-mac-os-x-7c1c7247d896)
- set default windows browser for wsl to open jupyter-notebooks or snakeviz/tuna perfomance reports from terminal 
- install VcXsrv
  - write display output IP into .zsh `nano ./zshrc`and disable firewall for VcXsrv (https://github.com/QMonkey/wsl-tutorial/issues/11)
  - treat blurry fonts by configurating scaling (https://superuser.com/questions/1370361/blurry-fonts-on-using-windows-default-scaling-with-wsl-gui-applications-hidpi)
  - launch XLaunch
  - choose "Multiple Windows" and Display number "0"
  - select "start no client"
  - enable "Clipboard", "Native opengl" and "Disable access control"

<img src="pics_docu/image-20210305155958450.png" alt="image-20210305155958450" width="400" />

- install Docker (https://docs.docker.com/docker-for-windows/wsl/)
  - trouble shooting if code doesn't run in docker on wsl
    - `htop -d 1` check running processes
    - `docker system prune -a` delete existing docker containers
    - `sudo hwclock --hctosys` update wall clock time of Linux subsystem (there is an wsl issue, fixable by using https://github.com/stuartleeks/wsl-clock)
- access Linux files (https://www.howtogeek.com/426749/how-to-access-your-linux-wsl-files-in-windows-10/)
- GPU parallelization (https://docs.nvidia.com/cuda/wsl-user-guide/index.html, https://ubuntu.com/blog/getting-started-with-cuda-on-ubuntu-on-wsl-2)

# General conventions

1. Time harmonic ansatz exp(-ikx) for inward traveling and exp(ikx) for outward traveling wave
2. Normal vectors always pointing into complementary domain

CP: collocation point (receiver point/for FP calculation source point)

GP: gaussian point (source points)

FP: field point

BC: boundary conditions

# Theory

## Discussed

### Physics (isentropic and lossy)

- different formats of Navier Stokes Eq.

  <img src="pics_docu/IMG_1047.JPG" alt="IMG_1047" width="200"/> 

- fluid properties and units for lossy formulation

  <img src="pics_docu/IMG_1048.JPG" alt="IMG_1048" width="200" /> 

- difference between 2D/3D anayltical solution of sphere >> 2D is cylinder

  


### BEM (formulation and resolved implementation issues)

- calculate memory usage of matrices: n x n x 128 bit /8 byte/bit * 10^-9 Giga byte/byte

- derivation of BEM matrices

  <img src="pics_docu/IMG_1060 2.JPG" alt="IMG_1060 2" width="200" /> <img src="pics_docu/IMG_1061 2.JPG" alt="IMG_1061 2" width="200" /> <img src="pics_docu/IMG_1062 2.JPG" alt="IMG_1062 2" width="200" /> <img src="pics_docu/IMG_1065.JPG" alt="IMG_1065" width="200" /> <img src="pics_docu/IMG_1066.JPG" alt="IMG_1066" width="200" />

- turning continous geometry into discontinous physical mesh using isoparametric concept

  <img src="pics_docu/IMG_1045 2.JPG" alt="IMG_1045 2" width="200" /> <img src="pics_docu/IMG_1046.JPG" alt="IMG_1046" width="200" />

- jacobian, normal and tangential vectors according to Wu S. 53

  <img src="pics_docu/IMG_1044.JPG" alt="IMG_1044" width="200" /> 

- shape/basis/integration/test functions

  <img src="pics_docu/image-20201002133155433.png" alt="image-20201002133155433" width="400" /> 

  <img src="pics_docu/IMG_1049.JPG" alt="IMG_1049" width="200" /> <img src="pics_docu/IMG_1050.JPG" alt="IMG_1050" width="200" /> <img src="pics_docu/IMG_1051.JPG" alt="IMG_1051" width="200" /> 

- normal derivations of r and G

  <img src="pics_docu/IMG_1053 2.JPG" alt="IMG_1053 2" width="200" /> 

- analytical duct solution and how it simplifies for certain BC

  <img src="pics_docu/IMG_1054.JPG" alt="IMG_1054" width="200" /> 

- polar transformation

  <img src="pics_docu/IMG_1056.jpg" alt="IMG_1056" width="300" /> <img src="pics_docu/IMG_1057.jpg" alt="IMG_1057" width="300" /> <img src="pics_docu/IMG_1058.jpg" alt="IMG_1058" width="200" />

- jacobians for polar transformation

  <img src="pics_docu/derivJdetSingInt.png" alt="derivJdetSingInt" width="400" /> 

  We substitute the cartesian unknowns eta1/2 from the integration kernel by the two unknowns rho/theta. Further we substitute the deta1 deta2 by J1 dRho dTheta and the bounds of the integral by rhoMin/rhoMax and thetaMin/thetaMax. So that’s the first transformation, from cartesian to polar, with J1 being rho.

  The problem is now that we actually do not solve the integral analytically within these newly defined bounds, but we use gaussian quadrature on the standard interval [-1,1]. So instead of continuously integrating over the whole element we evaluate the function at specific points, the gaussian points, and do a summation in the end. After the first transformation into polar coordinates we now have the problem, that our bounds are not suitable and, that we do not know where to sample the gaussian points on such a non-isoparametric triangle. So, we transform back into the cartesian quadrilateral coordinate system by substituting rho/theta with these functions depending on eta1/ eta2 and, at dRho dTheta with J2 dEta1 dEta2.

- FP evaluation

  <img src="pics_docu/IMG_1059.jpg" alt="IMG_1059" width="200" /> 

- triangle shape/int functions and mapping onto quad element

  <img src="pics_docu/IMG_1063-1639893.JPG" alt="IMG_1063" width="200" /> <img src="pics_docu/IMG_1064.JPG" alt="IMG_1064" width="200" />

  1. First we map from triangle gamma to quadrilateral eta for using the polar transformation >> etaTri and JdetTri are defined on the quad element then
     $$
     \eta_1 = \frac{\gamma_2-\gamma_1}{\gamma_2+\gamma_1}\\
     \eta_2 = 2(\gamma_1+\gamma_2)-1\\
     $$

  2. a. Now we can either map back to the triangle element and then calculate the Jacobian (shape function derivate) for the mapping from real to isoparametric triangular space with the standard triangle shape function derivate. But then we need to consider an extra Jacobian for the TriToQuad mapping since e.g. the determinant for the polar transformation was for quadrilateral elements.
     $$
     \gamma_1 = \frac{(1+\eta_1)(1-\eta_2)}{4}\\
     \gamma_2 = \frac{(1+\eta_1)(1+\eta_2)}{4}\\
     \boldsymbol{J}_{TriToQuad} =
     \begin{bmatrix}
     \frac{\partial \gamma_1}{\partial \eta_1} & \frac{\partial \gamma_1}{\partial \eta_2}\\
     \frac{\partial \gamma_2}{\partial \eta_1} & \frac{\partial \gamma_2}{\partial \eta_2}
     \end{bmatrix} = 
     \begin{bmatrix}
     \frac{1-\eta_2}{4} & \frac{-(1+\eta_1)}{4}\\
     \frac{1+\eta_2}{4} & \frac{1+\eta_1}{4}
     \end{bmatrix}\\
     \det(\boldsymbol{J}_{TriToQuad}) =  \frac{1+\eta_1}{8}\\
     \boldsymbol{J}_{LinTriIsomapping} =
     \begin{bmatrix}
     \frac{\partial N_1(\gamma)}{\partial \gamma_1} & \frac{\partial N_1(\gamma)}{\partial \gamma_2}\\
     \frac{\partial N_2(\gamma)}{\partial \gamma_1} & \frac{\partial N_2(\gamma)}{\partial \gamma_2}\\
     \frac{\partial N_3(\gamma)}{\partial \gamma_1} & \frac{\partial N_3(\gamma)}{\partial \gamma_2}
     \end{bmatrix} = 
     \begin{bmatrix}
     -1 & -1 \\
     1 & 0 \\
     0 & 1
     \end{bmatrix}\\
     \det(\boldsymbol{J}_{LinTriIsomapping}) =  \left\lVert J[:,0] \times J[:,1]\right\rVert_2  = \left\lVert \begin{pmatrix}
     1\\1\\1
     \end{pmatrix} \right\rVert_2 = \sqrt{1^2+1^2+1^2} = \sqrt{3}\\
     $$

  2. b. Or we continue using the polar transformed quadrilateral coordinates and insert them into the the mapped shape function derivates. Here the TriToQuad mapping formulas where inserted into the standard triangle shape functions and the derivation was done afterwards. This changes the Jacobian to now include the TriToQuad mapping. 
     $$
     \boldsymbol{J}_{MappedLinTriIsomapping} =
     \begin{bmatrix}
     \frac{\partial \tilde{N}_1(\gamma \rightarrow \eta)}{\partial \eta_1} & \frac{\partial \tilde{N}_1(\gamma \rightarrow \eta)}{\partial \eta_2}\\
     \frac{\partial \tilde{N}_2(\gamma \rightarrow \eta)}{\partial \eta_1} & \frac{\partial \tilde{N}_2(\gamma \rightarrow \eta)}{\partial \eta_2}\\
     \frac{\partial \tilde{N}_3(\gamma \rightarrow \eta)}{\partial \eta_1} & \frac{\partial \tilde{N}_3(\gamma \rightarrow \eta)}{\partial \eta_2}
     \end{bmatrix} = 
     \begin{bmatrix}
     -0.5 & 0 \\
     \frac{1-\eta_2}{4} & \frac{-(1+\eta_1)}{4}\\
     \frac{1+\eta_2}{4} & \frac{1+\eta_1}{4}
     \end{bmatrix}\\
     \det(\boldsymbol{J}_{LinTriIsomapping}) =  \left\lVert J[:,0] \times J[:,1]\right\rVert_2  = \left\lVert \begin{pmatrix}
     \frac{1+\eta_1}{8}\\
     \frac{1+\eta_1}{8}\\
     \frac{1+\eta_1}{8}
     \end{pmatrix} \right\rVert_2 = \sqrt{3} \frac{1+\eta_1}{8}\
     $$

  3. Finally we can do the rest of the Gauss integration, calculating the Green's function by mapping into real space with shape functions, evaluating the interpolation function etc. To determine the distance r between GP and CP in real space we definitely need the triangular coordinates. So if 2a) was used, this is already done. If 2b) was used we still need to map back to isoparametric triangle coordinates. All Jacobians (cartesian>>polar, triangle >> quad, real >> isoparametric space) are used for the final integration.

- what is influenced by normal vector direction and sign of time harmonic ansatz? 

  - fundamental solution (+ikr for neg. harmonic ansatz and -ikr for positive ansatz)
  - derivation of fundamental solution -> G matrix
  - boundary condition (time derivation of Euler equation)
  
- does node numbering vary for interior and exterior problems? 

  - no

- how to approximate irregular frequencies, which stem from non-uniqueness problem in exterior BEM calculations, by hand? 

  - only possible for simple structures where eigenmodes can be approximated

  - for uniform sphere (from Kaltenbacher 2018 p. 113):

    irregular frequencies at interior eigenmodes of sphere >> whole wave (or 2/3/4 .. waves) fit in sphere

    $$
    n\cdot \lambda = n\cdot\frac{2\pi}{k} \approx R​ \\
    
    \Leftrightarrow n\cdot2\pi = R\frac{2\pi f}{c}\\
    
    \Leftrightarrow f = n\cdot \frac{c}{R}​ \\
    
    n\in \real
    $$
  
- doesn't seem to appear for exterior duct problem  at f = c*n/L (without analytical solution for exterior problem hard to compare)
  
  <img src="pics_docu/duct1stIrrFreq_notFound_FP.png" alt="duct1stIrrFreq_notFound_FP" width="500" /> <img src="pics_docu/duct1stIrrFreq_notFound_BoundNodes.png" alt="duct1stIrrFreq_notFound_BoundNodes" width="500" />
  
- for singular integration number of GP can be set fix to e.g. 20, since distance criterion doesn't apply if CP is position on same element as GP

- why do we differentiate between small integration distance between elements and on same element?

  - between elements r cannot get zero >> integral is only nearly singular and accuracy can be increased by using more GPs >> adaptive GP scheme + polynomial transformation
  - on same element distance r between GP and CP doesn't get zero either but integral itself is singular (defined over whole element area and not only in discrete points) >> regular gauss integration doesn't converge anymore by using more points >> other integration scheme needed, e.g. polartrafo to cancel out 1/r from Green's function with jacobian ~r

- does v have to change sign depending on where it is applied?

  - normally yes but just depended on direction of normal vector, not on coordinate system

- frequency dependend admittance required?

  - no

- why does implementation of c0 (+= for interior and 1-c0 for exterior) differ from book formulation? 

  - it doesn't differ >> double minus = plus due to - before integral and minus from G derivation

- difference of real part sign compared to comsol/openBEM solution? 

  - Why is analytical duct solution also wrong? 
    - both solutions are valid, there is no wrong or right, since complex number is just concept to solve pde -> convention just must be followed throughout the whole code (Wu uses pos. time harmonic ansatz, OpenBEM/Comsol uses normal vector pointing inside domain)
  - minus v changes both, real and imag
  - no physical meaning in using minus Y to change sign of real part (anyways only works for duct)
  - change of node number by J=t2xt1 makes formulation of c0 for interior and exterior problem right but produces nearly zero results

- can integration order differ from element order (since integration function is shape function of disc nodes)? Or is integration order determined by GP number? Different order of continous/discontinous mesh possible?

  Marburg/Kaltenbacher 2018

  - interpolation order determined by number of physical nodes (discontinous mesh) -> yes different order for continous/discontinous mesh (geometry/physics) possible
  - GP number gives us integration order

- how to treat nearly singular integrals for FPs on elements?

  - for FP inside element singular integration routine (standard polar transformation) needs to be used
  - for FP on corner polar transformation with 2 triangles could be used

- why do we use discontinous meshes?

  <img src="pics_docu/quad9_local_cont_disc_coordinates.png" alt="quad9_local_cont_disc_coordinates" width="300" /> 
  
  - Burton Miller possible
  - unique normal vector (higher order elements flatten the geometry, but on edges, e.g. from duct, problem remains
  - higher precision (Steffens paper)
  
- when to use higher order elements?

  - for disc elements linear already give us accurate results

- variational form of integral equation from Hamdi/Pierce 1993 same as Hadamard regularisation for hypersingular integrals?

  - no, method from Hamdi/Pierce is Galerkin based

- why does formula for analytical sphere solution from OpenBEM/Marbug2018 does not work but the one from Wu?

  <img src="pics_docu/image-20200828181530122.png" alt="image-20200828181530122" width="400" /> 

  - formula 130 from Marburg only for scattering problem with incident pressure and not for radiation problem with vr as exitation
  - explanation incident pressure field: Man hat irgendwo eine oder mehrere weitere Quellen im Gebiet , die ein Schallfeld emittieren. Meistens stammen inzidente Schallfelder von einfachen Elementarstrahlern oder sind ebene Schallwellen. In Gegensatz zu einem Abstrahlproblem, bei dem man eine Oberflächenschnelle vorgibt, ist man bei einem Streuproblem daran interessiert, wie ein inzidentes Schallfeld an einem Streukörper gestreut wird (natürlich kann auch gleichzeitig Abstrahlung und Streuung passieren: Siehe eine Platte, die durch einen Lautsprecher angeregt schwingt und dann selber dadurch auch wieder Schall abstrahlt). Beim Streuproblem ist das inzidente Schallfeld quasi die rechte Seite, und die dazugehörigen Druckwerte an den Knoten entsprechen dann dem Schalldruck, den die inzidente Schallquelle im Freifeld erzeugen würde (also ohne Streukörper).)

## To Discuss

- why do we use isoparametric concept? (only useful if elements are deformed?)

- what's 0th, 1st order solution (pulsating sphere vibrating on its 0th/1st order mode)?

- how to include source terms?

  - split in incident and scattered pressure, be aware of correct sign of plane wave
  - monopole sources more complicated?
  - ask Koji

- why row sum should be nearly 0 for 100 Hz? (only for duct?)

  Marburg/Kaltenbacher 2018

  <img src="pics_docu/image-20200903155703093.png" alt="image-20200903155703093" width="400" /> 

- is non-uniqueness treatment required for lossy formulation? If yes, which method to choose? Burton Miller/CHIEF/dual surface method (adequate chief problem)? Is Burton Miller even possible since it creates hypersingular formulations which possible need to be derived once again for SFD-BEM?

- how to change alpha depended on frequency? what is meant by "positions only optimal for pure Neuman problem"
  
  - dependency of alpha written in Marburg/Schneider 2003
- why does increasing no. of GPs helps for small distances between CP and GP on other element (distances become even smaller??) >> why below a certain distance mesh should be refined? 

  - gauss interpolation has exponential convergence, higher order makes it converge faster (but not too high since only 16 decimals are considered)
  - using more elements makes the solution more smooth (Christopher: only for curved geometries?)
  - FP evaluation too close to boarder causes jump in c0 value >> maybe try Taylor expansion like method from Wendland (mathematician), Steffen never tried
  - maybe try different approach for quasi-singular integrals then Telles87 >> Sladek/Sladek (singular integrals book 1998)

- how does BEM formulation change for nodewise discretization of Y? Is this required?
  - for continous elements nodewise discretization causes off diagonal entries

  - Steffen wasn't sure if same happens for disc elements >> Christopher: matrix will be block diagonal then

    Marburg/Kaltenbacher 2018 

    <img src="pics_docu/image-20200901115452989.png" alt="image-20200901115452989" width="400" /> 

    

    <img src="pics_docu/image-20200901115549817.png" alt="image-20200901115549817" width="400" /> 

# Coding

## Done

- implement and validate exterior domain solution (same results for duct as COMSOL)

  <img src="pics_docu/ductExt100Hz0001mPs_lineFP.png" width="400" /><img src="pics_docu/image-20200828184624596.png" width="400" />

- implement FP evaluation (manually sampled FPs) and test for correctness for quad and tri meshes

  Marburg/Kaltenbacher 2018

  <img src="pics_docu/image-20200827145317012.png" alt="image-20200827145317012" width="400" /> 

  <img src="pics_docu/ductIntQuad100Hz0001mPs_FPatCenter.png" width="400" /> <img src="pics_docu/ductIntQuad100Hz0001mPs_FP.png" width="400" /> 

  <img src="pics_docu/ductIntQuad100Hz0001mPs_FP001fromBound.png" width="400" /><img src="pics_docu/ductIntTri100Hz0001mPs_FP.png" width="400" />

- visualize discontinous boundary solution

  - use continous mesh nodes as FPs (results wrong by factor 2 or 4 >> FP analysis must include integral free term calculation c(y)*p(y) = ... )

    <img src="pics_docu/image-20200827152915997.png" alt="image-20200827152915997" width="400" /> 

  - further use prior calculated centrepoints of continous geometry and visualize via vtk export >> paraview

    Fig.: duct with linear quadrilateral/triangle elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, 1. exterior problem, 2./4. interior problem with FPs on continous nodes of quad/tri elements, 3. interior problem with FPs on centre point of quad element

    <img src="pics_docu/image-20200828112013445.png" alt="image-20200828112013445" width="600" /> 

- enable usage of extra domain 2D mesh as FP

  Fig.: sphere with linear triangle elements, 100 Hz, 0.1 m/s, right: interior problem with FPs at boundary and inside domain, excitation at front, characteristic impedance on all elements, left: exterior problem with FPs at boundary and outside domain, sound hard, excitation in all disc nodes

  <img src="pics_docu/image-20200828162018126.png" alt="image-20200828162018126" width="600" /> 

- create duct interior exterior meshes 

  Fig.: duct with linear quadrilateral elements, 100 Hz, 0.001 m/s excitation at front, characteristic impedance at end, back: exterior problem with FPs outside duct, front: interior problem with FPs inside

  <img src="pics_docu/image-20200901201107177.png" alt="image-20200901201107177" width="600" /> 

- adapt Daniel's plotting routine to visualize normal vectors (also for triangle meshes)

  <img src="pics_docu/sphereCoarse_contMesh.png" alt="sphereCoarse_contMesh" width="400" /><img src="pics_docu/sphereCoarse_discMesh.png" alt="sphereCoarse_discMesh" width="400" />

  <img src="pics_docu/image-20200907180501407.png" alt="image-20200907180501407" width="400" /> <img src="pics_docu/image-20200907180534036.png" alt="image-20200907180534036" width="400" />

- generalize naming of BC positions since xMin is not always front etc.

- add "none" as option for boundary conditions

- visualize nodes for BC application 

  - check if node id is in veloIdx/admIdx and color if so during discMeshPlot (doesn't give so much information >> implementation discarded)

  <img src="pics_docu/image-20201020153045960.png" alt="image-20201020153045960" width="400" /> 

  - export BC values and discontinous geometry as point cload to paraview

  <img src="pics_docu/image-20201020193722943.png" alt="image-20201020193722943" width="400" /><img src="pics_docu/image-20201020193817639.png" alt="image-20201020193817639" width="400" />

  <img src="pics_docu/image-20201021175119881.png" alt="image-20201021175119881" width="800" /> 

- implement analytic solution of pulsating sphere + according plotting routine.

  Marburg/Kaltenbacher 2018
  
  <img src="pics_docu/image-20200828181615752.png" alt="image-20200828181615752" width="400" /> 
  
  Wu 2000:
  
  <img src="pics_docu/image-20200903174922796.png" alt="image-20200903174922796" width="400" /> 
  
  -> abs(p(r=R)) same as formula 129 from  
  
  <img src="pics_docu/image-20200903175203056.png" alt="image-20200903175203056" width="200" /> 
  
  since Wu uses opposite time harmonic ansatz and normal vector direction formula needs to be adapted to
  
  <img src="pics_docu/sphereExt100Hz0001mPs_lineFPAN_Wu_wrongReal.png" width="400" /> 
  $$
  p = \frac{a^2}{r}\frac{-i\rho c k}{1-ika}e^{ik(r-a)} \cdot (-v_R)
  $$
  
- add root process function with possibility to give testcase as sys argument >> can be called from terminal without using spyder

- first code speedup ...

  - by using numba
  
    - apply on shape/interpolation functions
    - apply on functions for local coordinates
    - apply on kernel functions except integrations routines and matrix assembly
    - problem: compilation fails if input arrays are of different size (different number of GPs depending on element, if integration is done without loops) >> some functions cannot be precompiled with numba
  
  - by avoiding loops:
  
    - eliminate 1 gauss loop by calculating weights and GP coordinates as all combinations of 1D arrays (using np.meshgrid) + create function for GP generation
      - totally avoid loops in singular/regular integration by doing operations on arrays
        - interpolation/shape/mapping functions cannot be compiled anymore due to changing input size
        - try/catch needs to be added to Ni/dNi to handle scalar input from read mesh routine and array input from integration routines
  
  - by avoiding code execution where not necessary
  
    - only perform singularity check if singularity not found yet
  
  - benchmark: 
  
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

- change mapping/interpolation/shape function to be transposed and 2D 

  - transpose done
  - 2D could be done for shapeFunc but shapeFuncDeriv will be 3D anyways (numPerEl x 2 derivation directions x numCP)
  - keep it like this to keep it equal

- check interpolation/shape function for correctness

  - entries with only scalar values need @lengthEqualizer
  - vector multiplication/**2 works well

- adapt FP calculation for if some FPs in complementary domain (p_fp/c0 not possible if c0 at some nodes ~0)

- restructure main script into function calls

- create coarse/fine boundary meshes for car and airplane cabin + rotate carCabin model in standard coordinate system

- invert normal vector and node numbering of COMSOL meshes (using trimesh library)

  ![carCabin_contMesh_inverted](pics_docu/carCabin_contMesh_inverted.png).![carCabin_contMesh](pics_docu/carCabin_contMesh.png)

- test code for car cabin model

  ```python
  'right': np.where(np.absolute(discCoord[:,1]- yMinMax[0])<10**(-8))[0], # node indices left side
  'left': np.where(np.absolute(discCoord[:,1]- yMinMax[1])<10**(-1))[0], # node indices right side
  ...
  conf['vBC'] = .1 # [m/s] structural velocity
  ...
  locationVeloBC, locationAdmBC = 'right', 'left' # chose from front/end/right/left/bottom/top/all/none
  ```

  mesh, real, imag, abs pressure

  <img src="pics_docu/image-20201020130936921.png" alt="image-20201020130936921" width="400" /><img src="pics_docu/image-20201020131206860.png" alt="image-20201020131206860" width="400" />

  <img src="pics_docu/image-20201020131321613.png" alt="image-20201020131321613" width="400" /><img src="pics_docu/image-20201020131341094.png" alt="image-20201020131341094" width="400" /> 

- return most important outputs from main function

- fix FP calculation for multiple frequencies, using p_array[:,f] [:,None] instead of just last p

- implement/plot and validate polynomial transformation for GPs Telles1987 (etaS being local coordinate of corner node closest to CP)

  

  <img src="pics_docu/image-20200827145615975.png" alt="image-20200827145615975" width="400" /> <img src="pics_docu/image-20200827150035584.png" alt="image-20200827150035584" width="400" /> <img src="pics_docu/image-20200827150156990.png" alt="image-20200827150156990" width="400" />  

  - didn't work because of typo in book >> fixed

  <img src="pics_docu/IMG_1067-1665840.jpg" alt="IMG_1067" width="200" /> ![GP_trafo_quadDuct_result](pics_docu/GP_trafo_quadDuct_result.png) ![GP_trafo_triDuct_result](pics_docu/GP_trafo_triDuct_result.png)

  - plot GP positions before/after being transformed with polynomial transformation

  <img src="pics_docu/GP_trafo_quadDuct.png" alt="GP_trafo_quadDuct" width="300" /> <img src="pics_docu/GP_trafo_triDuct_DOF1.png" alt="GP_trafo_triDuct_DOF1" width="300" /> <img src="pics_docu/GP_trafo_triDuct_DOF2.png" alt="GP_trafo_triDuct_DOF2" width="300" /><img src="pics_docu/GP_trafo_triDuct_DOF3.png" alt="GP_trafo_triDuct_DOF3" width="300" /> 

  - evaluate speed with Telles transformation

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

  **with Telles**

  CPU times: user 18.5 s, sys: 441 ms, total: 18.9 s
  Wall time: 18.6 s

  **wO Telles**

  CPU times: user 16.6 s, sys: 516 ms, total: 17.1 s
  Wall time: 16.8 s

  algorithm gets slower since polynomial transformation needs to be done additionally!

  - evaluate error with Telles transformation:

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

  <img src="pics_docu/simpleErrorBar_Diff.png" width="400" /> <img src="pics_docu/simpleRelErrorBar_Diff.png" width="400" />

  doubling the GP number has nearly same effect than using polynomial transformation!

  for quad structure error increases through transformation?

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

- extract domains for boundary conditions from input mesh

  - meshio can handle physical groups from gmsh. Comsol domains need to be formatted in gmsh first

- save and load working directories (as .npy or .mat)

  - save by using `scipy.io.savemat(name,var)` or`np.save(name,var)`
  - load by using `wd = np.load(exportName+".npy")`
  - access numpy object by using `wd.item()['...']`

- complete implementation of NiDisc and localDiscCoords for all element types and test it

- include handling of different element orders for physics and geometry

- show first irregular frequencies for sphere (quadratic mesh with 24 elements, constant physics, radius=1m) according to example from Kaltenbacher 2018:

  <img src="pics_docu/image-20210305125251242.png" alt="image-20210305125251242" width="400" /> 
  
  <img src="pics_docu/sphereQ_constP_1stIrrFreq_errors_2.png" alt="sphereQ_constP_1stIrrFreq_errors_2" width="400" /> <img src="pics_docu/sphereQ_constP_3IrrFreq_pressure.png" alt="sphereQ_constP_3IrrFreq_pressure" width="400" /> <img src="pics_docu/sphereQ_constP_3IrrFreq_errors.png" alt="sphereQ_constP_3IrrFreq_errors" width="400" /> 
  
- second code speedup 

  benchmark: (CP prints und countSing/Reg commented out)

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

  - by calculating  arrays with weights and isoparametric GP coordinates only once and reuse it in element iteration + 

    by eliminating loops in readMesh routine

    **before:**

    In [11]: from mainDuct import BEM3D

    In [12]: %time BEM3D()
    Calculation of acoustic pressure at physical nodes for 100 Hz started!
    Calculation of acoustic pressure at physical nodes for 100 Hz successful!
    Calculation of analytic solution for 100 Hz started!
    Calculation of analytic solution for 100 Hz successful!
    Absolute and relative L2 error: [0.00275667], [0.00618225]
    CPU times: user 15.8 s, sys: 161 ms, total: 15.9 s
    Wall time: 15.6 s

    **after:**

    ...
    Absolute and relative L2 error: [0.00275667], [0.00618225]
    CPU times: user 7.76 s, sys: 62 ms, total: 7.82 s
    Wall time: 7.69 s

    Wall time improvement x 2.03

  - by precalculation of shape / interpolation / shape derivatives functions for regular integration

    **after:**

    ...
    Absolute and relative L2 error: [0.00275667], [0.00618225]
    CPU times: user 5.73 s, sys: 0 ns, total: 5.73 s
    Wall time: 5.63 s

    Wall time improvement x 1.37

- write function to translate meshes into same origin (was required because tri duct has other coordinate system then quad duct >> FP meshed didn't fit)

- include Burton Miller treatment of non-uniqueness problem (for regular integration)

  for regular integration of sphere problem (duct doesn't show irregular frequencies)

  - implementation works and irregular frequencies eliminated but overall solution way to small >> especially diagonal entries of E multiple dimensions larger then rest of matrix >> assumption: Gauss integration on hyper singular integral produces totally wrong results >> comparison of H,G,F,E matrices  to AkustaC to see, if indeed only diagonal entries are wrong due to hypersingularity or if all matrix entries are wrong so that there is an implementation bug in the Burton Miller routine

    <img src="pics_docu/sphereQ_constP_BM_pressure.png" alt="sphereQ_constP_BM_pressure" width="400" /> 

  - comparison to AkustaC - procedure

    *write out arrays / matrices as csv files:*

    in discretization.hpp

    ```c++
    #include "vectorhelper.hpp"
    #include "eigenhelper.hpp"
    ```

    in integrationRoutine(const std::complex<double> &wavenum, const std::complex<double> &bmCoeff, Eigen::MatrixXcd &A, Eigen::VectorXcd &b) from discretization.cpp

    ```c++
    writeMatrixToPython("../out/A.csv", A);
    writeVectorToPython("../out/b.csv", b);
    ```

    let AkustaC run `./ci/run in/radSphere_quadQ24.inp`

    open csv in excel, if necessary delete header, replace "i" with "j", delete space between real / imag and + / -

    import into spyder (by using import button from variable explorer)

    convert strings into complex array

    ```python
    Acsv = Acsv.astype(np.complex)
    ```

    do comparisons

    ```python
    compReal = np.real(A) - np.real(Acsv)
    ```

    *print values*

    in kernelFunctions.hpp

    ```c++
    #include <iostream>
    ```

    in helmholtzKernel(const double &dist, const std::complex<double> &wavenum, const std::complex<double> &bmCoeff, const double &drdnx, const double &drdny, const double &nxny, std::complex<double> &g, std::complex<double> &h, std::complex<double> &e, std::complex<double> &f, double &dG0dny) from kernelfunctions.cpp

    ```c++
    std::cout << "f_GP: " << f << std::endl;
    // std::abort();
    ```

  - comparison to AkustaC - results

    (sphere of radius 1m with 24 quadratic elements and constant pressure approximation, f=155 Hz, c=340 m/s, rho=1,3kg/m^3, vs=0.01m/s, Neumann BC, bmCoeff=-i/k )

    G, H with polar transformation

    |          | np.real().max()        | np.real().min()         | np.imag().max()        | np.imag().min()         |
    | -------- | ---------------------- | ----------------------- | ---------------------- | ----------------------- |
    | H - Hcsv | 4.692427002517263e-13  | -2.1926904736346842e-13 | 8.847089727481716e-17  | -9.71445146547012e-17   |
    | G - Gcsv | 1.4210854715202004e-13 | -6.536993168992922e-13  | 2.7834445859298285e-10 | -1.0597744903861894e-11 |

    <img src="pics_docu/sphereQ_constP_BM_G_H_matrix.png" alt="sphereQ_constP_BM_G_H_matrix" width="500" /> 

    looks good

    F, E without polar transformation or other singularity treatment

    <img src="pics_docu/sphereQ_constP_BM_F_matrix.png" alt="sphereQ_constP_BM_F_matrix" width="500" /> <img src="pics_docu/sphereQ_constP_BM_absFplusMinus_matrix.png" alt="sphereQ_constP_BM_absFplusMinus_matrix" width="500" />

    

    <img src="pics_docu/sphereQ_constP_BM_E_matrix.png" alt="sphereQ_constP_BM_E_matrix" width="500" /> <img src="pics_docu/sphereQ_constP_BM_absEplusMinus_matrix.png" alt="sphereQ_constP_BM_absEplusMinus_matrix" width="500" />

    real part wrong sign? besides that ...

    real part for F looks good, wrong values on diag of imag

    imag part for E looks more or less correct, wrong values on diag of real

    comparison the values for the first regular integration (cp 1 on element 2) revealed error in sign of drdny --> corrected

    <img src="pics_docu/sphereQ_CP_GP_3DrealCoords_2ndElem.png" alt="sphereQ_CP_GP_3DrealCoords_2ndElem" width="400" /> 

    <img src="pics_docu/sphereQ_constP_BM_relDiffFE_matrix_correct.png" alt="sphereQ_constP_BM_relDiffFE_matrix_correct" width="500" /> <img src="pics_docu/sphereQ_constP_BM_diffFE_matrix_correct.png" alt="sphereQ_constP_BM_diffFE_matrix_correct" width="500" />

    looks good now. Large error on diag of E due to hypersingular kernel!
    
  - include polar transformation for weakly singular BM integration: overall behaviour doesn't change but results a bit worse (no conclusion without hypersingular treatment)
  
- add folder for debugging

- add doc folder for documentation >> move markdown file and documentation figures into it

- add bibtex and pdf file listing all references (some are actually used for the implementation, rest taken from my DFG proposal and will be eventually relevant for future development, testing, comparison and application)


## To Do

### Isentropic BEM

**Repo / Documentation**

- [ ] add examples folder with some main scripts (sphere/duct quad/tri int/ext) including the according config function (all changes need to be made in one file)
- [ ] add README
- [ ] add commit hash keys to "done", "to do" and "issues" section of documentation
- [ ] convert pictures of documentation file into latex math sections
- [ ] organize repo (look for appropriate directory names (kernel, src, api, eamples, test etc.))

**Code architecture**

- [ ] add function descriptions (purpose, inputs, outputs, literature where to find the used method)

- [ ] break down big scripts into smaller functions where each function does one job, e,g. calculating the normals

- [ ] add short tests for functions which run before program execution to test whether a new commit broke something

- [ ] check for forbidden variable names (r and p cause error while debugging)

  ```python
import keyword
  def is_keyword_or_builtin(name):
  	return keyword.iskeyword(name) # or name in dir(builtins)
  ```

- [ ] tidy up code

  - [ ] split main function, so that FP evaluation/analytic/plotting/export can be done independently in case an error occurs or something shall be changed (e.g. BCs) >> use root process to call single functions and hand over outputs
  - [ ] return main outputs/matrices of each function

- [ ] load all configurations as an .inp file (so that one doesn't have to go through the whole code to comment things out and change variables)
  - [ ] write functions that can read .inp files and activates according function calls
  - [ ] create some .inp files for different applications (interior/exterior w/wO fpMesh load, duct/sphere/carCabin/airPlane ...)

**Features / Validation**


- [ ] compare car cabin results to COMSOL  (definition of BC on element groups required >> mesh generation with groups)

- [ ] use trimesh library to invert normal vectors

  - [ ] fix problem for cabin_seat meshes >> meshes are just too big with 230 k continous nodes (doesn't fit in memory)
  - [ ] look for possibility to export stl ascii instead of binary
  - [ ] test for higher order elements
  - [ ] use same procedure to convert quad meshes

- [ ] speed up code...

  - [ ] by using numba

    - [ ] enable compilation for functions with changing input array size
    
  - [ ] by using jax (CPU, GPU parallelization) (https://jax.readthedocs.io/en/latest/jax-101/index.html)
  - [ ] by avoiding loops:
  
    - [ ] calculate relative distances from CP to el / GP number all at once
    - [ ] perform sing check for all CPs at once
    - [ ] precalculate shape/interpolation/shape derivative for singular integration >> add polarTrafo to GP calculation (needs to be done for all possible DOFs) and add transformed coordinates and jacobian for each triangle to GP_dict (e.g. under 'sing') >> use new transformed GP coordinates for shape/interpolation/shape function derivatives calculation and add to shapeInt_dict >> access within triangle loop
    - [ ] eliminate tri loop in singular integration
  
  - [ ] by avoiding code execution where not necessary
  
    - [ ] create singleDOF Ni/dNi functions for readmesh routine to avoid try/catch execution for each element
  
    - [ ] avoid accessing dictionaries for disc/contMesh and conf within loops --> turn conf into text file to import in all modules
  
- [ ] Improve memory usage

  - [ ] import only functions, that are required
    
    - [ ] only import shape/interpolation/local coordinates functions according to element type
    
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
  
      
  
  - [ ] check if smaller complex/floats can be used (instead of 128) to reduce time/memory
  - [ ] use scipy sparse format for sparse arrays like Y and vs

- [ ] perform convergence study for duct and sphere compared to analytical solution for boundary and domain values (FEM 3D mesh as FPs) (accuracy should increase according to computational effort depending on DOFs)

  <img src="pics_docu/image-20200827162929210.jpg" alt="image-20200827162929210" width="200" /> 

  Marburg/Kaltenbacher 2018:

  <img src="pics_docu/image-20200903181536219.png" alt="image-20200903181536219" width="400" /> 

- [ ] Telles transformation

  - [ ] implement Steffen's grid approach for eta_S in all coordinate directions
  
- [ ] enable usage of singular integration (polar trafo) for FPs which are positioned on element, e.g. centre points

- [ ] implement Cauchy Principal Value Integral (= polar transformation) for 2 triangles and according integration routine for FPs on corners of element

  Sgard/Atalla 2015 FEM BEM:

  <img src="pics_docu/image-20200827144929842.png" alt="image-20200827144929842" width="400" /> 

- [ ] complete implementation of NiDisc/Ni/dNi/dNi_mapped for all element types and test (until know only TriLin, QuadLin and QuadQ meshes tested)

- [x] include hypersingularity treatment via Hadamard regularisation for BM Routine


  - [ ] test for constant quadratic elements (for radiating sphere problem)

    works >> irregular frequencies get eliminated, error of E-12 compared to AkustaC (but still not super accurate compared to analytic solution)

    <img src="pics_docu/sphereQ_constP_BM_RelDiffFE_matrix_Hadamard.png" alt="sphereQ_constP_BM_RelDiffFE_matrix_Hadamard" width="500" /> 

    <img src="pics_docu/sphereQ_constP_3IrrFreq_BMHadamard_error.png" alt="sphereQ_constP_3IrrFreq_BMHadamard_error" width="500" /><img src="pics_docu/sphereQ_constP_3IrrFreq_BMHadamard_pressure.png" alt="sphereQ_constP_3IrrFreq_BMHadamard_pressure" width="500" />

  - [ ] test for higher order elements 

    <img src="pics_docu/sphereQ_linP_3IrrFreq_BMHadamard_pressureWrong.png" alt="sphereQ_linP_3IrrFreq_BMHadamard_pressureWrong" width="500" /> 

    e_el_Tri was slightly wrong, especially real part on diagonal, since inaccuracy gets scaled for large entrie

    calculation of nVecDisc_unit in discMeshConversion() was wrong (mapping from continous normal vectors into discontinous nodes with shape functions doesn't  work accurately) >>> fixed by implementing  (and calling) a new function for the calculation of nVec_unit and Jdet. The functions gets further called from the readMesh() and integrationKernel()/integrationKernelBM() functions. By that. DiscMeshConversion() was accelerated by performing the nVec calculation on all collocation points at once.

    <img src="pics_docu/sphereQ_linP_BM_diffEF_matrix.png" alt="sphereQ_linP_3IrrFreq_BMHadamard_pressureWrong" width="500" /> <img src="pics_docu/sphereQ_quadrP_BM_diffEF_matrix.png" alt="sphereQ_quadrP_3IrrFreq_BMHadamard_pressureWrong" width="500" />

  - [ ] compare accuracy for constant, linear and quadratic quadrilateral elements >> higher order elements are , as assumed, more accurate 

    <img src="pics_docu/sphereQ_constP_1stIrrFreq_BMHadamard_pressure.png" alt="sphereQ_constP_1stIrrFreq_BMHadamard_pressure" width="300" /> <img src="pics_docu/sphereQ_linP_1stIrrFreq_BMHadamard_pressure.png" alt="sphereQ_linP_1stIrrFreq_BMHadamard_pressure" width="300" /><img src="pics_docu/sphereQ_quadrP_1stIrrFreq_BMHadamard_pressure.png" alt="sphereQ_quadrP_1stIrrFreq_BMHadamard_pressure" width="300" />

  - [ ] test for interior problems  (for duct problem with quadrilateral elements) >>> although non-uniqueness problem doesn't appear, Burton Miller method should work and give same results

    <img src="pics_docu/duct_int_quadrP_G_matrix.png" width="400" /> <img src="pics_docu/duct_int_quadrP_H_matrix.png" width="400" /> <img src="pics_docu/duct_int_quadrP_E_matrix.png" width="400" /> <img src="pics_docu/duct_int_quadrP_F_matrix.png" width="400" /> <img src="pics_docu/duct_int_quadrP_BM_BEMpysol_wrong.png" width="500" /> 

    matrices were equal to AkustaC but solution was different >>> matrix assembly of A was wrong for Robin boundary condition >>> correct: ((H+nu*E)-(G+nu*F)*Y)p = (G+nu*F)vs 

    works now for quadr. quad elements but gives slightly wrong (but equal to AkustaC) results for const. and lin. quadrilateral elements

    <img src="pics_docu/duct_int_constP_BM_BEMpysol.png" alt="sphereQ_constP_1stIrrFreq_BMHadamard_pressure" width="300" /> <img src="pics_docu/duct_int_linP_BM_BEMpysol.png" width="300" /><img src="pics_docu/duct_int_quadrP_BM_BEMpysol.png" width="300" />

    Note: ductQuad4.msh from AkustaC and ductQuadMeshLin.msh from BEMpy are not the same. Node ordering differs. Furthermore there is a bug in AkustaC branch feature_newSolverInterface for csv export (integral free term gets split up while addition to diagonal of H) and for linear quadrilateral elements (results wrong) >> fixed for master branch now

    <img src="pics_docu/duct_int_linP_GH_matrix_AkustaCSVExport.png" width="400" /> 

  - [ ] fix interior BM calculation for constant and linear quadrilateral elements

  - [ ] test for triangular elements  (for radiating sphere problem)

    doesn't work yet (using mapped dNdisc, dN, ddN functions doesn't change result at all???)

  - [ ] perform convergency studies for BM

- [ ] enable Dirichlet and Neumann BC (not only Robin)

  AkustaC

  ```c++
  case bcType::sp:
  	exit(EXIT_FAILURE);
  	A(pnode->nid, elePnode->nid) += irhock*g(lid) + bmCoeff*(irhock*f(lid) - irhock*c0);
  	b(pnode->nid) += (h(lid) + bmCoeff*e(lid)) * elePnode->sp;
  	break;
  case bcType::flux:
  	A(pnode->nid, elePnode->nid) += h(lid) + bmCoeff*e(lid);
  	b(pnode->nid) += (irhock*g(lid) + bmCoeff*irhock*f(lid)) * elePnode->flux;
  	break;
  case bcType::imp:
  	A(pnode->nid, elePnode->nid) += h(lid) + bmCoeff*e(lid) - irhock*g(lid)*elePnode->adm;
  	break;
  ```

  

- [ ] extend function for model translation with rotation option

- [ ] enable combination of options for BC application, e.g. "xMin" and "xMax" (np.concatenate((rBid,lBid..))) or two element tags "front" and "back"

- [ ] enable usage of multiple FP meshes or sampling strategies to obtain vtk export and analytical validation 

- [ ] source term integration

- [ ] handle scattering problem

- [ ] adapt calculation of D/h in evalDecisionCriterion()

  - [ ] identify corner nodes >> write function dependent on element order and type
  - [ ] calculate R as distance from singularity (CP) to corner nodes (is the formula really defined as distance to corner nodes?, GP not possible since not defined yet)
  - [ ] calculate different R for 3 directions x,y,z
  - [ ] take minimum distance Rmin to be safe
  - [ ] calculate different h for 2 directions eta1,eta2 in local space using the corner nodes
  - [ ] calculate different D1/D2 for both local directions
  - [ ] use D1/D2 to determine required GP on element
  - [ ] rewrite code (meshgrid) to handle different GP numbers in both local directions

- [ ] add zeroPlane option to duct plotting routines (partially done by using sphere plotting routines)

- [ ] use paraview plugin in for spyder to treat vtk files

- [ ] implement mesh check (e.g. trimesh library) to check for holes, etc.

- [ ] try variational form of integral equation from Hamdi/Pierce 1993 (pros: regularizes hyper-singular integrals, symmetric matrix system after discretization, improves accuracy of the integral formulation

- [ ] include CHIEF/Dual surface method and compare to Burton Miller (in student thesis)

- [ ] read and, if suitable, implement "quadrature by expansion (QBX)" accelerated with FMM (BEMpp created issue to solve inaccuracy of close to boundary solution by that, using Lorena Barba's exafmm-t) (https://www.sciencedirect.com/science/article/pii/S0021999119302074,https://github.com/mattwala/gigaqbx-accuracy-experiments/)

### Viscothermal BEM

- [ ] adapt matConfig file with viscothermal material properties (copy from old script)
- [ ] adapt readMesh to include tangential vectors (copy from old script)
- [ ] adapt plotMesh/plotMeshDuct to plot tangential vectors (copy from old script)



- [ ] FSI

- [ ] Fast Multipole

- [ ] GPU acceleration + GPU hardware proposal with NVIDIA

- [ ] applications

  - [ ] test it for metadiffusor/plane double cfk hoeycomb wall >> effects of finite dimensions/comparison to infinite periodicity approach
  - [ ] hybrid method with boundary layer impedance model
  - [ ] analyse low/high frequency difference for thermoviscous effective radius
  - [ ] test it for porous media sample (from MRT) and compare with JCA

- [ ] supervise student theses

  <img src="pics_docu/lossyFMFSIBEM_projectPlan.svg" width="800" /> 



## Issues

(stuff that doesn't work yet/produces errors or is unstable depending on application)

- check of normal vector direction required within code  (ex. sphere mesh DTU and own c=+-0.5) 
  - not clear how to check
  - Steffen uses Ansys meshes with extra column for node numbering direction on element (0 for anticlockwise, 1 for clockwise) -> for wrong direction nodal vector needs to be multiplied with -1 while rest of calculation stays the same (not equal to calculation of exterior problem)
  - Christopher: just multiplying with -1 doesn't work because node connectivity will be messed up

  - maybe with convexity check from trimesh library?
  - maybe use c0 as indicator. If negative turn normal vector and recalculate?

- integral free term c nearly 1 for FPs in interior domain + nearly 0 for exterior domain >> solution can't be divided by c0 if clipped plane is used, because some nodes will probably be outside domain (ex. IntSphere)

  - currently error is prevented (and notification printed) by checking if c0 is close to zero and, if so, do not divide by it >> doesn't give accurate results

    <img src="pics_docu/image-20200828122933773.png" alt="image-20200828122933773" width="400" /> 

    <img src="pics_docu/image-20200828164802172.png" alt="image-20200828164802172" width="600" /> 

  - Steffen uses c0 as indicator whether nodes needs to be removed or not (same problem appears for CHIEF method)

  - maybe use library for checking position of fp relative to mesh (trimesh, also checks for holes!)

- plotMesh routine doesn't show the real mesh (line between nodes on last/first element is somehow missing) + plotMeshDuct is wrongly scaled

- why does analytic duct solution doesn't work if Y!=1/rho*c? Why does it produce same wrong sign of real acoustic pressure than code? It should work (try again, maybe look into AKUSTA and if not, send Steffen an example to check)

- Telles transformation

  - FP analysis on continous nodes doesn't work anymore besides commenting out D > 0.04 
    - fix by enabling singular Integration for corner nodes
  - etaS
    - currently etaS is implemented as local coordinate of corner node closest to CP which seems to be working but doesn't improve accuracy for quasi-singular integration
    - AKUSTA says: "x-Ort des Punktes auf dem aktuellen Element, der den kleinsten Abstand zum Kollokationsknoten hat"
    - Telles Paper says: Ideally, eta should be taken as the coordinate of the nearest  point to xi over the eta axis; notice that this point is to be found in the real space.
- Steffen uses equidistant grid (including element borders) with number of GP depending on distance to CP and picks grid point closest to singularity as eta_S 
  
    - normally a nonlinear optimization problem must be solved to find accurate position
- better than Telles transformation is just increasing number of GP close to singularity which is possible since we do not depend on continous grid
  
- GP plot
  
  - why is the transformation so symmetric and not only in the relevant corner?
  
  - for triangle element corner local coordinates of corner nodes are inside element? does tri/quad mapping correct this afterwards? result seems to be right
  
- speed analysis: algorithm gets slower since polynomial transformation needs to be done additionally, correct?
  
- error analysis
  
  - nearly no difference, because discretization error is much larger than integration error (direct solver must be used, otherwise error will be according to iterative solver tolerance!)
  
  - doubling the GP number has nearly same effect than using polynomial transformation, correct?
  
  - for quad structure error increases through transformation?
  
  - why doesn't error increase exponentially with frequency but flattens?
  
- what to do below D<0.05 in numberOfGaussPoints() and polynomTrafoGaussPoints() (Telles1987 doesn't cover it?)

  - currently check for this requirement just commented out so if CP and SP are to close inaccurate results will be calculated

  - Steffen's approach in AKUSTA

    ```fortran
    if (dehi < dehklein) then
    	r = 0.008d0
      write(10,*) 'WARNUNG !!! Polynomtransformation obwohl Kolloknoten zu nah am Element!'
    ```
    
  - D in general seems to be determined differently in Akusta

- constant physics approximation with triangles gives inaccurate result: Right like this or is there some implementation issue?

- polar transformation

  - initial question: How much more precise is the singular integration compared to the regular one?

  - idea: Just compare the h and g entries on the "singular element" for the first CP (practically h_11 and g_11). One version calculates the singular integral completely normally and one version with a polar transform

  - for different numbers of GPs for both regular and singular integration and the reference solution being an integration with PolarTrafo and 100 GPs:

    <img src="pics_docu/errorPlot.png" alt="errorPlot" width="400" /><img src="pics_docu/timings.png" alt="timings" width="400" /> 

    

    regular integration is even slightly better than singular integration with the same number of GPs AND is also just under an order of magnitude faster?

  - possible explanation: Singular integration routine is worse in the case of the Kirchhoff-Helmholtz integral equation, because the GPs are shifted by the polar transformer to points that are less optimal. Then you need more points for the same accuracy of the solution. Or there is just a bug in the code.















