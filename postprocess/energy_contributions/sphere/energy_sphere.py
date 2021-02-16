import numpy as np
import meshio
from scipy.io import loadmat
from shapeIntFunc import Ni, NiDisc
from kernel import matrixAssembly
from vtkExport import exportDiscPointData2VTK

bem_data = loadmat('msh_data/sphere_system_100.mat')
# msh = loadmat('msh_data/sphere_mesh.mat')
msh = np.load('msh_data/discMesh_sphere.npy', allow_pickle='TRUE').item()
mshio = meshio.read('../../../data/msh/sphere_768ele.msh')
# contmesh is the same data as in mshio, but as dictionary
contMesh = np.load('msh_data/contMesh_sphere.npy', allow_pickle='TRUE').item()
conf = np.load('msh_data/conf_sphere.npy', allow_pickle='TRUE').item()


# write 3 vertices for vtk export
eta_1 = np.array([0.0, 0.0])
eta_2 = np.array([1.0, 0.0])
eta_3 = np.array([0.0, 1.0])
nb_ele = mshio.cells_dict['triangle'].shape[0]
points4vtk = np.zeros_like(msh['nodes'])

for ele, id in zip(mshio.cells_dict['triangle'], range(nb_ele)):
    current_ele_points = mshio.points[ele, :]
    ni_1 = Ni('triangle', eta_1)
    vtk_point_1 = np.dot(np.transpose(current_ele_points), np.transpose(ni_1))
    ni_2 = Ni('triangle', eta_2)
    vtk_point_2 = np.dot(np.transpose(current_ele_points), np.transpose(ni_2))
    ni_3 = Ni('triangle', eta_3)
    vtk_point_3 = np.dot(np.transpose(current_ele_points), np.transpose(ni_3))

    points4vtk[3*id, :] = vtk_point_1.reshape(-1)
    points4vtk[3*id+1, :] = vtk_point_2.reshape(-1)
    points4vtk[3*id+2, :] = vtk_point_3.reshape(-1)

# write the triangle cells for each element
elements = msh['elements']
ele4vtk = {'triangle': elements}

# write sound pressure data to vtk
sol4vtk = np.zeros_like(msh['nodes'])
sp = bem_data['p']
eleType = 2.
for ele, id in zip(msh['elements'], range(nb_ele)):
    nid_1 = NiDisc('triangle', eleType, eta_1)
    nid_2 = NiDisc('triangle', eleType, eta_2)
    nid_3 = NiDisc('triangle', eleType, eta_3)
    nodes_sp = sp[ele.astype(int)]
    vtk_sp_1 = np.dot(nid_1, nodes_sp)
    vtk_sp_2 = np.dot(nid_2, nodes_sp)
    vtk_sp_3 = np.dot(nid_3, nodes_sp)
    # point data 1
    sol4vtk[3*id, 0] = vtk_sp_1.real
    sol4vtk[3*id, 1] = vtk_sp_1.imag
    sol4vtk[3*id, 2] = np.absolute((vtk_sp_1))
    # point data 2
    sol4vtk[3 * id +1, 0] = vtk_sp_2.real
    sol4vtk[3 * id +1, 1] = vtk_sp_2.imag
    sol4vtk[3 * id +1, 2] = np.absolute((vtk_sp_2))
    # point data 3
    sol4vtk[3 * id+2, 0] = vtk_sp_3.real
    sol4vtk[3 * id+2, 1] = vtk_sp_3.imag
    sol4vtk[3 * id+2, 2] = np.absolute((vtk_sp_3))

# meshio.write_points_cells("sphere_results_100.vtk", points=points4vtk, cells=ele4vtk,
#                         point_data= {'sp_real': sol4vtk[:,0],
#                                      'sp_imag': sol4vtk[:,1],
#                                      'sp_abs': sol4vtk[:,2],
#                                      })

# sound pressure at single point


fp = np.zeros((1, 3), dtype=float)
fp[0,:] = np.array([0.0, 0.5, 0.5])
nb_fp = fp.shape[0]

discMesh = msh
# discMesh['numNodes'] = msh['nodes'].shape[0]
# discMesh['numElements'] = msh['elements'].shape[0]
g,h,c0 = matrixAssembly(conf,discMesh,contMesh,nb_fp,fp,False)
# TODO: field point particle velocity, gj hj

print("END")
