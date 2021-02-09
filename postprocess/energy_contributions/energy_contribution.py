import numpy as np
import meshio
from scipy.io import loadmat
from shapeIntFunc import Ni, NiDisc
from vtkExport import exportDiscPointData2VTK

bem_data = loadmat('sphere/sphere_system_100.mat')
msh = loadmat('sphere/sphere_mesh.mat')
mshio = meshio.read('../../data/msh/sphere_768ele.msh')

ele_dict = {'triangle': msh['elements']}

point_data_vtk = {'sp_real': bem_data['p'].real,
                  'sp_imag': bem_data['p'].imag,
                  'sp_abs': np.absolute((bem_data['p'])),
                  'vs': bem_data['vs'],
                  }

meshio.write_points_cells("sphere.vtk", points=msh['nodes'], cells=ele_dict, point_data=point_data_vtk)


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
ele4vtk = msh['elements']

# write sound pressure to vtk
sp = bem_data['p']
disc_alpha = 0.333
for ele, id in zip(mshio.cells_dict['triangle'], range(nb_ele)):
    curr_ele_points = mshio.points[ele, :]
    nid_1 = NiDisc('triangle', disc_alpha, eta_1)
    nid_2 = NiDisc('triangle', disc_alpha, eta_2)
    nid_3 = NiDisc('triangle', disc_alpha, eta_3)
    # sp4vtk_real =

print("end")
