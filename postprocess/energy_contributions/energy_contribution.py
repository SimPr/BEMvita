import numpy as np
import meshio
from scipy.io import loadmat
from shapeIntFunc import Ni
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
eta = np.array([0.0, 0.0])

Ni = Ni("triangle", eta)
tmp_point = mshio.points[[71,97,98],:]

vtk_point = np.dot(np.transpose(tmp_point), np.transpose(Ni))

print(vtk_point)
