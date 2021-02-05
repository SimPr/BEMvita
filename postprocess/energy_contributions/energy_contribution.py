import numpy as np
import meshio
from scipy.io import loadmat

bem_data = loadmat('sphere/sphere_system_100.mat')
msh = loadmat('sphere/sphere_mesh.mat')
# mshio = meshio.read('../../data/msh/sphere_768ele.msh')

ele_dict = {'triangle': msh['elements']}

point_data_vtk = {'sp_real': bem_data['p'].real,
                  'sp_imag': bem_data['p'].imag,
                  'sp_abs': np.absolute((bem_data['p'])),
                  'vs': bem_data['vs'],
                  }

meshio.write_points_cells("sphere.vtk", points=msh['nodes'], cells=ele_dict, point_data=point_data_vtk)

print("end")
