#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import meshio
import numpy as np

def vtkExport_ContNodesBoundaryValues(contMesh,nodalPressure,name):
    
    points = contMesh['nodes']
    cells = [(contMesh['elTypes'][0], contMesh['elements'])]
    meshio.write_points_cells(
        name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={'real_pressure': nodalPressure.real,
                    'imag_pressure': nodalPressure.imag,
                    'abs_pessure': np.absolute(nodalPressure)}
        # cell_data=cell_data,
        # field_data=field_data
        )
    
def vtkExport_CellBoundaryValues(contMesh,nodalPressure,name):

    points = contMesh['nodes']
    cells = [(contMesh['elTypes'][0], contMesh['elements'])]
    meshio.write_points_cells(
        name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        cell_data={'real_pressure': nodalPressure.real,
                    'imag_pressure': nodalPressure.imag,
                    'abs_pessure': np.absolute(nodalPressure)}
        )