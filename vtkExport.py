#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import meshio
import numpy as np
from pyevtk.hl import pointsToVTK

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
    
def vtkExport_discGeometry(discMesh,eltype):
    
    points = discMesh['nodes']
    cells = [(eltype, discMesh['elements'])]
    meshio.write_points_cells(
        "discGeometry.vtk",
        points,
        cells)
    
def vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx):
    
            x = discMesh['nodes'][:,0]
            y = discMesh['nodes'][:,1]
            z = discMesh['nodes'][:,2]
            pointsToVTK("./velocityBC", x[veloIdx], y[veloIdx], z[veloIdx], data = {"velocity_BC" : vs[veloIdx,0]})
            pointsToVTK("./admittanceBC", x[admIdx], y[admIdx], z[admIdx], data = {"admittance_BC" : Y.diagonal()[admIdx]})

def exportDiscPointData2VTK(discMesh, Ni):
    a = 0

            