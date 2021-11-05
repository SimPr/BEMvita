#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 09:28:52 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import meshio
import numpy as np
from pyevtk.hl import pointsToVTK

from auxiliaryFunctions import getElementType

def vtkExport_ContNodesBoundaryValues(contMesh,nodalPressure,name):
    """
    Exports .vtk file showing the nodal values for the numerically calculated 
    real, imaginary and absolute acoustic pressure. The numerical "point" solution is the 
    result of the fieldpoint analysis inside continuous nodes. 
    Note: The continuous nodes can either come from an additional fieldpoint mesh or the 
    original geometry mesh.
    
    [in]   contMesh          Dictionary containing the continuous field point mesh properties
    [in]   nodalPressure     Array of nodal complex pressure values
    [in]   name              Export file name
    """
    
    points = contMesh['nodes']
    cells = [(contMesh['elementType'], contMesh['elements'])]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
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
    """
    Exports .vtk file showing the numerically calculated real, imaginary and 
    absolute acoustic pressure per element. The numerical "cell" solution is the 
    result of the fieldpoint analysis inside a single point of each element,
    e.g. its center point.
    
    [in]   contMesh          Dictionary containing the continuous field point mesh properties
    [in]   nodalPressure     Array of nodal complex pressure values representing the element solution
    [in]   name              Export file name
    """

    points = contMesh['nodes']
    cells = [(contMesh['elementType'],contMesh['elements'])]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        cell_data={'real_pressure': [nodalPressure.real],
                    'imag_pressure': [nodalPressure.imag],
                    'abs_pessure': [np.absolute(nodalPressure)]}
        )

def vtkExport_contGeometry(contMesh):
    """
    Exports "contGeometry.vtk" to the current directory showing the continuous 
    geometry with its element edges and nodes.
    
    [in]   contMesh    Dictionary containing the continuous geometry mesh properties
    """
    
    points = contMesh['nodes']
    cells = [(contMesh['elementType'], contMesh['elements'])]
    meshio.write_points_cells(
        "./out/contGeometry.vtk",
        points,
        cells) 
    
def vtkExport_discGeometry(discMesh,conf):
    """
    Exports "discGeometry.vtk" to the current directory showing the discontinuous 
    physics mesh with its collocation points as nodes and artifical element edges drawn 
    between the nodes.
    Note: Since meshio doesn't know discontinuous elements, an equivalent continuous element type is used. 
    
    [in]   discMesh     Dictionary containing the discontinuous physical mesh properties
    [in]   conf         Dictionary including all model configuration parameters
    """
    
    # find element type of discontinuous mesh equivalent to meshio convention in readMesh()
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/discGeometry.vtk",
        points,
        cells)
    
def vtuExport_PointCloud(discMesh,vs,Y,veloIdx,admIdx):
    """
    Exports "velocityBC.vtu" and "admittanceBC.vtu" to the current directory showing 
    the discontinuous physical nodes at which Robin boundary conditions are applied to 
    as point clouds. Additionally the value for the velocity and admittance boundary 
    conditions are stored.
    
    [in]   discMesh     Dictionary containing the discontinuous physical mesh properties
    [in]   vs           Structural velocity value for boundary condition
    [in]   Y            Admittance value for boundary condition
    [in]   veloIdx      Discontinuous node indices for velocity boundary condition
    [in]   admIdx       Discontinuous node indices for admittance boundary condition       
    """
    
    x = discMesh['nodes'][:,0]
    y = discMesh['nodes'][:,1]
    z = discMesh['nodes'][:,2]
    pointsToVTK("./out/velocityBC", x[veloIdx], y[veloIdx], z[veloIdx], data = {"velocity_BC" : vs[veloIdx,0]})
    pointsToVTK("./out/admittanceBC", x[admIdx], y[admIdx], z[admIdx], data = {"admittance_BC" : Y.diagonal()[admIdx]})
    
######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################
            
def vtkExport_discNodesLocalCoord(discMesh,conf):
    """
    Exports .vtk file showing the nodal coordinate at the discontinuous nodes. 
    The numerical "point" solution is the result of the fieldpoint analysis inside continous nodes. 
    Note: The continous nodes can either come from an additional fieldpoint mesh or the 
    original geometry mesh.
    
    [in]   discMesh          Dictionary containing the discontinous physical mesh properties
    [in]   conf              Dictionary including all model configuration parameters
    """
    
    nx = discMesh['nodalnvec'][:,0]
    ny = discMesh['nodalnvec'][:,1]
    nz = discMesh['nodalnvec'][:,2]
    
    try: 
    
        t1x = discMesh['nodaltvec1'][:,0]
        t1y = discMesh['nodaltvec1'][:,1]
        t1z = discMesh['nodaltvec1'][:,2]
        
        t2x = discMesh['nodaltvec2'][:,0]
        t2y = discMesh['nodaltvec2'][:,1]
        t2z = discMesh['nodaltvec2'][:,2]
        
        point_data={"n":np.vstack((nx,ny,nz)).T,
                    "t1":np.vstack((t1x,t1y,t1z)).T,
                    "t2":np.vstack((t2x,t2y,t2z)).T,
                    }    
    except KeyError:
         point_data={"n":np.vstack((nx,ny,nz)).T}
    
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/discNodesLocalCoord.vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data
        )