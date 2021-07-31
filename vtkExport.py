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
    result of the fieldpoint analysis inside continous nodes. 
    Note: The continous nodes can either come from an additional fieldpoint mesh or the 
    original geometry mesh.
    
    [in]   contMesh          Dictionary containing the continous field point mesh properties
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
    
    [in]   contMesh          Dictionary containing the continous field point mesh properties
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
    Exports "contGeometry.vtk" to the current directory showing the continous 
    geometry with its element edges and nodes.
    
    [in]   contMesh    Dictionary containing the continous geometry mesh properties
    """
    
    points = contMesh['nodes']
    cells = [(contMesh['elementType'], contMesh['elements'])]
    meshio.write_points_cells(
        "./out/contGeometry.vtk",
        points,
        cells) 
    
def vtkExport_discGeometry(discMesh,conf):
    """
    Exports "discGeometry.vtk" to the current directory showing the discontinous 
    physics mesh with its collocation points as nodes and artifical element edges drawn 
    between the nodes.
    Note: Since meshio doesn't know discontinous elements, an equivalent continous element type is used. 
    
    [in]   discMesh     Dictionary containing the discontinous physical mesh properties
    [in]   conf         Dictionary including all model configuration parameters
    """
    
    # find element type of discontinous mesh equivalent to meshio convention in readMesh()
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
    the discontinous physical nodes at which Robin boundary conditions are applied to 
    as point clouds. Additionally the value for the velocity and admittance boundary 
    conditions are stored.
    
    [in]   discMesh     Dictionary containing the discontinous physical mesh properties
    [in]   vs           Structural velocity value for boundary condition
    [in]   Y            Admittance value for boundary condition
    [in]   veloIdx      Discontinous node indices for velocity boundary condition
    [in]   admIdx       Discontinous node indices for admittance boundary condition       
    """
    
    x = discMesh['nodes'][:,0]
    y = discMesh['nodes'][:,1]
    z = discMesh['nodes'][:,2]
    pointsToVTK("./out/velocityBC", x[veloIdx], y[veloIdx], z[veloIdx], data = {"velocity_BC" : vs[veloIdx,0]})
    pointsToVTK("./out/admittanceBC", x[admIdx], y[admIdx], z[admIdx], data = {"admittance_BC" : Y.diagonal()[admIdx]})
            
def vtkExport_DiscBoundaryValues(conf,discMesh,p_a,name):
    """
    Exports ".vtk" as pressure on discontinous nodes
    """
   
    # find element type of discontinous mesh equivalent to meshio convention in readMesh()
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discMesh['nodes']
    cells = [(equivDiscElementType,discMesh['elements'])]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={'real_pressure': np.real(p_a),
                    'imag_pressure': np.imag(p_a),
                    'abs_pressure': np.abs(p_a),
                     }
        )
def vtkExport_velocity(discMesh,vs_n,vs_t1,vs_t2,name,conf,N,T1,T2):
    """
    Exports velocity on discontinous nodes of sphere case
    """
    vs_n = np.column_stack((vs_n,vs_n,vs_n))
    vs_t1 = np.column_stack((T1[:,[0]]*0,T1[:,[1]]*0,vs_t1))
    vs_t2 = np.column_stack((T2[:,[0]]*0,T2[:,[1]]*0,vs_t2))
    #vs_n = np.column_stack((N[:,[0]]*0,N[:,[1]]*0,vs_n))
    #vs_t1 = np.column_stack((T1[:,[0]]*0,T1[:,[1]]*0,vs_t1))
    #vs_t2 = np.column_stack((T2[:,[0]]*0,T2[:,[1]]*0,vs_t2))
    vs = np.sqrt(np.abs(vs_n)**2 + np.abs(vs_t1)**2 + np.abs(vs_t2)**2)
    # find element type of discontinous mesh equivalent to meshio convention in readMesh()
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.\
        point_data= { "vs_n" : vs_n,
                      "vs_t1" : vs_t1,
                      "vs_t2" : vs_t2,
                      "vs" : vs
                     })
def vtkExport_velocity_duct(discMesh,vs_n,vs_t1,vs_t2,name,conf,N,T1,T2):
    """
    Exports velocity on discontinous nodes of duct case
    """
    vs_n = np.column_stack((vs_n,N[:,[1]]*0,N[:,[2]]*0))
    vs_t1 = np.column_stack((vs_t1,T1[:,[1]]*0,T1[:,[2]]*0))
    vs_t2 = np.column_stack((vs_t2,T2[:,[1]]*0,T2[:,[2]]*0))
    vs = np.sqrt(np.abs(vs_n)**2 + np.abs(vs_t1)**2 + np.abs(vs_t2)**2)
    # find element type of discontinous mesh equivalent to meshio convention in readMesh()
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.\
        point_data= { "vs_n" : vs_n,
                      "vs_t1" : vs_t1,
                      "vs_t2" : vs_t2,
                      "vs" : vs
                     })

def vtkExport_V_velocity(discMesh,conf,vecn, vect1, vect2,N,T1,T2):
    """
    Exports "v_v.vtk" as viscous velocity in x, y, z and abs on discontinous nodes
    """
    v_vx = vecn[:,None]*N # + vect1[:,None]*T1[:,[0]] + vect2[:,None]*T2[:,[0]]
    v_vy = vect1[:,None]*T1 # + vect1[:,None]*T1[:,[1]] + vect2[:,None]*T2[:,[1]]
    v_vz = vect2[:,None]*T2 #[:,[2] + vect1[:,None]*T1[:,[2]] + vect2[:,None]*T2[:,[2]]
    v_v = v_vx + v_vy + v_vz #np.column_stack((v_vx,v_vy,v_vz))
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/v_v.vtk",
        points,
        cells,
       # Optionally provide extra data on points, cells, etc.
        point_data={"v_vx_real":np.real(v_vx),
                    "v_vx_imag":np.imag(v_vx),
                    "v_vx_abs":np.abs(v_vx),
                    "v_vy_real":np.real(v_vy),
                    "v_vy_imag":np.imag(v_vy),
                    "v_vy_abs":np.abs(v_vy),
                    "v_vz_real":np.real(v_vz),
                    "v_vz_imag":np.imag(v_vz),
                    "v_vz_abs":np.abs(v_vz),
                    "v_v_real":np.real(v_v),
                    "v_v_imag":np.imag(v_v),
                    "v_v_abs":np.abs(v_v)})

def vtkExport_Locvector(discMesh,conf,N,T1,T2):
    """
    Exports "locvector.vtk" as vectors in n,T1,T2 
    """
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/locvector.vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={"n":N,
                    "t1":T1,
                    "t2":T2})