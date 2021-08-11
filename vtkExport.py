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
from lossymatrices import transGlobtoLoc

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
                    'abs_pressure': np.absolute(nodalPressure)}
        # cell_data=cell_data,
        # field_data=field_data
        )
    
def vtkExport_ContNodesBoundaryValues_velocity(contMesh,v_x_fp,v_y_fp,v_z_fp,f,name):
    """
    Exports .vtk file showing the nodal values for the numerically calculated 
    real, imaginary and absolute viscous velocity The numerical "point" solution is the 
    result of the fieldpoint analysis inside continous nodes/fieldpoints. 
    Note: The continous nodes can either come from an additional fieldpoint mesh or the 
    original geometry mesh.
    
    [in]   contMesh          Dictionary containing the continous field point mesh properties
    [in]   v_x_fp            Viscous velocity along the x-axis computed inside continuous nodes/fieldpoints
    [in]   v_y_fp            Viscous velocity along the y-axis computed inside continuous nodes/fieldpoints
    [in]   v_z_fp            Viscous velocity along the z-axis computed inside continuous nodes/fieldpoints
    [in]   f                 Frequency under study
    [in]   name              Export file name
    """
    
    viscous_velocity = np.sqrt(v_x_fp[:,f]**2 + v_y_fp[:,f]**2+v_z_fp[:,f]**2)
    
    points = contMesh['nodes']
    cells = [(contMesh['elementType'], contMesh['elements'])]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={'v_v_real_fieldpoint': np.real(viscous_velocity),
                    'v_v_imag_fieldpoint': np.imag(viscous_velocity),
                    'v_v_abs_fieldpoint': np.abs(viscous_velocity)}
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
                    'abs_pressure': [np.absolute(nodalPressure)]}
        )
    
def vtkExport_DiscBoundaryValues(conf,discMesh,p_array,f,name):
    """
    Exports .vtk file showing the numerically calculated real, imaginary and 
    absolute acoustic pressure per element on each discontinuous node
    
    [in]   discMesh          Dictionary containing the discontinous field point mesh properties
    [in]   p_array           Array of nodal complex pressure values representing the solution
    [in]   f                 Frequency under study
    [in]   name              Export file name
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
        point_data={'real_acoustic_pressure_surface': np.real(p_array[:,f]),
                    'imag_acoustic_pressure_surface': np.imag(p_array[:,f]),
                    'abs_acoustic_pressure_surface': np.abs(p_array[:,f]),
                     }
        )

def vtkExport_DiscBoundaryValuesOnPoints(conf,elements,discPointsCoord,p_array,f,name):
    """
    Exports .vtk file showing the numerically calculated real, imaginary and 
    absolute acoustic pressure per element on previously selected discontinuous node
    
    [in]   conf              Dictionary including all model configuration parameters
    [in]   elements          Array including the numbering of the elements corresponding to the nodes (it's just purely formal)
    [in]   discPointsCoord   Selected discontinuous nodes
    [in]   p_array           Array of nodal complex pressure values representing the solution
    [in]   f                 Frequency under study
    [in]   name              Export file name
    """
    # find element type of discontinous mesh equivalent to meshio convention in readMesh()
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discPointsCoord
    cells = [(equivDiscElementType,elements)]
    meshio.write_points_cells(
        "./out/"+name+".vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={'real_acoustic_pressure_surface': np.real(p_array[:,f]),
                    'imag_acoustic_pressure_surface': np.imag(p_array[:,f]),
                    'abs_acoustic_pressure_surface': np.abs(p_array[:,f]),
                     }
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
    
def vtkExport_discPoints(elements,discPointsCoord,conf):
    """
    Exports "discPoints.vtk" to the current directory showing the discontinous 
    physics mesh for specific points with its collocation points as nodes and artifical element edges drawn 
    between the nodes.
    Note: Since meshio doesn't know discontinous elements, an equivalent continous element type is used. 
    
    [in]   elements          Array including the numbering of the elements corresponding to the nodes (it's just purely formal)
    [in]   discPointsCoord   Selected discontinuous nodes    
    [in]   conf              Dictionary including all model configuration parameters    
    """
    
    # find element type of discontinous mesh equivalent to meshio convention in readMesh()
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discPointsCoord
    cells = [(equivDiscElementType, elements)]
    meshio.write_points_cells(
        "./out/discPoints.vtk",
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
            
def vtkExport_nodalVec(discMesh,conf,nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z):
    """
    Exports .vtk file showing the nodal vectors at the discontinuous nodes. The numerical "point" solution is the 
    result of the fieldpoint analysis inside continous nodes. 
    Note: The continous nodes can either come from an additional fieldpoint mesh or the 
    original geometry mesh.
    
    [in]   discMesh          Dictionary containing the discontinous physical mesh properties
    [in]   conf              Dictionary including all model configuration parameters
    [in]   nx                Vector containing the x coordinates of each nodal normal vector
    [in]   ny                Vector containing the y coordinates of each nodal normal vector
    [in]   nz                Vector containing the z coordinates of each nodal normal vector
    [in]   t1x               Vector containing the x coordinates of each nodal tangential vector in etaX direction
    [in]   t1y               Vector containing the y coordinates of each nodal tangential vector in etaX direction
    [in]   t1z               Vector containing the z coordinates of each nodal tangential vector in etaX direction
    [in]   t2x               Vector containing the x coordinates of each nodal tangential vector in etaY direction
    [in]   t2y               Vector containing the y coordinates of each nodal tangential vector in etaY direction
    [in]   t2z               Vector containing the z coordinates of each nodal tangential vector in etaY direction
    """
    
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/discnodalVec.vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={"n":np.vstack((nx,ny,nz)).T,
                    "t1":np.vstack((t1x,t1y,t1z)).T,
                    "t2":np.vstack((t2x,t2y,t2z)).T,
                    }
        # cell_data=cell_data,
        # field_data=field_data
        )

def vtkExport_BC(discMesh,conf,v0,nz,t1z,t2z):
    """
    Exports .vtk file showing the displacement of the sphere along z axis.
    
    [in]   discMesh          Dictionary containing the discontinous physical mesh properties
    [in]   conf              Dictionary including all model configuration parameters
    [in]   nz                Vector containing the z coordinates of each nodal normal vector
    [in]   t1z               Vector containing the z coordinates of each nodal tangential vector in etaX direction
    [in]   t2z               Vector containing the z coordinates of each nodal tangential vector in etaY direction
    """
    
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/BC.vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={"v0_z":v0*np.vstack((t1z,t2z,nz)).T,
                    }
        # cell_data=cell_data,
        # field_data=field_data
        )
    
def vtkExport_viscous_velocity(discMesh,conf,f,vx_array,vy_array,vz_array,t1x,t1y,t1z,t2x,t2y,t2z,nx,ny,nz):
    """
    Exports .vtk file showing the viscous velocity computed on the surface of the sphere
    
    [in]   discMesh          Dictionary containing the discontinous physical mesh properties
    [in]   conf              Dictionary including all model configuration parameters
    [in]   f                 Frequency under study
    [in]   vx_array          Viscous velocity along the x-axis
    [in]   vy_array          Viscous velocity along the y-axis
    [in]   vz_array          Viscous velocity along the z-axis
    [in]   t1x               Vector containing the x coordinates of each nodal tangential vector in etaX-direction
    [in]   t1y               Vector containing the y coordinates of each nodal tangential vector in etaX-direction
    [in]   t1z               Vector containing the z coordinates of each nodal tangential vector in etaX-direction
    [in]   t2x               Vector containing the x coordinates of each nodal tangential vector in etaY-direction
    [in]   t2y               Vector containing the y coordinates of each nodal tangential vector in etaY-direction
    [in]   t2z               Vector containing the z coordinates of each nodal tangential vector in etaY-direction
    [in]   nx                Vector containing the x coordinates of each nodal normal vector
    [in]   ny                Vector containing the y coordinates of each nodal normal vector
    [in]   nz                Vector containing the z coordinates of each nodal normal vector
    """    
    equivDiscElementType = getElementType(conf['elementShape'],conf['numPhysNodes'])
    vecn, vect1, vect2 = transGlobtoLoc(nx,ny,nz,t1x,t1y,t1z,t2x,t2y,t2z,vx_array[:,f],vy_array[:,f],vz_array[:,f])
    viscous_velocity = vect1[:,None]*np.vstack((t1x,t1y,t1z)).T + vect2[:,None]*np.vstack((t2x,t2y,t2z)).T + vecn[:,None]*np.vstack((nx,ny,nz)).T
    
    points = discMesh['nodes']
    cells = [(equivDiscElementType, discMesh['elements'])]
    meshio.write_points_cells(
        "./out/Viscous_Velocity_Surface.vtk",
        points,
        cells,
        # Optionally provide extra data on points, cells, etc.
        point_data={"v_v_real_surface":np.real(viscous_velocity),
                    "v_v_imag_surface":np.imag(viscous_velocity),
                    "v_v_abs_surface":np.abs(viscous_velocity)}
        # cell_data=cell_data,
        # field_data=field_data
        )