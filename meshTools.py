# -*- coding: utf-8 -*-

import trimesh
import os

def normalInvert(file,fileFormat):
    """
    Updates the given mesh file w.r.t to its normal vector and saves the new mesh 
    file to current directory. By inverting the normal vector, the node numbering
    on the elements will be changed, too.
    Note: We use the convention of a normal vector always pointing into the complementary domain (Comsol does the opposite).
    
    [in]   file         filename of continuous geometry mesh (under ./meshes)
    [in]   fileFormat   mesh format of continuous geometry mesh (e.g. .msh, .stl)
    """
    
    file_path = os.path.join("meshes", file+"."+fileFormat)
    mesh = trimesh.load(file_path)
    mesh.invert()
    exportName = "invert_"+file+"."+"stl"
    trimesh.exchange.export.export_mesh(mesh, file_obj=exportName, file_type='stl') 
    
