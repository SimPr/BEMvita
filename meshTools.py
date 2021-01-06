# -*- coding: utf-8 -*-

import trimesh
import os

def normalInvert(file,fileFormat):
    
    file_path = os.path.join("meshes", file+"."+fileFormat)
    mesh = trimesh.load(file_path)
    mesh.invert()
    exportName = "invert_"+file+"."+"stl"
    trimesh.exchange.export.export_mesh(mesh, file_obj=exportName, file_type='stl') 
    
