#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thur Nov 18 15:43:50 2021

@author: Simone Preuss <simone.preuss@tum.de>
"""

def test_shapeFunctions():
    """
    Check if shape functions (continuous Lagrangian polynomials) 
    evaluated at defining geometrical nodes give 1 as output. 
    """
    
    import numpy as np
    from shapeIntFunc import get_N
    from localCoordinates import evalContLocCoord
    
    for elementType in ["triangle","quad","triangle6","quad9"]:           

        etaCont = evalContLocCoord(elementType)
        N = get_N(elementType,etaCont)
        
        if np.all(np.abs(N-np.eye(N.shape[0]))>10e-17): 
            raise Exception("Shape function is broken for "+elementType+" elements!")    


def test_interpolationFunctions():
    """
    Check if interpolation functions (discontinuous Lagrangian polynomials)
    evaluated at defining physical nodes give 1 as output. 
    """
    
    import numpy as np
    from shapeIntFunc import get_Ndisc
    from configFunctions import getDiscAlpha
    from localCoordinates import evalDiscLocCoord
    
    shape = "triangular"
    
    for p,n in [(0,1),(1,3),(2,6)]:           

        alpha = getDiscAlpha(p,shape)
        etaDisc = evalDiscLocCoord(shape,p,n,alpha)
        Ndisc = get_Ndisc(shape,p,n,alpha,etaDisc)
        
        if np.all(np.abs(Ndisc-np.eye(n))>10e-17): 
            raise Exception("Interpolation function is broken for triangles of order "+str(p)+"!")
   
    shape = "quadrilateral"    
    for p,n in [(0,1),(1,4),(2,9)]:           

        alpha = getDiscAlpha(p,shape)
        etaDisc = evalDiscLocCoord(shape,p,n,alpha)
        Ndisc = get_Ndisc(shape,p,n,alpha,etaDisc)
        
        if np.all(np.abs(Ndisc-np.eye(n))>10e-17): 
            raise Exception("Interpolation function is broken for quadrilaterals of order "+str(p)+" with "+str(n)+" physical nodes!")
          
    
if __name__ == "__main__": # root process to call from terminal with arguments 
    import sys
    test_shapeFunctions()
    test_interpolationFunctions()