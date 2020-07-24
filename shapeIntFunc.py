#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 14:22:11 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""
import numpy as np

def Ni(eltype, eta):
    """
    Evaluate shape function for continous nodes at current point in isoparametric space
    """
    etaX,etaY = [*eta[:]]

    shapeFunc ={    
        # 1D
        "line": np.array([[1/2 - etaX/2],[etaX/2 + 1/2]]), # 2-node line
        "line3": np.array([[etaX*(etaX/2 - 1/2)],[-(etaX - 1)*(etaX + 1)],[etaX*(etaX/2 + 1/2)]]), # 3-node second order line
        # 2D
        "triangle":np.array([[1 - etaX - etaY],[etaX],[etaY]]), # 3-node triangle
        "quad": np.array([[(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                    [-(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                    [(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                    [-(etaY/2 + 1/2)*(etaX/2 - 1/2)]]), # 4-node quadrangle
        "triangle6": np.array([[(1 - etaX - etaY) * (1 - 2*etaX - 2*etaY)],
                    [etaX * (2*etaX - 1)],
                    [etaY * (2*etaY - 1)],
                    [4 * etaX * (1 - etaX - etaY)],
                    [4 * etaX * etaY],
                    [4 * etaY * (1 - etaX - etaY)]]), # 6-node second order triangle
        "quad8": np.array([[etaY*etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                         [etaY*etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2)],
                         [-etaY*(etaY/2 - 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 + 1/2)*(etaY - 1)*(etaY + 1)],
                         [-etaY*(etaY/2 + 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 - 1/2)*(etaY - 1)*(etaY + 1)]]),  # 8-node second order quadrangle
        "quad9": np.array([[etaY*etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2)],
                         [etaY*etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2)],
                         [etaY*etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2)],
                         [-etaY*(etaY/2 - 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 + 1/2)*(etaY - 1)*(etaY + 1)],
                         [-etaY*(etaY/2 + 1/2)*(etaX - 1)*(etaX + 1)],
                         [-etaX*(etaX/2 - 1/2)*(etaY - 1)*(etaY + 1)],
                         [(etaY - 1)*(etaY + 1)*(etaX - 1)*(etaX + 1)]]) # 9-node second order quadrangle
    }
    return shapeFunc.get(eltype, 'Not supported type')

def dNi(eltype, eta):
    """
    Evaluate jacobian (shape function derivative) for continous nodes at current point in isoparametric space
    """
    etaX,etaY = [*eta[:]]

    shapeFuncDer ={    
        # 1D
        "line": np.array([[-1/2],[1/2]]), # 2-node line
        "line3": np.array([[etaX - 1/2],[-2*etaX],[etaX + 1/2]]), # 3-node second order line
        # 2D
        "triangle":np.array([[-1, -1],[1, 0],[0, 1]]), # 3-node triangle
        "quad": np.array([[etaY/4 - 1/4,   etaX/4 - 1/4],
                    [1/4 - etaY/4, - etaX/4 - 1/4],
                    [etaY/4 + 1/4,   etaX/4 + 1/4],
                    [- etaY/4 - 1/4, 1/4 - etaX/4]]), # 4-node quadrangle
        "triangle6": np.array([[4*etaY + 4*etaX - 3, 4*etaY + 4*etaX - 3],
                          [4*etaX - 1, 0],
                          [0, 4*etaY - 1],
                          [4 - 8*etaX - 4*etaY, -4*etaX],
                          [4*etaY, 4*etaX],
                          [-4*etaY, 4 - 4*etaX - 8*etaY]]), # 6-node second order triangle
        "quad8": np.array([[etaY*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [etaY*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [- etaY*(etaY/2 - 1/2)*(etaX - 1) - etaY*(etaY/2 - 1/2)*(etaX + 1), - (etaY/2 - 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 + 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 + 1/2)*(etaY - 1) - etaX*(etaX/2 + 1/2)*(etaY + 1)],
                          [- etaY*(etaY/2 + 1/2)*(etaX - 1) - etaY*(etaY/2 + 1/2)*(etaX + 1), - (etaY/2 + 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 - 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 - 1/2)*(etaY - 1) - etaX*(etaX/2 - 1/2)*(etaY + 1)]]),  # 8-node second order quadrangle
        "quad9": np.array([[etaY*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [etaY*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 - 1/2))/2, etaX*(etaY/2 - 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 + 1/2) + (etaY*etaX*(etaX/2 + 1/2))/2],
                          [etaY*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaY/2 + 1/2))/2, etaX*(etaY/2 + 1/2)*(etaX/2 - 1/2) + (etaY*etaX*(etaX/2 - 1/2))/2],
                          [- etaY*(etaY/2 - 1/2)*(etaX - 1) - etaY*(etaY/2 - 1/2)*(etaX + 1), - (etaY/2 - 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 + 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 + 1/2)*(etaY - 1) - etaX*(etaX/2 + 1/2)*(etaY + 1)],
                          [- etaY*(etaY/2 + 1/2)*(etaX - 1) - etaY*(etaY/2 + 1/2)*(etaX + 1), - (etaY/2 + 1/2)*(etaX - 1)*(etaX + 1) - (etaY*(etaX - 1)*(etaX + 1))/2],
                          [- (etaX/2 - 1/2)*(etaY - 1)*(etaY + 1) - (etaX*(etaY - 1)*(etaY + 1))/2, - etaX*(etaX/2 - 1/2)*(etaY - 1) - etaX*(etaX/2 - 1/2)*(etaY + 1)],
                          [(etaY - 1)*(etaY + 1)*(etaX - 1) + (etaY - 1)*(etaY + 1)*(etaX + 1), (etaY - 1)*(etaX - 1)*(etaX + 1) + (etaY + 1)*(etaX - 1)*(etaX + 1)]]) # 9-node second order quadrangle
    }
    return shapeFuncDer.get(eltype, 'Not supported type')




def NiDisc(eltype,alpha,eta):
    """
    Evaluate interpolation function (shape function for discontinous nodes) at current collocation point in isoparametric space
    """
    etaX,etaY = [*eta[:]]
    etaZ = 1 - alpha

    intFunc ={    
        # 1D
        #"line": np.array(), # 2-node line
        #"line3": np.array(), # 3-node second order line
        # 2D
        "triangle":np.array([[(1-etaX-etaY-alpha)/(1-3*alpha)],
                             [(etaX-alpha)/(1-3*alpha)],
                             [(etaY-alpha)/(1-3*alpha)]]), # 3-node triangle
        "quad": np.array([[(1/2 - etaX/(2*etaZ))*(1/2 - etaY/(2*etaZ))],
                          [(1/2 + etaX/(2*etaZ))*(1/2 - etaY/(2*etaZ))],
                          [(1/2 + etaX/(2*etaZ))*(1/2 + etaY/(2*etaZ))],
                          [(1/2 - etaX/(2*etaZ))*(1/2 + etaY/(2*etaZ))]]), # 4-node quadrangle
        "triangle6": np.array([[(1-etaX-etaY-alpha)/(1-3*alpha)*(2*(1-etaX-etaY-alpha)/(1-3*alpha)-1)],
                               [(etaX-alpha)/(1-3*alpha)*(2*(etaX-alpha)/(1-3*alpha)-1)],
                               [(etaY-alpha)/(1-3*alpha)*(2*(etaY-alpha)/(1-3*alpha)-1)],
                               [4*(etaX-alpha)/(1-3*alpha)*(1-etaX-etaY-alpha)/(1-3*alpha)],
                               [4*(etaX-alpha)/(1-3*alpha)*(etaY-alpha)/(1-3*alpha)],
                               [4*(etaY-alpha)/(1-3*alpha)*(1-etaX-etaY-alpha)/(1-3*alpha)]]), # 6-node second order triangle
        "quad8": np.array([[(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))]]),  # 8-node second order quadrangle
        "quad9": np.array([[(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) - etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) + etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(etaY**2/(2*etaZ**2) + etaY/(2*etaZ))],
                          [(etaX**2/(2*etaZ**2) - etaX/(2*etaZ))*(1-(etaY**2/etaZ**2))],
                          [(1-(etaX**2/etaZ**2))*(1-(etaY**2/etaZ**2))]]) # 9-node second order quadrangle
    }
    return intFunc.get(eltype, 'Not supported type')

def dNi_MappedTri(eltype, eta):
    """
    Evaluate jacobian (shape function derivative) for continous nodes at current point in isoparametric space.
    The nodes were mapped from triangle coordinates into iso quad elements, by projecting corner 
    gamma1 = gamma2 = 0 onto side etaX = -1 (do Rego Silva p. 23), which results in a different derivation.
    """
    etaX,etaY = [*eta[:]]
    
    mappedShapeFuncDer ={
        # 2D
        "triangle": np.array([[-0.5, 0.0],[0.25*(1-etaY), 0.25*(-1-etaX)],[0.25*(1+etaY), 0.25*(1+etaX)]]), # 3-node triangle
        #"triangle6": np.array() # 6-node second order triangle
    }
    return mappedShapeFuncDer.get(eltype, 'Not supported type')


