#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 17:03:20 2020

@author: Simone Preuss <simone.preuss@tum.de>
"""

import numpy as np

def discreteErrorNorm(referenceSol,numericSol,m):
    """
    Evaluates the relative and absolute error in discrete points according to a given norm.
    Remark: For complex-valued quantities, the calculated error will indicate the 
    error wrt to amplitude and phase.
    Taken from Marburg2017 pp. 105-106, DOI: 10.1007/978-3-319-59038-7_3
    
    [in]   referenceSol    Array of reference values
    [in]   numericSol      Array of numerical solution
    [in]   m               Norm for error evaluation
    [out]  eps             Absolute error
    [out]  epsRel          Relative error in %
    """
    
    assert len(referenceSol) == len(numericSol), 'Warning: Cannot handle different array lengths of reference and numerical solution!'
    
    Nn = len(referenceSol)
    eps = (np.sum(np.abs(referenceSol - numericSol)**m,axis=0)/Nn)**(1/m)
    refNorm = (np.sum(np.abs(referenceSol)**m,axis=0)/Nn)**(1/m)
    epsRel = eps/refNorm*100

    return eps, epsRel