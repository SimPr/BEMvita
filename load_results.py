#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar  8 13:02:49 2024

@author: simonep
"""

import numpy as np
from errorMeasures import discreteErrorNorm
#from scipy.sparse import load_npz
    
with open("errors_disc.txt", 'a+') as f: 
    f.write("DOFs"+ '\t' "freq" + '\t' "epsRel_pa" + '\t' "epsRel_vvn" + '\t' "epsRel_vvt" + '\t' "epsRel_vv" +'\n')
    for freq in [100,1000]:
        for DOFs in [1476,2784,5040,7920,16764,27036,39180]:
            exportName = "sphere_"+str(DOFs)+"DOFs_"+str(freq)+"Hz"
            epsRel_p_a = np.load('./'+exportName+'/epsRel_p_a.npy')
            epsRel_v_vn = np.load('./'+exportName+'/epsRel_v_vn.npy')
            epsRel_v_vt = np.load('./'+exportName+'/epsRel_v_vt.npy')
            vvx = np.load('./'+exportName+'/v_vx_array.npy')
            vvy = np.load('./'+exportName+'/v_vy_array.npy')
            vvz = np.load('./'+exportName+'/v_vz_array.npy')
            vvnAN = np.load('./'+exportName+'/v_vn_analytic_array.npy')
            vvtAN = np.load('./'+exportName+'/v_vt_analytic_array.npy')
            vv = np.sqrt(vvx**2 + vvy**2 + vvz**2)
            vvAN = np.sqrt(vvnAN**2 + vvtAN**2)
            eps_v_v, epsRel_v_v = discreteErrorNorm(vvAN,vv,2)
            
            f.write(str(DOFs) + '\t' +  str(freq) + '\t' + str(epsRel_p_a[0]) + '\t' + str(epsRel_v_vn[0]) + '\t' + str(epsRel_v_vt[0]) +  '\t' + str(epsRel_v_v[0]) + '\n')