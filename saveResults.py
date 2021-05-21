#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 21 13:29:38 2021

@author: Alexis Blanc <alexis1.blanc@tum.de>
"""

def saveAnalyticresults(conf,lossy,f,p_analytic_array,ph_analytic_array, v_t_analytic_array, v_n_analytic_array, p_analytic,ph_analytic,v_t_analytic,v_n_analytic, SphericalPoints):
    """
    Save the analytical results in arrays. Used to clean up the code.

    """    
    
    if SphericalPoints: # if SphericalPoints is used a proper treatment is required
        if conf['constCoord'] == 0 or conf['constCoord'] == 1:
            if conf['numThetaPts'] == 1:
                try: p_analytic_array[:,f] = p_analytic[:,0]
                except IndexError: p_analytic_array[:,f] = p_analytic 
            else:
                for i in range(conf['numThetaPts']):               
                    p_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = p_analytic[:,i]   
        else:
            if conf['numPhiPts'] == 1:
                try: p_analytic_array[:,f] = p_analytic[:,0] 
                except IndexError: p_analytic_array[:,f] = p_analytic 
                
                if lossy:
                    try: ph_analytic_array[:,f] = ph_analytic[:,0] 
                    except IndexError: ph_analytic_array[:,f] = ph_analytic 
                    
                    try: v_t_analytic_array[:,f] = v_t_analytic[:,0]
                    except IndexError: v_t_analytic_array[:,f] = v_t_analytic
                    
                    try: v_n_analytic_array[:,f] = v_n_analytic[:,0]
                    except IndexError: v_n_analytic_array[:,f] = v_n_analytic
            else:    
                for i in range(conf['numPhiPts']):
                    try: p_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = p_analytic[:,0] 
                    except IndexError: p_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = p_analytic 
                    
                    if lossy:
                        try: ph_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = ph_analytic[:,0] 
                        except IndexError: ph_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = ph_analytic  
                        
                        try: v_t_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = v_t_analytic[:,0]
                        except IndexError: v_t_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = v_t_analytic
                        
                        try: v_n_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = v_n_analytic[:,0]
                        except IndexError: v_n_analytic_array[conf['numRadialPts']*i:conf['numRadialPts']*(i+1),f] = v_n_analytic

    else:
        try: p_analytic_array[:,f] = p_analytic[:,0]
        except IndexError: p_analytic_array[:,f] = p_analytic
        if lossy:
            try: ph_analytic_array[:,f] = ph_analytic[:,0] 
            except IndexError: ph_analytic_array[:,f] = ph_analytic                
            try: v_t_analytic_array[:,f] = v_t_analytic[:,0]
            except IndexError: v_t_analytic_array[:,f] = v_t_analytic
            try: v_n_analytic_array[:,f] = v_n_analytic[:,0]
            except IndexError: v_n_analytic_array[:,f] = v_n_analytic
