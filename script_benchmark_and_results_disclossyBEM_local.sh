#!/bin/bash
LOG_FILE=./sphere_local_losses_1x1_results_disc.log
exec > >(tee ${LOG_FILE}) 2>&1
/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m_coarser.vtu'
/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m_coarse.vtu'
/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m.vtu'
/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m_fine.vtu'
/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m_finer.vtu'
#/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m_4p5k.vtu'
#/usr/bin/time -v python mainSphere_lossy.py 'sphere_1m_extremely_fine.vtu'