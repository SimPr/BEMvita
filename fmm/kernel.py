import numpy as np
from numba import njit
from scipy.special import roots_legendre
from shapeIntFunc import get_N, get_dN, get_Ndisc, get_dN_mappedTriToQuad, getAllShapeIntFunctions
from localCoordinates import evalContLocCoord, evalDiscLocCoord, mappingQuadToTri, mappingTriToQuad, polarTrafoTriangle, calcJacobian, calcNvecJdet

######## ADDITIONAL ROUTINES FOR VISCOTHERMAL LOSSES ##########################

from shapeIntFunc import get_dNdisc
from localCoordinates import calc_dNdiscGlobal, calc_dNdiscTang, separateNodalCoordinates
from auxiliaryFunctions import calcDiagMatrixFromScalar, calcDiagMatrixFromArray
from scipy.sparse import lil_matrix, diags, linalg, csc_matrix

from kernel import findSingularity, getAllGaussPoints, viscothermalSingularIntegration, viscothermalRegularIntegration

def assembleViscothermalMatricesFMM(conf, discMesh, contMesh, numCollocFieldPoints, pointsCoord, performSing):
    GP_dict = getAllGaussPoints()  # 2D local coordinates, weights and total number of Gauss points
    shapeInt_dict = getAllShapeIntFunctions(conf, contMesh['elementType'], GP_dict)  # shape functions, interpolation functions and shape functions derivatives
    singNumGP_1D = 36  # 1D integration order for singular integration

    ## INITIALIZE ##
    print("Start assembling G, H matrices ...")
    numNodes = discMesh['numNodes']

    G_h = lil_matrix((numCollocFieldPoints, numNodes), dtype=complex)  # thermal single layer potential
    G_v = lil_matrix((numCollocFieldPoints, numNodes), dtype=complex)  # viscous single layer potential

    H_h = lil_matrix((numCollocFieldPoints, numNodes), dtype=complex)  # thermal double layer potential
    H_v = lil_matrix((numCollocFieldPoints, numNodes), dtype=complex)  # viscous double layer potential
    c0 = np.zeros(numCollocFieldPoints, dtype=float)  # integral free term (one for every cp, not depending on k)

    ## MATRIX ASSEMBLY ##
    for pte in range(numCollocFieldPoints):  # collocation/field point loop

        pCoord = pointsCoord[pte, :]  # collocation/field point coordinates
        singElem, DOF = findSingularity(discMesh['elements'], pte)

        for el in range(discMesh['numElements']):  # element loop

            # singularity check
            if performSing and el == singElem:
                isSingular = True
            else:
                isSingular = False

            # ... choose then the relevant integration technique (tbd: near singularity treatment)
            if isSingular:
                # singular integration via polar coordinate transformation with fix GP number
                g_el_a, g_el_h, g_el_v, h_el_a, h_el_h, h_el_v, c_el = viscothermalSingularIntegration(contMesh, conf, pCoord, el, DOF, GP_dict[singNumGP_1D])

            else:
                # regular Gauss integration with adaptive GP number
                g_el_a, g_el_h, g_el_v, h_el_a, h_el_h, h_el_v, c_el = viscothermalRegularIntegration(contMesh, conf, pCoord, el, GP_dict, shapeInt_dict)

            # fill matrices with element arrays
            idx = np.arange(discMesh['numNodPerEl'] * el, discMesh['numNodPerEl'] * (el + 1))

            if np.any(g_el_h != 0):
                G_h[pte, idx] = g_el_h
                H_h[pte, idx] = h_el_h
                G_v[pte, idx] = g_el_v
                H_v[pte, idx] = h_el_v
            c0[pte] += c_el

        if conf['intExt'] == -1:
            c0[pte] += 1  # complementary for exterior problems
        outputMsgC0 = 'Sum over ' + str(discMesh['numElements']) + ' elements at collocation/field point (' + str(pte + 1) + '/' + str(numCollocFieldPoints) + '): c0 = ' + str(
            np.round(c0[pte], 8))
        print(outputMsgC0)  # output message to check accuracy

    return G_h.tocsc(), G_v.tocsc(), H_h.tocsc(), H_v.tocsc(), c0


def assembleViscothermalSystem1VarPaFMM(conf, discMesh, G_h, G_v, H_h, H_v, c0, DT1, DT2, v_b_n, v_b_t1, v_b_t2):

    # create local variables for viscothermal constants
    phi_a = conf['phi_a']
    phi_h = conf['phi_h']
    tau_a = conf['tau_a']
    tau_h = conf['tau_h']
    del conf

    # calculate intermediate coefficients
    r_ah = tau_a / tau_h * phi_h  # scalar ratio for relation between acoustic and thermal pressure
    r_ah2 = phi_a - r_ah
    del phi_h, tau_a, tau_h

    # create local arrays for the nodal local coordinate components
    nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z = separateNodalCoordinates(discMesh)
    del discMesh

    H_h += diags(c0, format="csc")  # add the integral free term for H_h by creating a sparse diag matrix
    H_v += diags(c0, format="csc")  # add the integral free term for H_v by creating a sparse diag matrix
    del c0


    G_hinvH_h = linalg.spsolve(G_h, H_h)  # sparse direct solver
    del G_h, H_h
    G_vinvH_v = linalg.spsolve(G_v, H_v)
    del G_v, H_v

    # calc inverse of sparse matric to avoid inverting G_a
    MxInv = linalg.inv((G_vinvH_v.multiply(nx.T * nx + ny.T * ny + nz.T * nz)
                        + DT1.multiply(nx.T * t1x + ny.T * t1y + nz.T * t1z)
                        + DT2.multiply(nx.T * t2x + ny.T * t2y + nz.T * t2z)).tocsc())


    lhsFactor = (- G_hinvH_h.multiply(r_ah) + MxInv.dot(
        (G_vinvH_v.multiply(t1x.T * nx + t1y.T * ny + t1z.T * nz)
         + DT1.multiply(t1x.T * t1x + t1y.T * t1y + t1z.T * t1z)
         + DT2.multiply(t1x.T * t2x + t1y.T * t2y + t1z.T * t2z)) @ DT1.multiply(r_ah2)
        + (G_vinvH_v.multiply(t2x.T * nx + t2y.T * ny + t2z.T * nz)
           + DT1.multiply(t2x.T * t1x + t2y.T * t1y + t2z.T * t1z)
           + DT2.multiply(t2x.T * t2x + t2y.T * t2y + t2z.T * t2z)) @ DT2.multiply(r_ah2))).toarray()

    rhsFactor = (v_b_n + MxInv.dot(
        (G_vinvH_v.multiply(t1x.T * nx + t1y.T * ny + t1z.T * nz)
         + DT1.multiply(t1x.T * t1x + t1y.T * t1y + t1z.T * t1z)
         + DT2.multiply(t1x.T * t2x + t1y.T * t2y + t1z.T * t2z)) @ v_b_t1
        + (G_vinvH_v.multiply(t2x.T * nx + t2y.T * ny + t2z.T * nz)
           + DT1.multiply(t2x.T * t1x + t2y.T * t1y + t2z.T * t1z)
           + DT2.multiply(t2x.T * t2x + t2y.T * t2y + t2z.T * t2z)) @ v_b_t2)).toarray()


    return lhsFactor, rhsFactor, phi_a
