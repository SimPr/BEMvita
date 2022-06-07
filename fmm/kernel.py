import numpy as np
from shapeIntFunc import get_N, get_dN, get_Ndisc, get_dN_mappedTriToQuad, getAllShapeIntFunctions
from localCoordinates import evalDiscLocCoord, mappingQuadToTri, mappingTriToQuad, polarTrafoTriangle, calcJacobian, calcNvecJdet
from localCoordinates import separateNodalCoordinates
from scipy.sparse import lil_matrix, diags, linalg

from kernel import findSingularity, getAllGaussPoints, getAdaptiveGaussPoints, evalDecisionCriterion

"""
FMM specific functions adapted from kernel.py.
kernel.py contains detailed documentation about the functions.

The major differences are:
FMM does not need acoustic matrices G_a and H_a as calculations involving them are done by the FMM instead.
Since the dense acoustic matrices are not required, the sparse matrix calculation can be sped up by skipping entries based on the boundary layer thickness.
The function assembleViscothermalSystem1VarPaFMM instead returns the required input parameter to start the FMM calculation.
"""


def viscothermalIntegrationKernelFMM(pCoord, elCoord, weightGP, shapeFunc, intFunc, shapeFuncDeriv, intExt:int, k_h:complex, k_v:complex):
    GPcoord = shapeFunc @ elCoord  # discontinuous nodal coordinates of the mapped element in real space

    # Jacobian determinant for isoparametric mapping
    # unit normal vector in Gauss points x
    J = calcJacobian(shapeFuncDeriv, elCoord)
    nxVec_unit, Jdet = calcNvecJdet(J, intExt)

    # Green's function (fundamental solution) G and its derivative dG
    # as well as the first derivative of the Laplace Kernel dG0
    # w.r.t. the normal vector nx (do Rego Silva p. 10)
    rVec = GPcoord - pCoord  # source point - receiver point (collocation or field point)
    r = np.linalg.norm(rVec, axis=1)  # |x-y|
    drdnx = np.sum(rVec / r[:, None] * nxVec_unit, axis=1)

    G_h = 1. / (4. * np.pi * r) * np.exp(1j * k_h * r)
    dGdnx_h = G_h * (1j * k_h * r - 1.) / r * drdnx
    G_v = 1. / (4. * np.pi * r) * np.exp(1j * k_v * r)
    dGdnx_v = G_v * (1j * k_v * r - 1.) / r * drdnx

    # element matrices
    integrationFactor = intFunc * Jdet[:, None] * weightGP[:, None]
    g_el_h = G_h[:, None] * integrationFactor
    h_el_h = dGdnx_h[:, None] * integrationFactor
    g_el_v = G_v[:, None] * integrationFactor
    h_el_v = dGdnx_v[:, None] * integrationFactor

    return np.sum(g_el_h, axis=0), np.sum(g_el_v, axis=0), np.sum(h_el_h, axis=0), np.sum(h_el_v, axis=0),  # summation over all Gauss points


def viscothermalRegularIntegrationFMM(contMesh, conf, pCoord, el, GP_dict, shapeInt_dict):
    elindices = contMesh['elements'][el, :]  # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :]  # cont nodal coordinates of the current element

    x = elCoord - pCoord
    R = np.min(np.sqrt(np.sum(x * x, axis=1)))

    # use boundary layer thickness to speed up calculation
    # the influences outside the boundary layer thickness is negligibly small.
    if R > 20 * max(conf['delta_v'], conf['delta_h']):
        return 0, 0, 0, 0

    # get 2D polynomial transformed local coordinates, weights and total number of Gauss points (number depending on colloc source point distance)
    weightGP, numGP_1D = getAdaptiveGaussPoints(elCoord, pCoord, GP_dict)

    # get shape functions, interpolation functions and shape functions derivatives depending on adaptive GP number
    shapeFunc, intFunc, shapeFuncDeriv = shapeInt_dict[numGP_1D].values()

    # element matrices and integral free term
    g_el_h, g_el_v, h_el_h, h_el_v = viscothermalIntegrationKernelFMM(pCoord, elCoord, weightGP, shapeFunc, intFunc, shapeFuncDeriv, conf['intExt'], conf['k_h'], conf['k_v'])

    return g_el_h, g_el_v, h_el_h, h_el_v


def viscothermalSingularIntegrationFMM(contMesh, conf, cpCoord, el, DOF, singGP_dict):
    numNodes = conf['numPhysNodes']

    etaCP_sing = evalDiscLocCoord(conf['elementShape'], conf['polynomialOrder'], conf['numPhysNodes'], conf['discAlpha'])[DOF,
                 :]  # isoparametric space coord of singular collocation point
    if conf['elementShape'] == 'triangular':
        etaCP_sing = mappingTriToQuad(etaCP_sing)  # overwrite eta by mapping local triangle coords of CP onto quad to ensure funct. of polarTrafoTriangle

    elindices = contMesh['elements'][el, :]  # cont node ids of the current element
    elCoord = contMesh['nodes'][elindices, :]  # cont nodal coordinates of the current element

    etaGP, weightGP, numGP_2D = singGP_dict.values()  # get 2D local coordinates, weights and total number of Gauss points for fix singNumGP

    # initialize
    g_el_h = np.zeros((numNodes), dtype=complex)
    g_el_v = np.zeros((numNodes), dtype=complex)
    h_el_h = np.zeros((numNodes), dtype=complex)
    h_el_v = np.zeros((numNodes), dtype=complex)

    numTri = 4  # number triangles on (quadrilaterial) element

    for tri in range(numTri):  # triangle loop

        etaTri, JdetTri = polarTrafoTriangle(etaCP_sing, etaGP, tri)  # polar transformation on triangle elements

        # since Gauss points coordinates get polar transformed for each triangle shape/int functions cannot be precaluculated so easily like in regularIntegration()
        # shape function derivative
        if conf['elementShape'] == 'triangular':
            shapeFuncDeriv = get_dN_mappedTriToQuad(contMesh['elementType'], etaTri)  # shape function derivative for jacobian
            etaTri = mappingQuadToTri(etaTri)  # overwrite eta with local quad Gauss point coordinates mapped onto triangle element
        else:
            shapeFuncDeriv = get_dN(contMesh['elementType'], etaTri)

        # shape function
        shapeFunc = get_N(contMesh['elementType'], etaTri)

        # interpolation function
        intFunc = get_Ndisc(conf['elementShape'], conf['polynomialOrder'], numNodes, conf['discAlpha'], etaTri)

        g_el_h_Tri, g_el_v_Tri, h_el_h_Tri, h_el_v_Tri = viscothermalIntegrationKernelFMM(cpCoord, elCoord, weightGP * JdetTri, shapeFunc, intFunc, shapeFuncDeriv, conf['intExt'],
                                                                                          conf['k_h'], conf['k_v'])

        # element matrices
        g_el_h += g_el_h_Tri
        g_el_v += g_el_v_Tri
        h_el_h += h_el_h_Tri
        h_el_v += h_el_v_Tri

    return g_el_h, g_el_v, h_el_h, h_el_v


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
    c0 = np.ones(numCollocFieldPoints, dtype=float) * 0.5  # integral free term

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
                g_el_h, g_el_v, h_el_h, h_el_v = viscothermalSingularIntegrationFMM(contMesh, conf, pCoord, el, DOF, GP_dict[singNumGP_1D])

            else:
                # regular Gauss integration with adaptive GP number
                g_el_h, g_el_v, h_el_h, h_el_v = viscothermalRegularIntegrationFMM(contMesh, conf, pCoord, el, GP_dict, shapeInt_dict)

            # fill matrices with element arrays
            idx = np.arange(discMesh['numNodPerEl'] * el, discMesh['numNodPerEl'] * (el + 1))

            if np.any(g_el_h != 0):
                G_h[pte, idx] = g_el_h
                H_h[pte, idx] = h_el_h
                G_v[pte, idx] = g_el_v
                H_v[pte, idx] = h_el_v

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
           + DT2.multiply(t2x.T * t2x + t2y.T * t2y + t2z.T * t2z)) @ v_b_t2)).toarray().flatten()

    return lhsFactor, rhsFactor, phi_a
