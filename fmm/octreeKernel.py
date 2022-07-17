import math
from fmm.const import *
from numba import prange
from fmm.numbaHelper import njit, cache
import numpy as np

"""
Numba functions that reference each other should be in the same source file. Cached numba functions are only updated,
if the source file is edited. So if function f references function g in a different file and g is changed, f will not
be updated.
"""


"""
Spherical coordinates are given as (r,theta,phi), where:
r = radius
theta = polar angle
phi = azimuthal angle
This convention is commonly used in physics.
"""

factorials = np.zeros(128, dtype=np.float64)
doubleFactorials = np.zeros(128, dtype=np.float64)


def initConstants():
    factorials[0] = 1
    doubleFactorials[0] = 1
    doubleFactorials[1] = 1
    for i in range(1, len(factorials)):
        factorials[i] = i * factorials[i - 1]
    for i in range(2, len(doubleFactorials)):
        doubleFactorials[i] = i * doubleFactorials[i - 2]


initConstants()


@njit("(c16,)", nogil=True, cache=cache)
def custom_gamma(z):
    """
    Implements the gamma function, because scipy.special.gamma does not allow caching in numba.
    Uses Lanczos approximation:
    https://en.wikipedia.org/wiki/Lanczos_approximation
    """
    p = np.asarray([676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905,
                    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7])

    pLength = 8

    EPSILON = 1e-07

    if z.real < 0.5:
        y = np.pi / (np.sin(np.pi * z) * custom_gamma(1 - z))  # Reflection formula
    else:
        z -= 1
        x = 0.99999999999980993
        for i in range(pLength):
            pval = p[i]
            div = (z + i + 1)
            if np.abs(div) < 0.001:
                div = 1
            x += pval / div
        t = z + pLength - 0.5
        y = np.sqrt(2 * np.pi) * t ** (z + 0.5) * np.exp(-t) * x
    if np.abs(y.imag) <= EPSILON:
        y = y.real + 0j
    return y


@njit("(f8,c16[::1])", nogil=True, cache=cache)
def custom_jv(n, z):
    """
    Based on:
    Hongxue Cai (2022). Bessel Function of Complex Order and Argument
    (https://www.mathworks.com/matlabcentral/fileexchange/9515-bessel-function-of-complex-order-and-argument),
    MATLAB Central File Exchange. Retrieved July 16, 2022.
    """
    kMax = 100
    tol = 1e-8
    Np = len(z)
    result = np.zeros(Np, dtype=np.complex128)
    for m in range(Np):
        result[m] = 0
        for k in range(kMax):
            last = result[m]
            result[m] += (-0.25 * z[m] * z[m]) ** k / (custom_gamma(k + 1.0) * custom_gamma(n + k + 1.0))
            rerr = 0
            ierr = 0
            if np.real(result[m]) != 0:
                rerr = np.abs((np.real(result[m]) - np.real(last)) / np.real(result[m]))
            if np.imag(result[m]) != 0:
                ierr = np.abs((np.imag(result[m]) - np.imag(last)) / np.imag(result[m]))
            if rerr <= tol and ierr <= tol:
                break
        result[m] = result[m] * (0.5 * z[m]) ** n
    return result


@njit("(i8,c16[::1])", nogil=True, cache=cache)
def besselFirstHalfIntegralMatrix(maxN, z):
    if maxN > 0:
        result = np.zeros((maxN, z.size), dtype=np.complex128)
        for i in range(0, maxN):
            result[i] = custom_jv(i + 0.5, z + 0j)
        return result
    else:
        result = np.zeros((-maxN, z.size), dtype=np.complex128)
        for i in range(0, -maxN):
            result[i] = custom_jv(-i - 0.5, z + 0j)
        return result


@njit(nogil=True, cache=cache)
def besselSecondHalfIntegralMatrix(maxN, z):
    jv = besselFirstHalfIntegralMatrix(-maxN, z)
    for i in range(maxN):
        jv[i] = -jv[i] * (-1) ** i
    return jv


@njit(nogil=True, cache=cache)
def sphericalBesselFirst(maxN, z):
    return besselFirstHalfIntegralMatrix(maxN, z) * np.sqrt(0.5 * np.pi / z)


@njit(nogil=True, cache=cache)
def sphericalBesselSecond(maxN, z):
    return besselSecondHalfIntegralMatrix(maxN, z) * np.sqrt(0.5 * np.pi / z)


@njit(nogil=True, cache=cache)
def sphericalHankelFirst(maxN, z):
    return sphericalBesselFirst(maxN, z) + 1j * sphericalBesselSecond(maxN, z)


@njit(nogil=True, cache=cache)
def toSpherical(x, y, z):
    """
    Translates a cartesian coordinate into a spherical coordinate (physical convention).
    :param x: scalar
    :param y: scalar
    :param z: scalar
    :return: tuple
    """
    # physical convention
    r = math.sqrt(x ** 2 + y ** 2 + z ** 2)
    theta = math.acos(z / r)
    if x > 0:
        phi = math.atan(y / x)
    elif x < 0:
        phi = math.atan(y / x) + math.pi
    else:
        phi = math.pi / 2
    return r, theta, phi


@njit(nogil=True, cache=cache)
def toCartesian(r, theta, phi):
    """
    Translates a spherical coordinate (physical convention) into a cartesian coordinate.
    :param r: scalar
    :param theta: scalar
    :param phi: scalar
    :return: tuple
    """
    # physical convention
    x = r * math.cos(phi) * math.sin(theta)
    y = r * math.sin(phi) * math.sin(theta)
    z = r * math.cos(theta)
    return x, y, z


@njit(["(f8[:, ::1],)", "(f8[::1],)"], nogil=True, cache=cache)
def toSphericalVec(cartesian):
    """
    Translates a vector of cartesian coordinates into a spherical coordinates (physical convention).
    :param cartesian: vector
    :return: vector
    """
    cartesian = cartesian.reshape((-1, 3))
    spherical = np.zeros_like(cartesian)
    x = cartesian[:, 0]
    y = cartesian[:, 1]
    z = cartesian[:, 2]
    xy2 = x ** 2 + y ** 2
    spherical[:, 0] = np.sqrt(xy2 + z ** 2)
    spherical[:, 1] = np.arctan2(np.sqrt(xy2), z)
    spherical[:, 2] = np.arctan2(y, x)
    return spherical


@njit(["(f8[:, ::1],)", "(f8[::1],)"], nogil=True, cache=cache)
def toCartesianVec(spherical):
    """
    Translates a vector of spherical coordinates (physical convention) into a cartesian coordinates.
    :param spherical: vector
    :return: vector
    """
    spherical = spherical.reshape((-1, 3))
    cartesian = np.zeros_like(spherical)
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]
    cartesian[:, 0] = r * np.cos(phi) * np.sin(theta)
    cartesian[:, 1] = r * np.sin(phi) * np.sin(theta)
    cartesian[:, 2] = r * np.cos(theta)
    return cartesian


@njit("(i8,i8,f8[::1])", nogil=True, cache=cache)
def associatedLegendrePolynomialRec(m, n, x):
    if n == m:
        if n == 0:
            return np.ones_like(x)

        if n % 2 == 1:
            return -(1.0 - x * x) ** (0.5 * m) * doubleFactorials[2 * m - 1]

        return (1.0 - x * x) ** (0.5 * m) * doubleFactorials[2 * m - 1]

    if n == m + 1:
        return x * (2 * m + 1) * associatedLegendrePolynomialRec(m, m, x)

    return (x * (2 * n - 1) * associatedLegendrePolynomialRec(m, n - 1, x) - (
            n + m - 1) * associatedLegendrePolynomialRec(m, n - 2, x)) / (n - m)


@njit("(i8,i8,f8[::1])", nogil=True, cache=cache)
def associatedLegendreCache(m, n, x):
    legendreCache = np.zeros((n - m + 1, len(x)), dtype=np.float_)
    if abs(m) > n:
        return legendreCache

    if m < 0:
        length = n + m + 1
        nRange = np.arange(length) - length + 1 + n
        factor = (-1) ** m / factorials[np.clip(nRange + m, a_min=0, a_max=None)] * factorials[nRange - m]
        assoc = associatedLegendreCache(-m, n, x)
        return assoc / factor.reshape(-1, 1)

    legendreCache[0] = associatedLegendrePolynomialRec(m, m, x)
    if len(legendreCache) > 1:
        legendreCache[1] = associatedLegendrePolynomialRec(m, m + 1, x)

    for i in range(2, n - m + 1):
        cacheN = m + i
        legendreCache[i] = (x * (2 * cacheN - 1) * legendreCache[i - 1] - (cacheN + m - 1) * legendreCache[i - 2]) / (
                cacheN - m)

    return legendreCache


@njit(["(i8,c16,f8[::1])", "(i8,c16,f8[:, ::1])"], nogil=True, cache=cache)
def FastInm(maxOrder, k: complex, spherical):
    """
    Inner function Inm
    Formula (6.57) in Liu2009
    """
    spherical = spherical.reshape((-1, 3))
    cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=np.complex_)
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]
    bessel = sphericalBesselFirst(maxOrder + 1, k * r)
    cosTheta = np.cos(theta)

    associated = np.zeros((maxOrder + 1, maxOrder * 2 + 1, len(cosTheta)), dtype=np.float_)
    for m in range(-maxOrder, maxOrder + 1):
        associated[abs(m):maxOrder + 1, m + maxOrder] = associatedLegendreCache(m, maxOrder, cosTheta)[:]

    for n in range(maxOrder + 1):
        for m in range(-n, n + 1):
            tmp = np.exp(1j * m * phi) * np.sqrt(factorials[n - np.abs(m)] / factorials[n + np.abs(m)]) * associated[
                n, np.abs(m) + maxOrder]
            cache[n, maxOrder + m, :] = (bessel[n] * tmp * (-1) ** max(0, m)).flatten()
    return cache


@njit("(i8,c16,f8[::1])", nogil=True, cache=cache)
def FastOnm(maxOrder, k: complex, spherical):
    """
    Outer function Onm
    Formula (6.56) in Liu2009
    """
    spherical = spherical.reshape((-1, 3))
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]
    cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=np.complex_)
    hankel = sphericalHankelFirst(maxOrder + 1, k * r)
    cosTheta = np.cos(theta)

    associated = np.zeros((maxOrder + 1, maxOrder * 2 + 1, len(cosTheta)), dtype=np.float_)
    for m in range(-maxOrder, maxOrder + 1):
        associated[abs(m):maxOrder + 1, m + maxOrder] = associatedLegendreCache(m, maxOrder, cosTheta)[:]

    for n in range(maxOrder + 1):
        for m in range(-n, n + 1):
            tmp = np.exp(1j * m * phi) * np.sqrt(factorials[n - np.abs(m)] / factorials[n + np.abs(m)]) * associated[
                n, np.abs(m) + maxOrder]
            cache[n, maxOrder + m, :] = hankel[n] * tmp * (-1) ** max(0, m)

    return cache


@njit("(i8,c16,f8[:, ::1],f8[:, ::1])", nogil=True, cache=cache)
def FastDerivInm(maxOrder, k: complex, spherical, nvec):
    """
    Derivative of inner function Inm
    """
    spherical = spherical.reshape((-1, 3))
    cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=np.complex_)
    # values independent from n and m:
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]

    sintheta = np.sin(theta)

    costheta = np.cos(theta)
    sinphi = np.sin(phi)
    cosphi = np.cos(phi)
    expo1 = cosphi + 1j * sinphi

    associated = np.zeros((maxOrder + 1, maxOrder * 2 + 1, len(costheta)), dtype=np.float_)
    for m in range(-maxOrder, maxOrder + 1):
        associated[abs(m):maxOrder + 1, m + maxOrder] = associatedLegendreCache(m, maxOrder, costheta)[:] * (-1) ** m

    besselArg = (r * k)
    bessel = sphericalBesselFirst(maxOrder + 2, besselArg)
    for n in range(maxOrder + 1):
        # values independent from m:
        bessel1 = bessel[n]
        bessel2 = bessel[n + 1]
        for m in range(-n, n + 1):
            if n - 1 >= abs(m + 1):
                lege1 = associated[n - 1, maxOrder + m + 1, :]
            else:
                lege1 = np.zeros_like(costheta)

            lege2 = associated[n, maxOrder + m, :]

            if n >= abs(m + 1):
                lege3 = associated[n, maxOrder + m + 1, :]
            else:
                lege3 = np.zeros_like(costheta)

            tmpExpo = np.exp(-m * phi * 1j)
            Cnm = np.sqrt(factorials[n - m] / factorials[n + m])

            temp2 = bessel1 * lege2
            temp3 = bessel2 * lege2
            temp4 = -bessel1 * lege1 / r - k * sintheta * temp3
            temp5 = m * temp2 / (r * sintheta) * expo1
            x = temp4 * cosphi + temp5
            y = temp4 * sinphi - temp5 * 1j
            z = ((n - m) * temp2 / r - k * temp3) * costheta + sintheta * bessel1 * lege3 / r

            cache[n, maxOrder + m, :] = ((x * nvec[:, 0] + y * nvec[:, 1] + z * nvec[:, 2]) * Cnm * tmpExpo).flatten()

    return cache




@njit(nogil=True, cache=cache)
def calcNvecJdet(shapeFuncDeriv, elCoord, intExt):
    J0 = shapeFuncDeriv[0] @ elCoord
    J1 = shapeFuncDeriv[1] @ elCoord

    nVec = np.cross(J0, J1)  # normal vector
    Jdet = np.sqrt(np.sum(nVec * nVec, axis=1))  # jacobian determinante
    nVec_unit = nVec / Jdet.reshape(-1, 1) * intExt  # unit normal vector

    return nVec_unit, Jdet


@njit(nogil=True, cache=cache)
def P2M_RHS(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray, expansionOrder: np.int_,
            maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray, GPweight: np.ndarray,
            shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_, sk: np.complex_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
            a = GPweight * Jdet * intFunc[:, localPNodeId] * sk * vectorData[VectorData_FLUX, pNodeId]
            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    tmp = a * np.conj(inmCache[n, maxExpansionOrder * 2 + m, :])
                    nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True, cache=cache)
def P2M_H(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray, expansionOrder: np.int_,
          maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray, GPweight: np.ndarray,
          shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)

        localPNodeId = 0
        for pNodeId in discElements[elId]:

            a = GPweight * Jdet * intFunc[:, localPNodeId]

            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                    tmp = inmD * a * vectorData[VectorData_X, pNodeId]
                    nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] += np.sum(tmp, axis=0)

            localPNodeId += 1

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True, cache=cache)
def P2M_G(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray, expansionOrder: np.int_,
          maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray, GPweight: np.ndarray,
          shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmCache = FastInm(2 * maxExpansionOrder, k, z)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inm = inmCache[n, maxExpansionOrder * 2 + m]
                    tmp = a * (np.conj(inm) * vectorData[VectorData_X, pNodeId])
                    nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True, cache=cache)
def P2M_Regular(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray,
                expansionOrder: np.int_, maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray,
                nodeCenter: np.ndarray, GPweight: np.ndarray, shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_,
                intExt: np.int_, sk: np.complex_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
        inmCache = FastInm(2 * maxExpansionOrder, k, z)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            b = sk * vectorData[VectorData_ADM, pNodeId]
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                    inm = inmCache[n, maxExpansionOrder * 2 + m]
                    tmp = a * (b * np.conj(inm) * vectorData[VectorData_X, pNodeId] - inmD * vectorData[VectorData_X, pNodeId])
                    nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0)


@njit(nogil=True, cache=cache)
def P2M_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray, expansionOrder: np.int_,
              maxExpansionOrder: np.int_, contNodes: np.ndarray, contElements: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray,
              GPweight: np.ndarray, shapeFunc: np.ndarray, intFunc: np.ndarray, shapeFuncDeriv: np.ndarray, k: np.complex_, intExt: np.int_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]
        elCoord = contNodes[contElements[elId]]
        GPcoord = shapeFunc @ elCoord
        nxVec_unit, Jdet = calcNvecJdet(shapeFuncDeriv, elCoord, intExt)

        z = toSphericalVec((GPcoord - nodeCenter).reshape((-1, 3)))
        inmDCache = FastDerivInm(2 * maxExpansionOrder, k, z, nxVec_unit)
        inmCache = FastInm(2 * maxExpansionOrder, k, z)

        localPNodeId = 0
        for pNodeId in discElements[elId]:
            a = GPweight * Jdet * intFunc[:, localPNodeId]
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inmD = inmDCache[n, maxExpansionOrder * 2 + m]
                    tmp = inmD * a * vectorData[VectorData_X, pNodeId]
                    nodeCoeffData[globalIndex, CoeffData_MN, m + n * (n + 1)] += np.sum(tmp, axis=0)

                    inm = inmCache[n, maxExpansionOrder * 2 + m]
                    tmp = a * (np.conj(inm) * vectorData[VectorData_X_LOSSY, pNodeId])
                    nodeCoeffData[globalIndex, CoeffData_MN_LOSSY, m + n * (n + 1)] -= np.sum(tmp, axis=0)

            localPNodeId += 1

    nodeIntData[globalIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[globalIndex, CoeffData_MN] == 0) and np.all(
        nodeCoeffData[globalIndex, CoeffData_MN_LOSSY] == 0)


@njit(nogil=True, cache=cache)
def M2M(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_, childExpansionOrder: np.int_,
        maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                for n1 in range(0, childExpansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        pn1 = (-1) ** (m1 % 2)
                        kStart = max(abs(m + m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n][n1][m + maxExpansionOrder][m1 + maxExpansionOrder][k] * inmCache[
                                nodeIntData[parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_MN, -m1 + n1 * (n1 + 1)]
                nodeCoeffData[parentIndex, CoeffData_MN, m + n * (n + 1)] += ctmp

    nodeIntData[parentIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[parentIndex, CoeffData_MN] == 0)


@njit(nogil=True, cache=cache)
def M2M_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_, childExpansionOrder: np.int_,
              maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
        for n in range(0, expansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                ctmp2 = 0 + 0j
                for n1 in range(0, childExpansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        pn1 = (-1) ** (m1 % 2)
                        kStart = max(abs(m + m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n][n1][m + maxExpansionOrder][m1 + maxExpansionOrder][k] * inmCache[
                                nodeIntData[parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 - m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_MN, -m1 + n1 * (n1 + 1)]
                            ctmp2 += add * nodeCoeffData[nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_MN_LOSSY, -m1 + n1 * (n1 + 1)]
                nodeCoeffData[parentIndex, CoeffData_MN, m + n * (n + 1)] += ctmp
                nodeCoeffData[parentIndex, CoeffData_MN_LOSSY, m + n * (n + 1)] += ctmp2

    nodeIntData[parentIndex, NodeData_SKIP_M2L] = np.all(nodeCoeffData[parentIndex, CoeffData_MN] == 0) and np.all(
        nodeCoeffData[parentIndex, CoeffData_MN_LOSSY] == 0)


@njit(
    '(i8, i4[:, ::1], c16[:, :, ::1], c16[:, ::1], i8, i4[::1], i4[::1], i4[::1], i4[::1], i4, f8[:, ::1], i4[:, ::1], i4[:, ::1], f8[:, ::1], f8[::1], f8[:, '
    '::1], f8[:, ::1], f8[:, :, ::1], c16[:, :, :, :, ::1], c16[:, :, :, :, ::1], c16, i8, c16)', nogil=True, parallel=True, cache=cache)
def upward(mode: np.int_, nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, maxLevel: np.int_, numLevelNodes: np.ndarray,
           levelStartIndex: np.ndarray, indexArray: np.ndarray, expansionOrders: np.ndarray, maxExpansionOrder: np.int_, contNodes: np.ndarray,
           contElements: np.ndarray, discElements: np.ndarray, nodeCenters: np.ndarray, GPweight: np.ndarray, shapeFunc: np.ndarray, intFunc: np.ndarray,
           shapeFuncDeriv: np.ndarray, wnm: np.ndarray, inmCache: np.ndarray, k: np.complex_, intExt: np.int_, sk: np.complex_):
    for level in range(maxLevel, 1, -1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if nodeIntData[globalIndex, NodeData_CHILD_LENGTH] > 0:
                # M2M
                if mode == MultiplicationMode_LOSSY:
                    M2M_Lossy(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], expansionOrders[level + 1], maxExpansionOrder, wnm,
                              inmCache[level])
                else:
                    M2M(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], expansionOrders[level + 1], maxExpansionOrder, wnm, inmCache[level])
            else:
                # P2M
                if mode == MultiplicationMode_REGULAR:
                    P2M_Regular(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, contNodes,
                                contElements, discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k, intExt, sk)
                elif mode == MultiplicationMode_G_ONLY:
                    P2M_G(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, contNodes, contElements,
                          discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k, intExt)
                elif mode == MultiplicationMode_H_ONLY:
                    P2M_H(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, contNodes, contElements,
                          discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k, intExt)
                elif mode == MultiplicationMode_LOSSY:
                    P2M_Lossy(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, contNodes,
                              contElements, discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k, intExt)
                elif mode == MultiplicationMode_RHS:
                    P2M_RHS(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, contNodes, contElements,
                            discElements, nodeCenters[globalIndex], GPweight, shapeFunc, intFunc, shapeFuncDeriv, k, intExt, sk)


@njit(nogil=True, cache=cache)
def M2L(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, globalIndex: np.int_, expansionOrder: np.int_, maxExpansionOrder: np.int_, wnm: np.ndarray,
        onmCache: np.ndarray):
    for i in range(nodeIntData[globalIndex, NodeData_INTERACTION_LENGTH]):
        interIndex = nodeIntData[globalIndex, NodeData_INTERACTION_INDICES + i]
        if nodeIntData[globalIndex, NodeData_SKIP_M2L] == 0:
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    ctmp = 0 + 0j
                    for n1 in range(0, expansionOrder + 1):
                        for m1 in range(-n1, n1 + 1):
                            pn1 = (-1) ** ((m1 + m) % 2)
                            kStart = max(abs(m + m1), abs(n - n1))
                            offset = (n1 + n - kStart) % 2
                            factor = (2 * n1 + 1) * pn1
                            for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                                add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[
                                    nodeIntData[globalIndex, NodeData_INTERACTION_CACHE_INDICES + i], k, maxExpansionOrder * 2 + m + m1, 0] * factor

                                ctmp += nodeCoeffData[interIndex, CoeffData_MN, m1 + n1 * (n1 + 1)] * add

                    nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)] += ctmp


@njit(nogil=True, cache=cache)
def M2L_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, globalIndex: np.int_, expansionOrder: np.int_, maxExpansionOrder: np.int_, wnm: np.ndarray,
              onmCache: np.ndarray):
    for i in range(nodeIntData[globalIndex, NodeData_INTERACTION_LENGTH]):
        interIndex = nodeIntData[globalIndex, NodeData_INTERACTION_INDICES + i]
        if nodeIntData[globalIndex, NodeData_SKIP_M2L] == 0:
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    ctmp = 0 + 0j
                    ctmp2 = 0 + 0j
                    for n1 in range(0, expansionOrder + 1):
                        for m1 in range(-n1, n1 + 1):
                            pn1 = (-1) ** ((m1 + m) % 2)
                            kStart = max(abs(m + m1), abs(n - n1))
                            offset = (n1 + n - kStart) % 2
                            factor = (2 * n1 + 1) * pn1
                            for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                                add = wnm[n1][n][m1 + maxExpansionOrder][m + maxExpansionOrder][k] * onmCache[
                                    nodeIntData[globalIndex, NodeData_INTERACTION_CACHE_INDICES + i], k, maxExpansionOrder * 2 + m + m1, 0] * factor

                                ctmp += nodeCoeffData[interIndex, CoeffData_MN, m1 + n1 * (n1 + 1)] * add
                                ctmp2 += nodeCoeffData[interIndex, CoeffData_MN_LOSSY, m1 + n1 * (n1 + 1)] * add

                    nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)] += ctmp
                    nodeCoeffData[globalIndex, CoeffData_LN_LOSSY, m + n * (n + 1)] += ctmp2


@njit('(i8, i4[:, ::1], c16[:, :, ::1], i8, i4[::1], i4[::1], i4[::1], i4, c16[:, :, :, :, ::1], c16[:, :, :, ::1])', nogil=True, parallel=True, cache=cache)
def sideward(mode: np.int_, nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, maxLevel: np.int_, numLevelNodes: np.ndarray, levelStartIndex: np.ndarray,
             expansionOrders: np.ndarray, maxExpansionOrder: np.int_, wnm: np.ndarray, onmCache: np.ndarray):
    for level in range(2, maxLevel + 1, 1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if mode == MultiplicationMode_LOSSY:
                M2L_Lossy(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], maxExpansionOrder, wnm, onmCache)
            else:
                M2L(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], maxExpansionOrder, wnm, onmCache)


@njit(nogil=True, cache=cache)
def L2L(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_, childExpansionOrder: np.int_,
        maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
        for n in range(0, childExpansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                pn1 = (-1) ** (m % 2)
                for n1 in range(0, expansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        kStart = max(abs(m - m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n1][n][m1 + maxExpansionOrder][-m + maxExpansionOrder][k] * inmCache[
                                nodeIntData[parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 + m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[parentIndex, CoeffData_LN, m1 + n1 * (n1 + 1)]
                nodeCoeffData[nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_LN, m + n * (n + 1)] += ctmp


@njit(nogil=True, cache=cache)
def L2L_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, parentIndex: np.int_, expansionOrder: np.int_, childExpansionOrder: np.int_,
              maxExpansionOrder: np.int_, wnm: np.ndarray, inmCache: np.ndarray):
    for i in range(nodeIntData[parentIndex, NodeData_CHILD_LENGTH]):
        for n in range(0, childExpansionOrder + 1):
            for m in range(-n, n + 1):
                ctmp = 0 + 0j
                ctmp2 = 0 + 0j
                pn1 = (-1) ** (m % 2)
                for n1 in range(0, expansionOrder + 1):
                    for m1 in range(-n1, n1 + 1):
                        kStart = max(abs(m - m1), abs(n - n1))
                        offset = (n1 + n - kStart) % 2
                        factor = (2.0 * n1 + 1.0) * pn1
                        for k in range(offset + kStart, n + n1 + 1 + offset, 2):
                            add = wnm[n1][n][m1 + maxExpansionOrder][-m + maxExpansionOrder][k] * inmCache[
                                nodeIntData[parentIndex, NodeData_CHILD_DIRECTIONS + i], k, maxExpansionOrder * 2 + m - m1, 0] * factor
                            ctmp += add * nodeCoeffData[parentIndex, CoeffData_LN, m1 + n1 * (n1 + 1)]
                            ctmp2 += add * nodeCoeffData[parentIndex, CoeffData_LN_LOSSY, m1 + n1 * (n1 + 1)]
                nodeCoeffData[nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_LN, m + n * (n + 1)] += ctmp
                nodeCoeffData[nodeIntData[parentIndex, NodeData_CHILD_INDICES + i], CoeffData_LN_LOSSY, m + n * (n + 1)] += ctmp2


@njit(nogil=True, cache=cache)
def L2P(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray, expansionOrder: np.int_,
        maxExpansionOrder: np.int_, discNodes: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray, k: np.complex_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]

        for pNodeId in discElements[elId]:
            z = toSphericalVec((discNodes[pNodeId] - nodeCenter).reshape((-1, 3)))

            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            ctmp = 0 + 0j
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inm = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
                    factor = (2.0 * n + 1.0) * inm
                    ctmp += factor * nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)]
            factor = 1j * k * 1.0 / (4.0 * np.pi)
            vectorData[VectorData_Y, pNodeId] += ctmp * factor


@njit(nogil=True, cache=cache)
def L2P_Lossy(nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, globalIndex: np.int_, indexArray: np.ndarray, expansionOrder: np.int_,
              maxExpansionOrder: np.int_, discNodes: np.ndarray, discElements: np.ndarray, nodeCenter: np.ndarray, k: np.complex_):
    for elId in range(nodeIntData[globalIndex, NodeData_ELEMENT_START], nodeIntData[globalIndex, NodeData_ELEMENT_END]):
        elId = indexArray[elId]

        for pNodeId in discElements[elId]:
            z = toSphericalVec((discNodes[pNodeId] - nodeCenter).reshape((-1, 3)))

            inmCache = FastInm(2 * maxExpansionOrder, k, z)
            ctmp = 0 + 0j
            ctmp2 = 0 + 0j
            for n in range(0, expansionOrder + 1):
                for m in range(-n, n + 1):
                    inm = np.conj(inmCache[n, maxExpansionOrder * 2 + m]).flatten()[0]
                    factor = (2.0 * n + 1.0) * inm
                    ctmp += factor * nodeCoeffData[globalIndex, CoeffData_LN, m + n * (n + 1)]
                    ctmp2 += factor * nodeCoeffData[globalIndex, CoeffData_LN_LOSSY, m + n * (n + 1)]
            factor = 1j * k * 1.0 / (4.0 * np.pi)
            vectorData[VectorData_Y, pNodeId] += ctmp * factor
            vectorData[VectorData_Y_LOSSY, pNodeId] += ctmp2 * factor


@njit('(i8, i4[:, ::1], c16[:, :, ::1], c16[:, ::1], i8, i4[::1], i4[::1], i4[::1], i4[::1], i4, f8[:, ::1], i4[:, ::1], f8[:, ::1], c16[:, :, :, :, ::1], '
      'c16[:, :, :, :, ::1], c16)', nogil=True, parallel=True, cache=cache)
def downward(mode: np.int_, nodeIntData: np.ndarray, nodeCoeffData: np.ndarray, vectorData: np.ndarray, maxLevel: np.int_, numLevelNodes: np.ndarray,
             levelStartIndex: np.ndarray, indexArray: np.ndarray, expansionOrders: np.ndarray, maxExpansionOrder: np.int_, discNodes: np.ndarray,
             discElements: np.ndarray, nodeCenters: np.ndarray, wnm: np.ndarray, inmCache: np.ndarray, k: np.complex_):
    for level in range(2, maxLevel + 1, 1):
        for levelIndex in prange(numLevelNodes[level]):
            globalIndex = levelStartIndex[level] + levelIndex
            if nodeIntData[globalIndex, NodeData_CHILD_LENGTH] > 0:
                # L2L
                if mode == MultiplicationMode_LOSSY:
                    L2L_Lossy(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], expansionOrders[level + 1], maxExpansionOrder, wnm,
                              inmCache[level])
                else:
                    L2L(nodeIntData, nodeCoeffData, globalIndex, expansionOrders[level], expansionOrders[level + 1], maxExpansionOrder, wnm, inmCache[level])

            else:
                # L2P
                if mode == MultiplicationMode_LOSSY:
                    L2P_Lossy(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, discNodes,
                              discElements, nodeCenters[globalIndex], k)
                else:
                    L2P(nodeIntData, nodeCoeffData, vectorData, globalIndex, indexArray, expansionOrders[level], maxExpansionOrder, discNodes, discElements,
                        nodeCenters[globalIndex], k)

# data arrays:
#   nodeIntData:np.ndarray, nodeCoeffData:np.ndarray, vectorData:np.ndarray, globalIndex:np.int_, parentIndex: np.int_
# level information:
#   maxLevel:np.int_, numLevelNodes:np.ndarray, levelStartIndex:np.ndarray, indexArray:np.ndarray
# expansion order:
#   expansionOrder:np.int_, childExpansionOrder:np.int_, expansionOrders:np.ndarray, maxExpansionOrder:np.int_,
# element/node specific:
#   contNodes:np.ndarray, contElements:np.ndarray, discNodes:np.ndarray, discElements:np.ndarray, nodeCenter:np.ndarray, nodeCenters:np.ndarray,
#   GPweight:np.ndarray, shapeFunc:np.ndarray, intFunc:np.ndarray, shapeFuncDeriv:np.ndarray
# caches:
#   wnm:np.ndarray, inmCache:np.ndarray, onmCache:np.ndarray
# physical parameters:
#   k:np.complex_, intExt:np.int_, sk:np.complex_

# all:
# mode:np.int_, nodeIntData:np.ndarray, nodeCoeffData:np.ndarray, vectorData:np.ndarray, globalIndex:np.int_, parentIndex:np.int_, maxLevel:np.int_,
# numLevelNodes:np.ndarray, levelStartIndex:np.ndarray, indexArray:np.ndarray, expansionOrder:np.int_, childExpansionOrder:np.int_,
# expansionOrders:np.ndarray, maxExpansionOrder:np.int_, contNodes:np.ndarray, contElements:np.ndarray, discNodes:np.ndarray, discElements:np.ndarray,
# nodeCenter:np.ndarray, nodeCenters:np.ndarray, GPweight:np.ndarray, shapeFunc:np.ndarray, intFunc:np.ndarray, shapeFuncDeriv:np.ndarray, wnm:np.ndarray,
# inmCache:np.ndarray, onmCache:np.ndarray, k:np.complex_, intExt:np.int_, sk:np.complex_
