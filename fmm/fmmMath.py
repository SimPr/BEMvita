import math

import scipy.special
from py3nj import wigner3j
import numpy as np
from fmm.numbaHelper import njit, cache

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


    #print(z)
    # return scipy.special.gamma(z)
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


class Wigner:
    """
    W_n,n',m,m',l
    Formula (6.65) in Liu2009
    """

    def __init__(self, size: int):
        self.size = size

        def getWigner(a, b, c, d, e, f):
            return wigner3j(2 * a, 2 * b, 2 * c, 2 * d, 2 * e, 2 * f)

        def loopBody(n1):
            for n2 in range(size + 1):
                for l_ in range(abs(n1 - n2), n1 + n2 + 1):
                    wigner1 = getWigner(n1, n2, l_, 0, 0, 0)
                    listM1 = []
                    listM2 = []
                    for m1 in range(-n1, n1 + 1):
                        for m2 in range(-n2, n2 + 1):
                            if (((n2 + n1 - l_) % 2) == 0) and (l_ >= abs(m1 + m2)):
                                listM1.append(m1)
                                listM2.append(m2)
                    if len(listM1) == 0:
                        continue

                    listM1 = np.asarray(listM1, dtype=int)
                    listM2 = np.asarray(listM2, dtype=int)

                    listL = np.ones_like(listM1, dtype=int) * l_
                    listN1 = np.ones_like(listM1, dtype=int) * n1
                    listN2 = np.ones_like(listM1, dtype=int) * n2

                    wigner2 = getWigner(listN1, listN2, listL, listM1, listM2, -listM1 - listM2)
                    if (n2 - n1 + l_) % 4 == 0:
                        c = 1
                    elif (n2 - n1 + l_) % 4 == 1:
                        c = 1j
                    elif (n2 - n1 + l_) % 4 == 2:
                        c = -1
                    else:
                        c = -1j
                    listR = c * wigner1 * wigner2 * (2.0 * l_ + 1.0)
                    i = 0
                    for m1 in range(-n1, n1 + 1):
                        for m2 in range(-n2, n2 + 1):
                            if (((n2 + n1 - l_) % 2) == 0) and (l_ >= abs(m1 + m2)):
                                self.wnm[n1][n2][m1 + size][m2 + size][l_] = listR[i]
                                i += 1

        self.wnm = np.zeros((size + 1, size + 1, 2 * size + 1, 2 * size + 1, 2 * size + 1), dtype=np.complex128)
        for n1 in range(size + 1):
            loopBody(n1)


def main():
    k = 1.0

    n = 4
    expansionOrder = 15
    np.random.seed(17)
    z = np.random.random((n, 3)) * np.pi / 2
    nxVec_unit = np.asarray([[0, 0, 1]] * n, dtype=np.float64)

    def tmp():
        a = FastInm(2 * expansionOrder, k, z[0])
        b = FastInm(2 * expansionOrder, k, z)
        c = FastDerivInm(2 * expansionOrder, k, z, nxVec_unit)
        d = FastOnm(2 * expansionOrder, k, z[0])
        return a, b, c, d

    a, b, c, d = tmp()
    print("")


if __name__ == '__main__':
    main()
