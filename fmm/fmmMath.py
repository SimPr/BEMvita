import math

import scipy.special
from py3nj import wigner3j
import numpy as np
from numba import njit, float64, complex128
from fmm.profiler import Profiler

"""from jax import jit
import jax.numpy as jnp
import jax.scipy.special
from functools import partial"""

"""
Spherical coordinates are given as (r,theta,phi), where:
r = radius
theta = polar angle
phi = azimuthal angle
This convention is commonly used in physics.
"""

factorials = np.zeros(128, dtype=float)
doubleFactorials = np.zeros(128, dtype=float)


def initConstants():
    factorials[0] = 1
    doubleFactorials[0] = 1
    doubleFactorials[1] = 1
    for i in range(1, len(factorials)):
        factorials[i] = i * factorials[i - 1]
    for i in range(2, len(doubleFactorials)):
        doubleFactorials[i] = i * doubleFactorials[i - 2]


initConstants()


@njit(cache=False, nogil=True)
def sphericalBesselFirst(n, z):
    """
    Calculates the spherical Bessel function of the first kind.
    :param n: order
    :param z: spherical coordinate or vector of spherical coordinates
    :return: complex scalar  or vector
    """
    return np.sqrt(0.5 * np.pi / z) * scipy.special.jv(n + 0.5, z)


@njit(cache=False, nogil=True)
def sphericalBesselSecond(n, z):
    """
    Calculates the spherical Bessel function of the second kind.
    :param n: order
    :param z: spherical coordinate or vector of spherical coordinates
    :return: complex scalar  or vector
    """
    return np.sqrt(0.5 * np.pi / z) * scipy.special.yv(n + 0.5, z)


@njit(cache=False, nogil=True)
def sphericalBesselFirst_vec(n, z):
    tmp = np.zeros(len(z), dtype=complex128)
    for i in range(len(z)):
        tmp[i] = sphericalBesselFirst(n, z[i])
    return tmp


@njit(cache=False, nogil=True)
def sphericalBesselSecond_vec(n, z):
    tmp = np.zeros(len(z), dtype=complex128)
    for i in range(len(z)):
        tmp[i] = sphericalBesselSecond(n, z[i])
    return tmp


@njit(cache=False, nogil=True)
def sphericalHankelFirstKind(n, z):
    """
    Calculates the spherical Hankel function of the first kind.
    :param n: order
    :param z: spherical coordinate or vector of spherical coordinates
    :return: complex scalar or vector
    """
    return sphericalBesselFirst(n, z) + 1j * sphericalBesselSecond(n, z)


@njit(cache=False, nogil=True)
def sphericalHankelFirstKind_vec(n, z):
    """
    Calculates the spherical Hankel function of the first kind.
    :param n: order
    :param z: spherical coordinate or vector of spherical coordinates
    :return: complex scalar or vector
    """
    return sphericalBesselFirst_vec(n, z) + 1j * sphericalBesselSecond_vec(n, z)


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
def SphericalHarmonicsFactor(n):
    """
    Calculates a factor used in the spherical harmonics of degree n.
    :param n: degree (integer)
    :return: scalar
    """
    # The book uses spherical harmonics without this factor, so this function can be used to remove it.
    # See Formula (6.58) in Liu2009
    return math.sqrt((2 * n + 1) / (4 * math.pi))


@njit(nogil=True)
def FastOnm(maxOrder, k: complex, spherical):
    """
    Outer function Onm
    Formula (6.56) in Liu2009
    """
    spherical = spherical.reshape((-1, 3))
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]
    cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=complex128)
    for n in range(maxOrder + 1):
        factor = sphericalHankelFirstKind_vec(n, k.real * r)
        for m in range(-n, n + 1):
            cache[n, maxOrder + m, :] = factor * sphericalHarmonics(m, n, theta, phi) * (-1) ** max(0, m)

    return cache


@njit(nogil=True)
def sphericalHarmonics(m, n, theta, phi):
    tmp = np.zeros(len(theta), dtype=complex128)
    cosTheta = np.cos(theta)
    for i in range(len(tmp)):
        tmp[i] = scipy.special.lpmv(1.0 * np.abs(m), 1.0 * n, cosTheta[i])
    return np.exp(1j * m * phi) * np.sqrt(factorials[n - np.abs(m)] / factorials[n + np.abs(m)]) * tmp


@njit
def FastInm(maxOrder, k: complex, spherical):
    """
    Inner function Inm
    Formula (6.57) in Liu2009
    """
    spherical = spherical.reshape((-1, 3))
    cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=complex128)
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]
    if len(theta) == 1:
        for n in range(maxOrder + 1):
            bessel = sphericalBesselFirst(n, k.real * r[0])
            FastInm_calc(cache, maxOrder, bessel, n, phi, theta)
    else:
        for n in range(maxOrder + 1):
            bessel = sphericalBesselFirst_vec(n, k.real * r)
            FastInm_calcVector(cache, maxOrder, bessel, n, phi, theta)
    return cache


@njit
def FastInm_calc(cache, maxOrder, bessel, n, phi, theta):
    for m in range(-n, n + 1):
        cache[n, maxOrder + m, 0] = (bessel * sphericalHarmonics(m, n, theta, phi) * (-1) ** max(0, m)).flatten()[0]


@njit
def FastInm_calcVector(cache, maxOrder, bessel, n, phi, theta):
    for m in range(-n, n + 1):
        cache[n, maxOrder + m, :] = (bessel * sphericalHarmonics(m, n, theta, phi) * (-1) ** max(0, m)).flatten()


@njit(cache=True, nogil=True)
def associatedLegendrePolynomialRec(m, n, x):
    if n == m:
        if n == 0:
            return np.ones_like(x)

        if n % 2 == 1:
            return -(1.0 - x * x) ** (0.5 * m) * doubleFactorials[2 * m - 1]

        return (1.0 - x * x) ** (0.5 * m) * doubleFactorials[2 * m - 1]

    if n == m + 1:
        return x * (2 * m + 1) * associatedLegendrePolynomialRec(m, m, x)

    return (x * (2 * n - 1) * associatedLegendrePolynomialRec(m, n - 1, x) - (n + m - 1) * associatedLegendrePolynomialRec(m, n - 2, x)) / (
            n - m)


@njit(cache=True, nogil=True)
def associatedLegendreCache(m, n, x):
    legendreCache = np.zeros((n - m + 1, len(x)), dtype=float64)
    if abs(m) > n:
        return legendreCache

    if m < 0:
        length = n + m + 1
        nRange = np.arange(length) - length + 1 + n
        factor = (-1) ** m / factorials[np.clip(nRange + m, a_min=0, a_max=None)] * factorials[nRange - m]
        assoc = associatedLegendreCache(-m, n, x)
        return assoc / factor.reshape(-1, 1)

    legendreCache[0] = associatedLegendrePolynomialRec(m, m, x, )
    if len(legendreCache) > 1:
        legendreCache[1] = associatedLegendrePolynomialRec(m, m + 1, x)

    for i in range(2, n - m + 1):
        cacheN = m + i
        legendreCache[i] = (x * (2 * cacheN - 1) * legendreCache[i - 1] - (cacheN + m - 1) * legendreCache[i - 2]) / (cacheN - m)

    return legendreCache


@njit(cache=True, nogil=True)
def associatedLegendre(m, n, x):
    # pip install numba-scipy
    # numba-scipy only supports simple float parameters for scipy.special.lpmv
    # the array like parameter is calculated sequentially, order and degree are converted to float
    y = np.zeros((len(x)), dtype=float64)
    for i in range(len(x)):
        y[i] = scipy.special.lpmv(1.0 * m, 1.0 * n, x[i]) * (-1) ** m
    return y


@njit(cache=True, nogil=True)
def derivInmLoop(cache: np.ndarray, n: int, maxOrder: int, r, phi, costheta, sintheta, cosphi, sinphi, nvec, bessel1, bessel2, k, expo1, associated):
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


@njit(cache=False, nogil=True)
def derivLegendreCache(associated, maxOrder, costheta):
    for m in range(-maxOrder, maxOrder + 1):
        associated[abs(m):maxOrder + 1, m + maxOrder] = associatedLegendreCache(m, maxOrder, costheta)[:] * (-1) ** m


@njit(cache=False, nogil=True)
def FastDerivInm(maxOrder, k: complex, spherical, nvec):
    """
    Derivative of inner function Inm
    """
    spherical = spherical.reshape((-1, 3))
    cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=complex128)
    # values independent from n and m:
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]

    sintheta = np.sin(theta)

    costheta = np.cos(theta)
    sinphi = np.sin(phi)
    cosphi = np.cos(phi)
    expo1 = cosphi + 1j * sinphi

    associated = np.zeros((maxOrder + 1, maxOrder * 2 + 1, len(costheta)), dtype=float64)
    derivLegendreCache(associated, maxOrder, costheta)

    besselArg = (r * k.real)
    bessel2 = sphericalBesselFirst_vec(0, besselArg)
    for n in range(maxOrder + 1):
        # values independent from m:
        bessel1 = bessel2
        bessel2 = sphericalBesselFirst_vec(n + 1, besselArg)
        derivInmLoop(cache, n, maxOrder, r, phi, costheta, sintheta, cosphi, sinphi, nvec, bessel1, bessel2, k, expo1, associated)

    return cache


class Wigner:
    """
    W_n,n',m,m',l
    Formula (6.65) in Liu2009
    """

    def __init__(self, size: int):
        self.size = size
        self.wignerCache = {}

        def getWigner(a, b, c, d, e, f):
            if not (a, b, c, d, e, f) in self.wignerCache:
                self.wignerCache[(a, b, c, d, e, f)] = wigner3j(2 * a, 2 * b, 2 * c, 2 * d, 2 * e, 2 * f)
            return self.wignerCache[(a, b, c, d, e, f)]

        def computeW(_n1, _n2, _m1, _m2, _l):
            wigner1 = getWigner(_n1, _n2, _l, 0, 0, 0)
            wigner2 = getWigner(_n1, _n2, _l, _m1, _m2, -_m1 - _m2)
            if (_n2 - _n1 + _l) % 4 == 0:
                c = 1
            elif (_n2 - _n1 + _l) % 4 == 1:
                c = 1j
            elif (_n2 - _n1 + _l) % 4 == 2:
                c = -1
            else:
                c = -1j
            return c * wigner1 * wigner2 * (2.0 * _l + 1.0)

        self.wnm = np.zeros((size + 1, size + 1, 2 * size + 1, 2 * size + 1, 2 * size + 1), dtype=complex)
        for n1 in range(size + 1):
            for n2 in range(size + 1):
                for m1 in range(-n1, n1 + 1):
                    for m2 in range(-n2, n2 + 1):
                        for l_ in range(abs(n1 - n2), n1 + n2 + 1):
                            if (((n2 + n1 - l_) % 2) == 0) and (l_ >= abs(m1 + m2)):
                                self.wnm[n1][n2][m1 + size][m2 + size][l_] = computeW(n1, n2, m1, m2, l_)
        self.wignerCache = {}

    def getWnm(self, n1, n2, m1, m2, l_):
        return self.wnm[n1][n2][m1 + self.size][m2 + self.size][l_]


def main():
    k = 1.0

    n = 36
    expansionOrder = 15
    np.random.seed(17)
    z = np.random.random((n, 3)) * np.pi / 2
    nxVec_unit = np.asarray([[0, 0, 1]] * n, dtype=float)

    def tmp():
        for i in range(100):
            a = FastInm(2 * expansionOrder, k, z[0])
            b = FastInm(2 * expansionOrder, k, z)
            c = FastDerivInm(2 * expansionOrder, k, z, nxVec_unit)
            d = FastOnm(2 * expansionOrder, k, z)
        return a, b, c, d

    Profiler.init()
    tmp()
    a, b, c, d = Profiler.run(tmp, filename="math")
    print("")


if __name__ == '__main__':
    main()
