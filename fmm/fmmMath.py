import math

import scipy.special
import time
from sympy.physics.wigner import wigner_3j
from py3nj import wigner3j
import numpy as np
from numba import jit, njit, vectorize

"""
Spherical coordinates are given as (r,theta,phi), where:
r = radius
theta = polar angle
phi = azimuthal angle
This convention is commonly used in physics.
"""


def sphericalBessel(n, z):
    """
    Calculates the spherical Bessel function.
    :param n: order
    :param z: spherical coordinate or vector of spherical coordinates
    :return: complex scalar  or vector
    """
    return scipy.special.spherical_jn(n, z, derivative=False)


def sphericalHankelFirstKind(n, z):
    """
    Calculates the spherical Hankel function of the first kind.
    :param n: order
    :param z: spherical coordinate or vector of spherical coordinates
    :return: complex scalar or vector
    """
    return scipy.special.spherical_jn(n, z, derivative=False) + 1j * scipy.special.spherical_yn(n, z, derivative=False)


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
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


def Ynm(m, n, theta, phi):
    """
    Calculates the spherical harmonics of order m and degree n.
    :param m: order (integer)
    :param n: degree (integer)
    :param theta: scalar or vector
    :param phi: scalar or vector
    :return: complex scalar or vector
    """
    # The scipy function uses a different convention, so phi and theta needs ot be swapped.
    # remove Condon–Shortley phase: (-1) ** m
    return scipy.special.sph_harm(m, n, phi, theta) * (-1) ** m


@njit(cache=True)
def SphericalHarmonicsFactor(n):
    """
    Calculates a factor used in the spherical harmonics of degree n.
    :param n: degree (integer)
    :return: scalar
    """
    # The book uses spherical harmonics without this factor, so this function can be used to remove it.
    # See Formula (6.58) in Liu2009
    return math.sqrt((2 * n + 1) / (4 * math.pi))


class FastOnm:
    """
    Outer function Onm
    Formula (6.56) in Liu2009
    """

    def __init__(self, maxOrder, k: complex, spherical):
        spherical = spherical.reshape((-1, 3)).astype(float)
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]
        self.cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=complex)
        for n in range(maxOrder + 1):
            factor = sphericalHankelFirstKind(n, k.real * r) / SphericalHarmonicsFactor(n)
            for m in range(-n, n + 1):
                self.cache[n, maxOrder + m, :] = factor * Ynm(m, n, theta, phi)

    def __getitem__(self, item):
        return self.cache[item]


class FastInm:
    """
    Inner function Inm
    Formula (6.57) in Liu2009
    """

    def __init__(self, maxOrder, k: complex, spherical):
        spherical = spherical.reshape((-1, 3)).astype(float)
        self.cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=complex)
        for n in range(maxOrder + 1):
            for m in range(-n, n + 1):
                self.cache[n, maxOrder + m, :] = FastInm._calc(m, n, k, spherical)

    @staticmethod
    def _calc(m, n, k: complex, spherical):
        spherical = spherical.reshape((-1, 3)).astype(float)
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]
        result = Ynm(m, n, theta, phi) * sphericalBessel(n, k.real * r) / SphericalHarmonicsFactor(n)
        result = result.flatten()
        if len(result) == 1:
            result = result[0]
        return result

    def __getitem__(self, item):
        return self.cache[item]


@njit
def associatedLegendre(m, n, x):
    # pip install numba-scipy
    # numba-scipy only supports simple float parameters for scipy.special.lpmv
    # the array like parameter is calculated sequentially, order and degree are converted to float
    y = np.zeros((len(x)), dtype=np.float_)
    for i in range(len(x)):
        y[i] = scipy.special.lpmv(1.0 * m, 1.0 * n, x[i]) * (-1) ** m
    return y


@njit
def derivInmKernel(cache, m, n, maxOrder, r, theta, phi, costheta, sintheta, cosphi, sinphi, nvec, bessel1, bessel2, k, expo1, factorials):
    if n - 1 >= abs(m + 1):
        lege1 = associatedLegendre(m + 1, n - 1, costheta)
    else:
        lege1 = np.zeros_like(costheta)

    lege2 = associatedLegendre(m, n, costheta)

    if n >= abs(m + 1):
        lege3 = associatedLegendre(m + 1, n, costheta)
    else:
        lege3 = np.zeros_like(costheta)

    tmpExpo = np.exp(-m * phi * 1j)
    Cnm = np.sqrt(factorials[n - m] / factorials[n + m])

    temp1 = bessel1 * lege1
    temp2 = bessel1 * lege2
    temp3 = bessel2 * lege2
    temp4 = -temp1 / r
    temp5 = m * temp2 / (r * sintheta)
    temp6 = -k * sintheta * temp3
    x = (temp4 + temp6) * cosphi + temp5 * expo1
    y = (temp4 + temp6) * sinphi - temp5 * expo1 * 1j
    z = ((n - m) * temp2 / r - k * temp3) * costheta + sintheta * bessel1 * lege3 / r

    cache[n, maxOrder + m, :] = ((x * nvec[:, 0] + y * nvec[:, 1] + z * nvec[:, 2]) * Cnm * tmpExpo).flatten()


class FastDerivInm:
    """
    Derivative of inner function Inm
    """

    def __init__(self, maxOrder, k: complex, spherical, nvec):
        spherical = spherical.reshape((-1, 3)).astype(float)
        self.cache = np.zeros((maxOrder + 1, maxOrder * 2 + 1, spherical.shape[0]), dtype=complex)

        # values independent from n and m:
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]

        sintheta = np.sin(theta)

        costheta = np.cos(theta)
        sinphi = np.sin(phi)
        cosphi = np.cos(phi)
        expo1 = cosphi + 1j * sinphi

        # floats are used, because factorials can be very large
        # even with only an expansion order of 6, 64 bit integer is no longer enough
        factorials = np.zeros((maxOrder * 2 + 1), dtype=np.float_)
        for i in range(len(factorials)):
            factorials[i] = math.factorial(i)

        for n in range(maxOrder + 1):
            # values independent from m:
            bessel1 = sphericalBessel(n, (r * k).real)
            bessel2 = sphericalBessel(n + 1, (r * k).real)
            for m in range(-n, n + 1):
                derivInmKernel(self.cache, m, n, maxOrder, r, theta, phi, costheta, sintheta, cosphi, sinphi, nvec, bessel1, bessel2, k, expo1, factorials)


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
