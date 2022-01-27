import math

import scipy.special
import time
from sympy.physics.wigner import wigner_3j
import numpy as np


def sphericalBessel(n, z):
    return scipy.special.spherical_jn(n, z, derivative=False)


def sphericalHankelFirstKind(n, z):
    return scipy.special.spherical_jn(n, z, derivative=False) + 1j * scipy.special.spherical_yn(n, z, derivative=False)


def toSpherical(x, y, z):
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


def toCartesian(r, theta, phi):
    # physical convention
    x = r * math.cos(phi) * math.sin(theta)
    y = r * math.sin(phi) * math.sin(theta)
    z = r * math.cos(theta)
    return x, y, z


def toSphericalVec(cartesian):
    cartesian = cartesian.reshape((-1, 3)).astype(float)
    spherical = np.zeros_like(cartesian)
    x = cartesian[:, 0]
    y = cartesian[:, 1]
    z = cartesian[:, 2]
    xy2 = x ** 2 + y ** 2
    spherical[:, 0] = np.sqrt(xy2 + z ** 2)
    spherical[:, 1] = np.arctan2(np.sqrt(xy2), z)
    spherical[:, 2] = np.arctan2(y, x)
    return spherical


def toCartesianVec(spherical):
    spherical = spherical.reshape((-1, 3)).astype(float)
    cartesian = np.zeros_like(spherical)
    r = spherical[:, 0]
    theta = spherical[:, 1]
    phi = spherical[:, 2]
    cartesian[:, 0] = r * np.cos(phi) * np.sin(theta)
    cartesian[:, 1] = r * np.sin(phi) * np.sin(theta)
    cartesian[:, 2] = r * np.cos(theta)
    return cartesian


def Ynm(m, n, theta, phi):
    # physical convention: swap phi and theta
    # remove Condon–Shortley phase
    return scipy.special.sph_harm(m, n, phi, theta) * (-1) ** m


def SphericalHarmonicsFactor(n):
    return math.sqrt((2 * n + 1) / (4 * math.pi))


def AssociatedLegendre(m, n, x):
    return scipy.special.lpmv(m, n, x) * (-1) ** m


class FastOnm:
    def __init__(self, maxOrder, k: complex, spherical):
        self.cache = {}
        for n in range(maxOrder + 1):
            for m in range(-n, n + 1):
                self.cache[(n, m)] = FastOnm._calc(m, n, k, spherical)

    @staticmethod
    def _calc(m, n, k: complex, spherical):
        spherical = spherical.reshape((-1, 3)).astype(float)
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]
        result = Ynm(m, n, theta, phi) * sphericalHankelFirstKind(n, k.real * r) / SphericalHarmonicsFactor(n)
        return result.flatten()

    def __getitem__(self, item):
        return self.cache[item]


class FastInm:
    def __init__(self, maxOrder, k: complex, spherical):
        self.cache = {}
        for n in range(maxOrder + 1):
            for m in range(-n, n + 1):
                self.cache[(n, m)] = FastInm._calc(m, n, k, spherical)

    @staticmethod
    def _calc(m, n, k: complex, spherical):
        spherical = spherical.reshape((-1, 3)).astype(float)
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]
        result = Ynm(m, n, theta, phi) * sphericalBessel(n, k.real * r) / SphericalHarmonicsFactor(n)
        return result.flatten()

    def __getitem__(self, item):
        return self.cache[item]


class FastDerivInm:
    def __init__(self, maxOrder, k: complex, spherical, nvec):
        self.cache = {}
        for n in range(maxOrder + 1):
            for m in range(-n, n + 1):
                self.cache[(n, m)] = FastDerivInm._calc(m, n, k, spherical, nvec)

    @staticmethod
    def _calc(m, n, k: complex, spherical, nvec):
        spherical = spherical.reshape((-1, 3)).astype(float)
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]

        sintheta = np.sin(theta)

        costheta = np.cos(theta)
        sinphi = np.sin(phi)
        cosphi = np.cos(phi)
        expo1 = cosphi + 1j * sinphi

        if n - 1 >= abs(m + 1):
            lege1 = AssociatedLegendre(m + 1, n - 1, costheta)
        else:
            lege1 = np.zeros_like(costheta)

        lege2 = AssociatedLegendre(m, n, costheta)

        if n - 1 >= abs(m + 1):
            lege3 = AssociatedLegendre(m + 1, n, costheta)
        else:
            lege3 = np.zeros_like(costheta)

        tmpExpo = np.exp(-m * phi * 1j)
        Cnm = np.sqrt(math.factorial(n - m) / math.factorial(n + m))

        temp1 = sphericalBessel(n, (r * k).real) * lege1
        temp2 = sphericalBessel(n, (r * k).real) * lege2
        temp3 = sphericalBessel(n + 1, (r * k).real) * lege2
        temp4 = -temp1 / r
        temp5 = m * temp2 / (r * sintheta)
        temp6 = -k * sintheta * temp3
        x = (temp4 + temp6) * cosphi + temp5 * expo1
        y = (temp4 + temp6) * sinphi - temp5 * expo1 * 1j
        z = ((n - m) * temp2 / r - k * temp3) * costheta + sintheta * sphericalBessel(n, (r * k).real) * lege3 / r

        return ((x * nvec[:, 0] + y * nvec[:, 1] + z * nvec[:, 2]) * Cnm * tmpExpo).flatten()

    def __getitem__(self, item):
        return self.cache[item]


class Wigner:
    def __init__(self, size: int):
        self.size = size

        def computeW(_n1, _n2, _m1, _m2, _l):
            wigner1 = wigner_3j(_n1, _n2, _l, 0, 0, 0)
            wigner2 = wigner_3j(_n1, _n2, _l, _m1, _m2, -_m1 - _m2)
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

    def getWnm(self, n1, n2, m1, m2, l_):
        return self.wnm[n1][n2][m1 + self.size][m2 + self.size][l_]


class BigFactorial:
    data = [0, 1]
    size = 2

    @staticmethod
    def calc(n: int):
        """
        Calculates the factorial. Faster than math.factorial for n>200.
        So use math.factorial, as nothing close to 200! should ever be needed.
        :param n:
        :return:
        """
        if n >= BigFactorial.size:
            for i in range(len(BigFactorial.data), n + 1):
                BigFactorial.data.append(i * BigFactorial.data[i - 1])
                BigFactorial.size += 1
        return BigFactorial.data[n]


def benchMark(repeat: int, func, args):
    start = time.time()
    for r in range(repeat):
        for i in range(len(args)):
            func(*args[i])
    end = time.time()
    print(end - start)


def main():
    pass


if __name__ == '__main__':
    main()
