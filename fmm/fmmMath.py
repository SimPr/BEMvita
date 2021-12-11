import math

import scipy.special
import time
from sympy.physics.wigner import wigner_3j
import numpy as np


def sphericalBessel(v, z, n):
    return scipy.special.jvp(v, z, n)


def sphericalHankelFirstKind(n, z):
    return scipy.special.spherical_jn(n, z, derivative=False) + 1j * scipy.special.spherical_yn(n, z, derivative=False)


def Ymn(m, n, theta, phi):
    return scipy.special.sph_harm(m, n, theta, phi)


def Pl(l):
    return scipy.special.legendre(l)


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
    a = 200
    n = 1000
    x = [[a]] * n
    benchMark(1, BigFactorial.calc, x)
    benchMark(1, math.factorial, x)


if __name__ == '__main__':
    main()
