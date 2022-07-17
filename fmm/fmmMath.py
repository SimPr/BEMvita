from py3nj import wigner3j
import numpy as np


def Wigner(size: int):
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
                j = 0
                for m1 in range(-n1, n1 + 1):
                    for m2 in range(-n2, n2 + 1):
                        if (((n2 + n1 - l_) % 2) == 0) and (l_ >= abs(m1 + m2)):
                            wnm[n1][n2][m1 + size][m2 + size][l_] = listR[j]
                            j += 1

    wnm = np.zeros((size + 1, size + 1, 2 * size + 1, 2 * size + 1, 2 * size + 1), dtype=np.complex128)
    for i in range(size + 1):
        loopBody(i)
    return wnm


def main():
    print("")


if __name__ == '__main__':
    main()
