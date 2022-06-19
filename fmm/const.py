from enum import Enum
from numba import njit


class MultiplicationMode(Enum):
    # Calculates (H - GY) @ x with one FMM pass
    REGULAR = 1
    # Calculates G @ x
    G_ONLY = 2
    # Calculates H @ x
    H_ONLY = 3
    # Calculates phi_a * H + G @ x with one FMM pass
    LOSSY = 4
    #
    RHS = 5


@njit(cache=True, nogil=True)
def NodeData_ELEMENT_START():
    return 0


@njit(cache=True, nogil=True)
def NodeData_ELEMENT_END():
    return 1


@njit(cache=True, nogil=True)
def NodeData_CHILD_LENGTH():
    return 2


@njit(cache=True, nogil=True)
def NodeData_CHILD_INDICES():
    return 3


@njit(cache=True, nogil=True)
def NodeData_CHILD_DIRECTIONS():
    return 11


@njit(cache=True, nogil=True)
def NodeData_PARENT_INDEX():
    return 19


@njit(cache=True, nogil=True)
def NodeData_NEIGHBOR_LENGTH():
    return 20


@njit(cache=True, nogil=True)
def NodeData_NEIGHBOR_INDICES():
    return 21


@njit(cache=True, nogil=True)
def NodeData_INTERACTION_LENGTH():
    return 48


@njit(cache=True, nogil=True)
def NodeData_INTERACTION_INDICES():
    return 49


@njit(cache=True, nogil=True)
def NodeData_INTERACTION_CACHE_INDICES():
    return 238


@njit(cache=True, nogil=True)
def NodeData_SKIP_M2L():
    return 427


@njit(cache=True, nogil=True)
def NodeData_TOTAL_LENGTH():
    return 428


@njit(cache=True, nogil=True)
def CoeffData_MN():
    return 0


@njit(cache=True, nogil=True)
def CoeffData_LN():
    return 1


@njit(cache=True, nogil=True)
def CoeffData_MN_LOSSY():
    return 2


@njit(cache=True, nogil=True)
def CoeffData_LN_LOSSY():
    return 3


@njit(cache=True, nogil=True)
def CoeffData_TOTAL_LENGTH():
    return 2


@njit(cache=True, nogil=True)
def CoeffData_TOTAL_LENGTH_LOSSY():
    return 4


@njit(cache=True, nogil=True)
def VectorData_X():
    return 0


@njit(cache=True, nogil=True)
def VectorData_Y():
    return 1


@njit(cache=True, nogil=True)
def VectorData_X_LOSSY():
    return 2


@njit(cache=True, nogil=True)
def VectorData_Y_LOSSY():
    return 3


@njit(cache=True, nogil=True)
def VectorData_FLUX():
    return 2


@njit(cache=True, nogil=True)
def VectorData_ADM():
    return 3


@njit(cache=True, nogil=True)
def VectorData_TOTAL_LENGTH():
    return 4


@njit(cache=True, nogil=True)
def VectorData_TOTAL_LENGTH_LOSSY():
    return 4
