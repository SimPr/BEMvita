from enum import Enum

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
