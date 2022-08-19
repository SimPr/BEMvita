import numpy as np
from numba.core.registry import CPUDispatcher
from numba.core.typing.templates import Signature
from numba.core.types.scalars import IntegerLiteral, Integer, Float, Complex
from numba.core.types.npytypes import Array
from typing import Union, Callable
from numba import njit as _njit
from time import time

cache = True

"""
Numba is used to speed up computation of the FMM.
By default, numba uses lazy compilation, which means the function is compiled once it is used for the first time with a certain set of parameter types.
Lazy compilation makes it difficult to judge the true performance of numba code.
For that reason, lazy compilation will be avoided and the functions will be compiled for the parameter types that will be encountered during the program.
To compile numba functions, the signatures can be passed in the jit decorator, or the function is called with the correct parameter types.

Generally, signatures are preferred for a few reasons:
1. Accidentally using the wrong parameter types will cause an error instead of silently compiling for the new parameter types. This gives type safety, 
avoids errors and unintended lazy compilation.
2. When calling the function, parameter values and array lengths need to be correct to avoid runtime errors such as index errors or math errors. This is 
especially difficult for more complex functions.
3. The relevant code is immediately before the function itself, so maintenance is easier.

Calling the function to avoid lazy compilation will be used for functions that are not FMM specific to avoid editing other files and because it is not known 
which other signatures might be required.
"""


def generateSignatures(numbaFunc: Union[CPUDispatcher, Callable]):
    """
    After execution of the program, this function can be used to generate the signature string of a jitted function.
    The signature string will compile the function for the same parameter types that were used during the execution of the program.
    :param numbaFunc: Numba jitted function.
    :return: Signature string.
    """

    def translateArg(arg):
        if isinstance(arg, (IntegerLiteral, Integer)):
            return "i8" if arg.bitwidth == 64 else "i4"
        if isinstance(arg, Float):
            return "f8" if arg.bitwidth == 64 else "f4"
        if isinstance(arg, Complex):
            return "c16" if arg.bitwidth == 128 else "c8"
        if isinstance(arg, Array):
            return translateArg(arg.dtype) + "[" + ", ".join(":" * arg.ndim) + ":1]"

    def generateSignature(sig: Signature):
        argStrings: [str] = [translateArg(arg) for arg in sig.args]
        return "(" + ",".join(argStrings) + ")"

    signatureStrings: [str] = [generateSignature(sig) for sig in numbaFunc.nopython_signatures]
    if len(signatureStrings) == 0:
        return ""
    elif len(signatureStrings) == 1:
        return "\"" + signatureStrings[0] + "\""
    else:
        return "[\"" + "\", \"".join(signatureStrings) + "\"]"


reportNumbaCompilationTimes = False


def doReportNumbaCompilationTimes(flag: bool):
    global reportNumbaCompilationTimes
    reportNumbaCompilationTimes = flag


def compileNonFmmSpecificFunctions():
    """
    Calls non FMM-specific functions with parameters used by the FMM to avoid lazy compilation.
    """
    from kernel import evalDecisionCriterion, singularityCheck

    def compileNumba(f, args):
        start = time()

        def compileSingle(argsSingle):
            if isinstance(argsSingle, tuple):
                f(*argsSingle)
            else:
                f(argsSingle)

        if isinstance(args, list):
            for a in args:
                compileSingle(a)
        else:
            compileSingle(args)

        end = time()
        dur = end - start
        if reportNumbaCompilationTimes:
            print(f.__name__ + " was compiled in " + str(dur) + " seconds.")

    compileNumba(singularityCheck, [(np.ones(1, dtype=int), np.ones(1, dtype=int)[0]), (np.ones(1, dtype=float), 0)])
    compileNumba(evalDecisionCriterion, (2 * np.arange(12, dtype=float).reshape((4, 3)), np.ones(3, dtype=float)))


def njit(signature_or_function=None, *decArgs, **decKwargs):
    """
    Custom njit wrapper that works the same as njit.
    Can be used to track compilation times or check if signatures are provided.
    The resulting function is the same as njit and there is no runtime performance impact.
    """

    def wrapper(function):
        # before compilation
        start = time()
        # compile
        compiled = _njit(signature_or_function, *decArgs, **decKwargs)(function)
        # after compilation
        end = time()
        dur = end - start
        if reportNumbaCompilationTimes:
            if signature_or_function is None or isinstance(signature_or_function, Callable):
                print(function.__name__ + " has no signature!")
            else:
                print(function.__name__ + " was compiled in " + str(dur) + " seconds.")
        return compiled

    return wrapper