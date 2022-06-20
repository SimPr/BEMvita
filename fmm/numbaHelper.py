from numba.core.registry import CPUDispatcher
from numba.core.typing.templates import Signature
from numba.core.types.scalars import IntegerLiteral, Integer, Float, Complex
from numba.core.types.npytypes import Array
from typing import Union, Callable


def generateSignatures(numbaFunc: Union[CPUDispatcher, Callable]):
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
