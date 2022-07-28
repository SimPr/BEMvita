import numpy as np


class Conf:
    def __init__(self, conf: dict, lossy: bool):
        self.conf = conf
        self.testcase: str = conf['testcase']
        self.intExt: int = conf['intExt']
        self.elementShape: str = conf['elementShape']
        self.polynomialOrder: int = conf['polynomialOrder']
        self.discAlpha: float = conf['discAlpha']
        self.errorNorm: int = conf['errorNorm']
        self.numPhysNodes: int = conf['numPhysNodes']
        self.freqList: np.ndarray = conf['freqList']
        self.vBC: complex = conf['vBC']
        self.c: float = conf['c']
        self.rho: float = conf['rho']
        self.taggedBC: bool = 'tagNameVeloBC' in conf

        if self.taggedBC:
            self.tagNameVeloBC = conf['tagNameVeloBC']
            assert 'tagNameAdmBC' in conf
            self.tagNameAdmBC = conf['tagNameAdmBC']
        else:
            assert 'locationVeloBC' in conf
            assert 'locationAdmBC' in conf
            self.locationVeloBC = conf['locationVeloBC']
            self.locationAdmBC = conf['locationAdmBC']

        self.frq = conf['frq']
        self.omega = conf['omega']
        self.k = conf['k']
        if lossy:
            self.k = conf['k_a']
        self.YBC = conf['YBC']
        self.sk = conf['sk']


class ConfFMM:
    def __init__(self, confFMM: dict):
        self.confFMM = confFMM
        self.expansionOrder = confFMM['expansionOrder']
        self.minLevel = confFMM['minLevel']
        self.maxLevel = confFMM['maxLevel']
        self.maxElementsPerCell = confFMM['maxElementsPerCell']
        self.c0 = confFMM['c0']
        self.tol = confFMM['tol']
        self.atol = confFMM['atol']
        self.maxiter = confFMM['maxiter']
        self.restart = confFMM['restart']
