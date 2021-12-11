import numpy as np

class Conf:
    def __init__(self, conf):
        self.conf = conf
        self.testcase:str = conf['testcase']
        self.evalCoord:int = conf['evalCoord']
        self.evalLocation:str = conf['evalLocation']
        self.constCoord:int = conf['constCoord']
        self.intExt:int = conf['intExt']
        self.elementShape:str = conf['elementShape']
        self.polynomialOrder:int = conf['polynomialOrder']
        self.discAlpha:float = conf['discAlpha']
        self.errorNorm:int = conf['errorNorm']
        self.numPhysNodes:int = conf['numPhysNodes']
        self.freqList:np.ndarray = conf['freqList']
        self.vBC:complex = conf['vBC']
        self.c:float = conf['c']
        self.rho:float = conf['rho']
        self.taggedBC:bool = 'tagNameVeloBC' in conf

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
        self.YBC = conf['YBC']
        self.sk = conf['sk']

