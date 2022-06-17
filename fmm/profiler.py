import cProfile
import pstats
import os
import datetime
import pathlib
import json
import numpy as np

class Profiler:
    initialized = False
    directory = ""

    t = 0
    stats = None

    @staticmethod
    def init(obj=None, name=""):
        timeStr = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        if name != "":
            name = " " + name
        name = timeStr + name
        out = os.path.join(os.getcwd(), "out", "prof")
        pathlib.Path(out).mkdir(exist_ok=True)
        Profiler.directory = os.path.join(out, name)
        pathlib.Path(Profiler.directory).mkdir(exist_ok=False)

        if obj is None:
            obj = {}

        def toJsonable(o:dict):
            j = {}
            for k,v in o.items():
                if isinstance(v, dict):
                    j[k] = toJsonable(v)
                elif isinstance(v, np.ndarray):
                    j[k] = v.tolist()
                else:
                    j[k] = v
            return j

        with open(os.path.join(Profiler.directory, "conf.json"), 'wt') as jsonFile:
            content = json.dumps(toJsonable(obj), indent=4, sort_keys=True)
            jsonFile.write(content)

        Profiler.initialized = True

        open(os.path.join(Profiler.directory, "report.txt"), 'wt')

    @staticmethod
    def run(fun, sort=-1, filename=None):
        assert Profiler.initialized
        assert os.path.sep not in filename
        filePath = os.path.join(Profiler.directory, filename)

        ret = [None]

        def retFun():
            ret[0] = fun()

        cProfile.runctx("fun()", {'fun': retFun}, {}, sort=sort, filename=filePath)
        stats = pstats.Stats(filePath)
        Profiler.stats = stats
        Profiler.t = stats.total_tt
        with open(os.path.join(Profiler.directory, "report.txt"), 'at') as reportFile:
            reportFile.write(filename + ": " + f"{Profiler.t:.3f}" + '\n')

        return ret[0]


