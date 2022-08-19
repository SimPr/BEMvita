import cProfile
import pstats
import os
import datetime
import pathlib
import json
import numpy as np
import shutil


class Profiler:
    initialized = 0
    useLastDirectory = False
    last = ""
    directory = ""

    t = 0
    stats = None

    @staticmethod
    def copyToLast(name):
        if Profiler.useLastDirectory:
            shutil.copy(os.path.join(Profiler.directory, name), os.path.join(Profiler.last, name))

    @staticmethod
    def readBoolSetting(obj: dict, key: str):
        prof = 0
        for k, v in obj.items():
            if k == key:
                if v:
                    prof = 1
                else:
                    return -1
            elif isinstance(v, dict):
                tmp = Profiler.readBoolSetting(v, key)
                if tmp == -1:
                    return -1
                elif tmp == 1:
                    prof = 1
        return prof

    @staticmethod
    def init(obj=None, name=""):
        if Profiler.readBoolSetting(obj, 'doProfiling') != 1:
            Profiler.initialized = -1
            return
        Profiler.useLastDirectory = Profiler.readBoolSetting(obj, 'useLastDirectory') == 1
        timeStr = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        if name != "":
            name = " " + name
        name = timeStr + name
        out = os.path.join(os.getcwd(), "out", "prof")

        prevDir = os.path.join(out, "previous")
        Profiler.directory = os.path.join(prevDir, name)

        pathlib.Path(out).mkdir(exist_ok=True)

        if Profiler.useLastDirectory:
            Profiler.last = os.path.join(out, "last")
            if os.path.isdir(Profiler.last):
                shutil.rmtree(Profiler.last)
            pathlib.Path(Profiler.last).mkdir(exist_ok=True)

        pathlib.Path(prevDir).mkdir(exist_ok=True)
        pathlib.Path(Profiler.directory).mkdir(exist_ok=False)

        if obj is None:
            obj = {}

        def toJsonable(o: dict):
            j = {}
            for k, v in o.items():
                if isinstance(v, dict):
                    j[k] = toJsonable(v)
                elif isinstance(v, np.ndarray):
                    j[k] = v.tolist()
                else:
                    j[k] = v
            return j

        content = json.dumps(toJsonable(obj), indent=4, sort_keys=True)
        with open(os.path.join(Profiler.directory, "conf.json"), 'wt') as jsonFile:
            jsonFile.write(content)
        Profiler.copyToLast("conf.json")

        Profiler.initialized = 1

        open(os.path.join(Profiler.directory, "report.txt"), 'wt')

    @staticmethod
    def run(fun, sort=-1, filename=None):
        assert Profiler.initialized != 0
        assert os.path.sep not in filename

        if Profiler.initialized == 1:
            filePath = os.path.join(Profiler.directory, filename)

            ret = [None]

            def retFun():
                ret[0] = fun()

            cProfile.runctx("fun()", {'fun': retFun}, {}, sort=sort, filename=filePath)
            Profiler.copyToLast(filename)
            stats = pstats.Stats(filePath)
            Profiler.stats = stats
            Profiler.t = stats.total_tt
            reportName = "report.txt"
            reportPath = os.path.join(Profiler.directory, reportName)
            with open(reportPath, 'at') as reportFile:
                reportFile.write(filename + ": " + f"{Profiler.t:.3f}" + '\n')
            Profiler.copyToLast(reportName)

            return ret[0]
        else:
            return fun()
