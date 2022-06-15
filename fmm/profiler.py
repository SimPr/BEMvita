import cProfile
import pstats

class Profiler:
    t = 0
    stats = None

def profile(fun, sort=-1, filename=None):
    ret = [None]

    def retFun():
        ret[0] = fun()

    cProfile.runctx("fun()", {'fun': retFun}, {}, sort=sort, filename=filename)
    stats = pstats.Stats(filename)
    Profiler.stats = stats
    Profiler.t = stats.total_tt

    return ret[0]

