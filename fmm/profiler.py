import cProfile


def profile(fun, sort=-1, filename=None):
    ret = [None]

    def retFun():
        ret[0] = fun()

    cProfile.runctx("fun()", {'fun': retFun}, {}, sort=sort, filename=filename)
    return ret[0]

