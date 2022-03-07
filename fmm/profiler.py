import cProfile


def profile(fun, sort=-1, filename=None):
    cProfile.runctx("fun()", {'fun': fun}, {}, sort=sort, filename=filename)
