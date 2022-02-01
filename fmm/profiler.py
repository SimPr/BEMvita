import cProfile


def profile(fun, sort=-1, filename=None):
    # TODO: output to text file
    cProfile.runctx("fun()", {'fun': fun}, {}, sort=sort, filename=None)
