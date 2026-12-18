# Vendored from CSSLab/maia-chess (GPL-3.0), trimmed to the training stack only.
import datetime


def printWithDate(*args, **kwargs):
    """
    Just like print, but with a date.
    """
    kwargs.setdefault('flush', True)
    now = datetime.datetime.now()
    print(now.strftime("%Y-%m-%d %H:%M:%S"), *args, **kwargs)
