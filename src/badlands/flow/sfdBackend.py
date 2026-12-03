import os
from functools import lru_cache

from badlands import sfd


@lru_cache(maxsize=1)
def configureSfd():
    backend = os.environ.get("BADLANDS_SFD_BACKEND", "serial")
    choices = {"serial": 0, "cpu": 1, "gpu": 2}
    if backend not in choices:
        raise ValueError("SERIAL, cpu or gpu")
    status = sfd.setSfdBackend(choices[backend])
    if status == 1:
        raise RuntimeError("build with openmp compiler")
    return sfd
