import os
from functools import lru_cache

from badlands import sfd


@lru_cache(maxsize=1)
def configureSfd():
    backend = os.environ.get("BADLANDS_SFD_BACKEND", "serial")
    choices = {"serial": 0, "cpu": 1, "gpu": 2}
    if backend not in choices:
        raise ValueError("BADLANDS_SFD_BACKEND must be serial, cpu, or gpu")
    status = sfd.setSfdBackend(choices[backend])
    if status == 1:
        raise RuntimeError("Badlands SFD was built without OpenMP; rebuild with an OpenMP compiler")
    if status == 2:
        raise RuntimeError("Badlands SFD GPU offload is unavailable; check the compiler, device, and runtime")
    if status != 0:
        raise RuntimeError("Could not configure Badlands SFD backend")
    return sfd
