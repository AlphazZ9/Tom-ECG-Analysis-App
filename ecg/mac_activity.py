"""Tells macOS the app is at work, so App Nap does not slow an analysis left
running behind another window. The Mac may still go to sleep."""
from __future__ import annotations

import ctypes
import ctypes.util
import logging
import sys
from typing import Optional

log = logging.getLogger("ecg")

# NSActivityUserInitiatedAllowingIdleSystemSleep
_OPTIONS = 0x00FFFFFF & ~(1 << 20)
_token: Optional[int] = None          # held until the app quits


def keep_awake() -> bool:
    """Ask for it, once; True when macOS granted it, False on other systems."""
    global _token
    if sys.platform != "darwin":
        return False
    if _token:
        return True
    try:
        ctypes.CDLL(ctypes.util.find_library("Foundation"))
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
        ptr = ctypes.c_void_p

        def send(obj, name: bytes, *args, types=()):
            fn = ctypes.CFUNCTYPE(ptr, ptr, ptr, *types)(("objc_msgSend", objc))
            return fn(obj, objc.sel_registerName(name), *args)

        reason = send(objc.objc_getClass(b"NSString"), b"stringWithUTF8String:",
                      b"ECG analysis", types=(ctypes.c_char_p,))
        info = send(objc.objc_getClass(b"NSProcessInfo"), b"processInfo")
        token = send(info, b"beginActivityWithOptions:reason:", _OPTIONS, reason,
                     types=(ctypes.c_uint64, ptr))
        _token = send(token, b"retain") if token else None
    except Exception:
        log.debug("App Nap not turned off", exc_info=True)
    return bool(_token)
