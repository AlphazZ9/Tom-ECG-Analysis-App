"""Give the macOS runner a desktop's screen (CoreGraphics, no dependency).

Its screen is 1024 x 768 and Tk caps a window at the screen's width, so the
tests of the 1280 px window and of the tab bar at 1400 px would test the
runner's screen, not the app. Kept for the login session, not permanently.
"""
import ctypes
import ctypes.util

WANTED = (1920, 1080)

cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
P = ctypes.c_void_p
cg.CGMainDisplayID.restype = ctypes.c_uint32
cg.CGDisplayCopyAllDisplayModes.restype = P
cg.CGDisplayCopyAllDisplayModes.argtypes = [ctypes.c_uint32, P]
cg.CGDisplayModeGetWidth.restype = cg.CGDisplayModeGetHeight.restype = ctypes.c_size_t
cg.CGDisplayModeGetWidth.argtypes = cg.CGDisplayModeGetHeight.argtypes = [P]
cg.CGBeginDisplayConfiguration.argtypes = [ctypes.POINTER(P)]
cg.CGConfigureDisplayWithDisplayMode.argtypes = [P, ctypes.c_uint32, P, P]
cg.CGCompleteDisplayConfiguration.argtypes = [P, ctypes.c_uint32]
cg.CGDisplayPixelsWide.restype = cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
cg.CGDisplayPixelsWide.argtypes = cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
cf.CFArrayGetCount.restype = ctypes.c_long
cf.CFArrayGetCount.argtypes = [P]
cf.CFArrayGetValueAtIndex.restype = P
cf.CFArrayGetValueAtIndex.argtypes = [P, ctypes.c_long]

FOR_SESSION = 1                      # kCGConfigureForSession

display = cg.CGMainDisplayID()
modes = cg.CGDisplayCopyAllDisplayModes(display, None)
sizes = {}
for i in range(cf.CFArrayGetCount(modes) if modes else 0):
    mode = cf.CFArrayGetValueAtIndex(modes, i)
    sizes.setdefault((cg.CGDisplayModeGetWidth(mode), cg.CGDisplayModeGetHeight(mode)), mode)
print("Modes:", sorted(sizes))
if WANTED in sizes:
    config = P()
    err = cg.CGBeginDisplayConfiguration(ctypes.byref(config))
    err = err or cg.CGConfigureDisplayWithDisplayMode(config, display, sizes[WANTED], None)
    err = err or cg.CGCompleteDisplayConfiguration(config, FOR_SESSION)
    if err:
        print(f"::warning::display mode not changed (CoreGraphics error {err})")
else:
    print(f"::warning::no {WANTED[0]} x {WANTED[1]} mode on this runner")
print(f"Screen: {cg.CGDisplayPixelsWide(display)} x {cg.CGDisplayPixelsHigh(display)}")
