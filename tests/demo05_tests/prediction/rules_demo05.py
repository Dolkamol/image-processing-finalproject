from config_demo05 import CHANNELS


def nearest(dist):
    return "none" if dist is None else "right" if dist["C3"] < dist["C4"] else "left"


def baseline(erd):
    return "right" if erd[CHANNELS.index("C3")] < erd[CHANNELS.index("C4")] else "left"
