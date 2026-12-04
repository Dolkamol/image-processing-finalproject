def nearest(dist):
    if dist is None:
        return "none"
    return "right" if dist["C3"] < dist["C4"] else "left"
