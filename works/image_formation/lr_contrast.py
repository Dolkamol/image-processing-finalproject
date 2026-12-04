def contrast(maps, hand):
    return maps[hand] - (maps["left"] + maps["right"]) / 2
