def contrast(values, key):
    subject, condition, _ = key
    mean = (values[(subject, condition, "left")] + values[(subject, condition, "right")]) / 2
    return values[key] - mean
