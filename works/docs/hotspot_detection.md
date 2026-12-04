# hotspot_detection/: find the hotspot

The files run in this order. Each file holds one step.

| File | Input → output | Why |
| --- | --- | --- |
| `threshold.py` | Blurred map → mask of the lowest 10% of the strip | A percentile always keeps the same share, so weak imagery maps also give a mask (a fixed −15% gave "no hotspot" on about half the maps in demo01) |
| `morphology.py` | Mask → close then open, elliptical kernel 7 px | Close fills holes and joins near pieces; open removes specks. The mask is padded so the image edge does not act as a wall |
| `region.py` | Mask → largest connected piece (8-connected) = hotspot | The mask may still hold several pieces |

There is **no strength check**: the contrast measures the difference between hands, not the size of the drop, so a small but lopsided drop still counts (in demo03, the old −10% check threw away 5 maps).
