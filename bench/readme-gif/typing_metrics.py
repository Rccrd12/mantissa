import numpy as np
from PIL import Image
BG = np.array([42, 43, 48])
BANDS = [(482, 519), (519, 556)]
X0, X1 = 620, 1745

def ink(arr):
    return (np.abs(arr.astype(int) - BG).max(2) > 30)

def line_info(arr):
    """per line: (text right extent excluding caret or None, caret x or None)"""
    m = ink(arr)
    out = []
    for (y0, y1) in BANDS:
        band = m[y0:y1, X0:X1]
        colsum = band.sum(0)
        cols = np.where(colsum > 0)[0]
        if len(cols) == 0:
            out.append((None, None)); continue
        # caret: columns with tall vertical ink (>= 26 rows) forming a run of width <= 3 at the right end
        caret = None
        tall = np.where(colsum >= 26)[0]
        text_cols = cols
        if len(tall):
            # rightmost tall run
            r = tall[-1]; l = r
            while l - 1 in tall: l -= 1
            if r - l <= 3 and r == cols[-1]:
                caret = X0 + l
                text_cols = cols[cols < l - 1]
        ext = X0 + text_cols[-1] if len(text_cols) else None
        out.append((ext, caret))
    return out
