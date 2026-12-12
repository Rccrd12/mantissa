# Fills in the keystrokes the screencast skipped while the prompt was typed: between two captured frames A and B on the
# same line, the frames for each character in between are B with the extra characters covered by the background and
# the caret moved back. Character positions come from the same page rendered at the same size (mock/lines.json).
import json, sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from typing_metrics import line_info, BANDS, BG

rec, mockdir, out = sys.argv[1:4]
P = 'Write a Python script that reads expenses.csv and prints the total spent per category, with type hints and unit tests.'
mock = json.load(open(os.path.join(mockdir, 'lines.json')))
# mock p118 too
m118 = line_info(np.asarray(Image.open(os.path.join(mockdir, 'p118.png')).convert('RGB')))
mock.append([[None if v is None else int(v) for v in l] for l in m118])
frames = json.load(open(os.path.join(rec, 'frames.json')))

def nlines(li): return 2 if li[1][0] is not None else 1
def last_line(li): return 1 if li[1][0] is not None else 0

def mock_ext(p):
    li = mock[p]; L = 1 if li[1][0] is not None else 0
    return L, li[L][0]

SPACE = 5
def caret_x(p):
    """caret position after prefix p (mock advance), on its line"""
    q = p; extra = 0
    while q > 0 and P[q - 1] == ' ':
        q -= 1; extra += SPACE
    L, e = mock_ext(q)
    return L, e + 2 + extra

def frame_n(li):
    L = last_line(li); ext, car = li[L]
    if ext is None: return None
    best = None
    for p in range(1, len(P) + 1):
        Lp, ep = mock_ext(p)
        if Lp != L: continue
        cand = abs(ep - ext)
        trailing = car is not None and car - ext >= 4
        if trailing != (P[p - 1] == ' '): cand += 3
        if best is None or cand < best[0]: best = (cand, p)
    return best[1]

os.makedirs(out, exist_ok=True)
infos = []
for fr in frames:
    a = np.asarray(Image.open(os.path.join(rec, fr['name'])).convert('RGB'))
    li = line_info(a)
    n = frame_n(li) if li[0][0] is not None and li[0][0] != 772 else None
    infos.append((li, n))

result = []
made = 0
for i, fr in enumerate(frames):
    li, n = infos[i]
    if i > 0:
        lia, na = infos[i - 1]
        if na is not None and n is not None and n - na > 1 and last_line(lia) == last_line(li) and nlines(lia) == nlines(li) \
                and li[last_line(li)][1] is not None:
            B = np.asarray(Image.open(os.path.join(rec, fr['name'])).convert('RGB')).copy()
            L = last_line(li); y0, y1 = BANDS[L]
            cb = li[L][1]
            caret_cols = B[y0:y1, cb:cb + 2].copy()
            ta, tb = frames[i - 1]['t'], fr['t']
            k = n - na
            for j, q in enumerate(range(na + 1, n)):
                img = B.copy()
                Lq, cx = caret_x(q)
                assert Lq == L
                Lq2, eq = mock_ext(q - (1 if P[q - 1] == ' ' else 0)) if q > 0 else (L, None)
                cut = cx - 1
                img[y0:y1, cut:cb + 4] = BG
                img[y0:y1, cx:cx + 2] = caret_cols
                name = f'syn_{i:05d}_{j:02d}.png'
                Image.fromarray(img).save(os.path.join(out, name))
                result.append({'name': name, 't': ta + (tb - ta) * (j + 1) / k})
                made += 1
    os.link(os.path.join(rec, fr['name']), os.path.join(out, fr['name'])) if not os.path.exists(os.path.join(out, fr['name'])) else None
    result.append({'name': fr['name'], 't': fr['t']})
json.dump(result, open(os.path.join(out, 'frames.json'), 'w'))
print('frames', len(frames), '->', len(result), 'synthesized', made)
print([(i, infos[i][1]) for i in range(40) if infos[i][1] is not None])
