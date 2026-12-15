import json, sys, os
d = sys.argv[1]; f = json.load(open(os.path.join(d, 'frames.json')))
with open(os.path.join(d, 'list.txt'), 'w') as o:
    for a, b in zip(f, f[1:] + [None]):
        o.write(f"file '{a['name']}'\n")
        o.write(f"duration {((b['t'] if b else a['t'] + 0.1) - a['t']):.4f}\n")
    o.write(f"file '{f[-1]['name']}'\n")
