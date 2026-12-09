import re, sys
src = open(sys.argv[1]).read()
out = ["// More of ggml's grids (ggml/src/ggml-common.h, MIT License, Copyright (c) 2023-2024 The ggml authors), for the",
       "// types src/ik2 decodes through decode_value: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ1_S / IQ1_M.  Written by",
       "// tools/gen_ik2_tables.py from third_party/ggml/ggml-common.h - not by hand.",
       "#pragma once"]
for name, macro in (("iq2xxs_grid", "IK2_IQ2XXS_GRID"), ("iq2xs_grid", "IK2_IQ2XS_GRID"), ("iq2s_grid", "IK2_IQ2S_GRID"),
                    ("iq3s_grid", "IK2_IQ3S_GRID"), ("iq1s_grid", "IK2_IQ1S_GRID")):
    m = re.search(r"GGML_TABLE_BEGIN\((\w+), " + name + r", (\w+)\)(.*?)GGML_TABLE_END\(\)", src, re.S)
    vals = [v for v in re.split(r"[\s,]+", m.group(3).strip()) if v]
    out.append(f"// {name}: {len(vals)} {m.group(1)}")
    lines = [", ".join(vals[i:i + 6]) for i in range(0, len(vals), 6)]
    out.append(f"#define {macro} \\")
    out += [f"    {l}, \\" for l in lines[:-1]] + [f"    {lines[-1]}"]
print("\n".join(out))
