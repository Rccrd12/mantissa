"""tools/gemma4/prompt_ids.py - a user message in Gemma 4's chat format (the GGUF's own template), as token ids from
tools/strata_tokenizer.py, for mantissa-gemma4 --tokens @FILE.

  prompt_ids.py MODEL.gguf OUT.ids "the message" [--think]
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main():
    import jinja2
    import strata_tokenizer as ST
    from gguf_reader import GGUFFile
    model, out, text = sys.argv[1:4]
    think = "--think" in sys.argv[4:]
    md = GGUFFile(pathlib.Path(model)).metadata
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    prompt = env.from_string(md["tokenizer.chat_template"]).render(
        messages=[{"role": "user", "content": text}], add_generation_prompt=True, bos_token="<bos>",
        enable_thinking=think)
    ids = ST.Tokenizer.from_gguf(model).encode(prompt, parse_special=True)
    pathlib.Path(out).write_text(" ".join(map(str, ids)) + "\n")
    print(f"{len(ids)} tokens")


if __name__ == "__main__":
    main()
