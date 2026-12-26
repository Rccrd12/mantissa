# The pictures of "Why Mantissa"

The README's pictures of the app come from the app itself with the mock engine, so no measured speed is in them. The models listed are made-up configs with the real files' sizes. In `why-files.png` and `why-ask.png` the model's part is written in `scene.py`; the file tools, the differences and the card are the app's. Two pictures are real: `why-terminal.png` and `why-live.png` are frames of `docs/media/mantissa-demo.gif`, and `assets/why-speed.svg` draws the README's speed table.

```bash
python3 serve/ui_dev.py --browser &            # http://127.0.0.1:8090
python3 bench/readme-why/scene.py /tmp/why --port 8091 &
mkdir -p /tmp/why
python3 bench/readme-why/models.py /tmp/why
node bench/readme-why/shots.js /tmp/why /tmp/why
python3 bench/readme-why/compose.py /tmp/why
```

It needs Playwright for Node and Pillow. Start `scene.py` again before every `shots.js`: it plays its scenes once. Run `compose.py` again when the GIF or the speed table changes.
