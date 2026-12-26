# The pictures of "Why Mantissa"

The README's pictures of the app come from the app itself with the mock engine, so no answer and no speed is in them. The models listed are made-up configs with the real files' sizes. Two pictures show measured things: `why-done.png` is the last frame of `docs/media/mantissa-demo.gif`, a real recording, and `assets/why-speed.svg` draws the README's speed table.

```bash
python3 serve/ui_dev.py --browser &            # http://127.0.0.1:8090
mkdir -p /tmp/why
python3 bench/readme-why/models.py /tmp/why
node bench/readme-why/shots.js /tmp/why /tmp/why
python3 bench/readme-why/compose.py /tmp/why
```

It needs Playwright for Node and Pillow. Run `compose.py` again when the GIF or the speed table changes.
