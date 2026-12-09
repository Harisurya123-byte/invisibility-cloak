# Invisibility Cloak + Magic Mirror

The classic party trick, with **no ML model at all** - just OpenCV colour
masking. Capture a clean background, then hold up a solid bright cloth and
it vanishes, revealing the empty room behind you. Press **M** and the same
camera turns into a magic mirror with a cartoon look and glowing edges.

## Run

Use Python 3.12. From this folder:

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python invisibility_cloak.py
```

Or run `./start.sh`. Options: `--camera 1` for another camera,
`--width 1280` for a bigger frame, `--no-auto-background` to skip the
startup capture and use **B** manually.

## How it works

1. **Background**: at startup you get 3 seconds to step out of frame, then
   the app takes the median of 20 frames as the clean background (a stray
   passer-by mostly disappears from a median).
2. **Mask**: each frame is converted to HSV and pixels inside the cloak
   colour range are masked. Red needs two ranges because red wraps around
   the hue wheel (0 and 179). The mask is cleaned with morphological
   opening (kills specks) and dilation (closes holes, stops edge fringe).
3. **Composite**: masked pixels are replaced with the background, all
   other pixels pass through untouched. All of this logic lives in
   `cloak.py` in pure NumPy - no camera, no OpenCV - so it is unit-tested
   with synthetic arrays.

## Controls

| Key | Action |
| --- | ------ |
| `B` | Recapture the background (step out of frame first) |
| `1` / `2` / `3` | Cloak colour: red / green / blue |
| `S` | Save a snapshot PNG to `snapshots/` |
| `M` | Toggle magic mirror mode (cartoon + edge glow) |
| `Q` / `Esc` | Quit |

## Tips for best results

- **Solid, bright cloth** - a cheap red bedsheet or tablecloth is perfect.
  Patterns, shadows and wrinkles break the mask.
- **Steady camera** - the background is a fixed photo; if the camera
  moves, recapture with `B`.
- **Good, even light** - dim or flickering light makes colours drift out
  of range. Face a window or a lamp.
- Keep the cloth a different colour from your clothes, skin and the room,
  and keep it moving slowly - fast motion blurs the colour.

## Files

- `invisibility_cloak.py` - camera loop, background capture, magic mirror effect, drawing.
- `cloak.py` - HSV presets, mask clean-up (NumPy morphology) and compositing. No camera or OpenCV needed.
- `tests/` - camera-free tests: synthetic colour patches, mask clean-up, compositing.
- `snapshots/` - where `S` saves PNGs (git-ignored).

Run the tests with `python -m pip install pytest && python -m pytest`.
