# Love Heart

A 3D heart built from "I love you" in 28 phrases and scripts. Words fly in from a scattered
cloud, settle into a heart, and the heart turns slowly while white 4-point glitter flashes on
it. The Python that draws it is typed live in a code panel underneath.

Output: **720x1280, 30 fps, 15 s, H.264** (about 40 s to render on one CPU core).

Timing and rotation were measured frame by frame from a reference clip: the heart starts
tilted about -17 degrees, turns continuously, cruises at about 18-20 deg/s and ends facing the
camera. Brightness and colour sit between the two reference clips, leaning to the 15 s one.

## Requirements

- Python 3.9+
- **ffmpeg** on your PATH (`ffmpeg -version` should work)
- Python packages: `pip install -r requirements.txt`
  (numpy, opencv-python, Pillow >= 10.1, pygments)

Pillow with Raqm support is recommended so Arabic, Hebrew and Devanagari shape correctly.
Official wheels normally include it.

### Fonts

The script searches system font folders and `./fonts` next to the script.

| Used for | Looked up (first found wins) |
|---|---|
| Latin, Cyrillic, Greek | Open Sans, Segoe UI, Noto Sans, Roboto, DejaVu Sans, Arial |
| Chinese, Japanese, Korean | Noto Sans CJK, Microsoft YaHei, Yu Gothic, Malgun Gothic, PingFang |
| Devanagari, Thai | Noto Sans (auto-downloaded to `./fonts` if missing), Nirmala UI, Leelawadee |
| Hebrew, Arabic | DejaVu Sans, Noto, Segoe UI, Arial |
| Code panel | DejaVu Sans Mono, Consolas, Cascadia Mono, Menlo |

If a font group is missing and cannot be downloaded, those phrases are skipped with a warning.

## Usage

```bash
python love_heart.py                         # -> love_heart.mp4
python love_heart.py --out heart.mp4
python love_heart.py --scale 1.5             # 1080x1920
python love_heart.py --no-code               # heart only, 720x780
python love_heart.py --audio clip.mp4        # use the audio track of another file
python love_heart.py --title "my_heart.py"   # text above the code
python love_heart.py --preview 2.0 7.2 9.2   # save single frames as PNG, no video
```

| Option | Default | Meaning |
|---|---|---|
| `--out` | `love_heart.mp4` | output file |
| `--seconds` | 15 | length |
| `--fps` | 30 | frame rate |
| `--scale` | 1.0 | size multiplier (1.0 = 720x1280) |
| `--ss` | 2 | text supersampling; 1 is faster, 3 is smoother |
| `--no-code` | off | hide the code panel |
| `--title` | `love_heart.py` | label above the code |
| `--audio` | none | mux this file's audio |
| `--preview T...` | none | write `preview_TT.TT.png` frames and exit |

The video is encoded with `libx264 -preset slow -crf 12` (high quality, large file). For a
smaller file re-encode it, e.g.
`ffmpeg -i love_heart.mp4 -c:v libx264 -crf 18 -pix_fmt yuv420p small.mp4`.

## Tuning (constants at the top of `love_heart.py`)

| Constant | Effect |
|---|---|
| `YAW_KEYS` | heart angle in degrees over time (the measured rotation) |
| `INTRO_FLIGHT`, `WordHeart.start` | how fast words gather |
| `BRIGHT`, `GLOW_1`, `GLOW_2` | word colour and glow; lower for a darker, pinker look |
| `BASE_PX`, `ROW` | word size and row spacing |
| `THICKNESS`, `CAM` | heart depth and perspective |
| `N_GLITTER`, `N_AMBIENT`, `GLITTER_SHARPNESS` | amount and flash length of sparkles |
| `PHRASES` | the list of words and their font group |

The same seed is used every run, so the output is identical each time.

## Troubleshooting

- **`ffmpeg` not found:** install it and make sure it is on your PATH.
- **Boxes or missing words:** a font for that script wasn't found; put a matching `.ttf` in `./fonts`.
- **Slow:** use `--ss 1`, or `--no-code`.
