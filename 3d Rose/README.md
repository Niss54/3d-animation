# Blooming Rose (Python)

A glowing particle rose that blooms from a bud into a full flower while rotating. The `rose_vscode.py` script also builds a 1080x1920 portrait video with a VS Code window at the bottom typing out the code.

## Features
- Bud to flower bloom with rotation
- Dotted petals with lighting and depth
- Animated glowing swirl around the stem
- Floating particles
- Typing VS Code window with syntax colors (`rose_vscode.py`)

## Requirements
- Python 3.9+
- ffmpeg (needed to save videos)

Install the Python packages:

```bash
pip install -r requirements.txt
```

Install ffmpeg:
- Windows: `winget install ffmpeg`
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`

## Usage

Rose + VS Code video (1080x1920):

```bash
python rose_vscode.py            # writes rose_vscode.mp4
python rose_vscode.py --png 200  # saves frame 200 as preview.png
```

Rose only:

```bash
python rose_v6.py            # live preview window
python rose_v6.py --save     # writes rose.mp4
python rose_v6.py --fast     # smaller and faster (720x900)
python rose_v6.py --png 200  # saves one frame as rose_frame.png
```

Rendering takes about 2-4 minutes depending on your computer.

## Customize
| What | Where |
|---|---|
| Video length | `FRAMES` |
| Bloom speed | `FRAMES * 0.68` in `frame()` |
| Bud size | `g = 0.40 + 0.60 * bl` in `petals()` |
| Petal layers | `LAYERS` |
| Petal opening | `PHI_OPEN` |
| Petal lip curl | `FLARE` |
| Dot density | `520 + 1150 * t ** 1.2` |
| Swirl timing | `swirl()` |
| Code shown in VS Code | `CODE = """..."""` (max 60 chars per line) |

## Files
- `rose_vscode.py`: rose video with the VS Code window
- `rose_v6.py`: rose animation only
- `requirements.txt`: Python dependencies
