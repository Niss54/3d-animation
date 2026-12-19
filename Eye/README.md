# ASCII Eye — Cinematic Truecolor Eye Animation

> Crafted by **niss** (`coded.by.niss`) · Licensed under the [MIT License](LICENSE)

A high-resolution, truecolor **ASCII Eye** animation engine and interactive browser studio. Turn any close-up eye photograph into a living portrait drawn stroke by stroke with directional typography — preserving razor-sharp eyebrows, delicate eyelashes, and warm natural brown iris depth.

---

## Highlights

- **Directional Stroke Mapping** — uses Sobel tangent orientation (`|`, `/`, `-`, `\`) so eyebrow hairs and eyelashes sweep naturally instead of collapsing into flat blobs.
- **Real Closed-Lid Morph (`--closed`)** — aligns a real closed-eye reference photo onto the open eye using OpenCV `getPerspectiveTransform` / `warpPerspective` + LAB skin color transfer for lifelike blinks with real downward-fanning lashes.
- **OpenCV CLAHE Eyebrow Enhancement** — keeps natural dark arched eyebrows razor-sharp without noisy halos.
- **Subtle Natural Brown Grading (`--brown`)** — removes cool phone-flash glare softly with controllable natural brown warmth (default `0.30`, never over-orange).
- **Stroke-by-Stroke Artist Reveal** — draws in order: **eyebrow arch → eyelids & lashes → brown iris bloom → warm skin shading**.
- **Realistic Dynamic Blinking** — fast-close / soft-open eyelid sweep with feathery curved lashes, leaving the eyebrow locked and natural.
- **Living Atmosphere** — subtle character shimmer, warm cocoa-amber iris pulse, eyebrow sheen sweep, gentle breathing zoom, and ambient dust motes.
- **Multiple Outputs** — crisp H.264 MP4, palette-optimized preview GIF, PNG stills, and live 24-bit ANSI terminal playback.
- **Photoreal Mode (`--style photoreal`, default)** — fuses the organic random draw-in reveal from `ASCII eyes` with the vibrant `Colour -eye` (` .:-=+*cs#%@` + faint truecolor backing) formula so the portrait stays unmistakably faithful to the real photograph.
- **Interactive Web Studio (`index.html`)** — zero fake cartoon eyes: plays your local rendered MP4s when opened locally, and gracefully presents a **100% client-side photo-to-ASCII live studio** when hosted on GitHub Pages (photos never leave your browser).

---

## Privacy First

- Personal eye photographs (`*.jpg`, `*.jpeg`, `*.png`, `*.webp`), local calibration files (`eye_config.json`), and rendered videos/GIFs (`*.mp4`, `*.gif`) are **strictly excluded via `.gitignore`**.
- **No personal photos are included in this repository or uploaded by the web app.**

---

## Local Setup (Python Engine)

### Requirements
- Python 3.9+
- [FFmpeg](https://ffmpeg.org/download.html) available on `PATH` (for MP4/GIF export)

```bash
pip install -r requirements.txt
```

### Usage

Place a close-up eye photograph in this folder (or pass its path via `--image`):

```bash
# Render 15 s truecolor H.264 MP4 (default 220 cols, 30 fps)
python eye_ascii.py --image your_eye.jpg --out eye_ascii.mp4

# Export both MP4 and a shareable preview GIF
python eye_ascii.py --image your_eye.jpg --out eye_ascii.mp4 --gif eye_ascii_preview.gif

# Save quick PNG preview stills at specific timestamps
python eye_ascii.py --image your_eye.jpg --stills 1.1 2.6 4.8 5.62 7.35 11.35 --stills-dir previews

# Pair an open eye photo with a real closed-eye reference for OpenCV-aligned blinking
python eye_ascii.py --image open.jpg --closed closed.jpg --brown 0.30 --out eye_real_blink.mp4

# Live 24-bit ANSI playback inside a truecolor terminal
python eye_ascii.py --image your_eye.jpg --live
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--image` | auto-detect | Path to your close-up eye photo |
| `--config` | `eye_config.json` | Optional local JSON calibration for exact crop, eyebrow, eyelid, iris, and pupil coordinates |
| `--out` | `eye_ascii.mp4` | Output MP4 file path |
| `--gif` | none | Optional palette-optimized GIF path |
| `--cols` | `220` | ASCII characters per row |
| `--cw` / `--ch` | `6` / `10` | Glyph cell dimensions in pixels |
| `--fps` | `30` | Output frame rate |
| `--duration` | `15.0` | Total animation length in seconds |
| `--closed` | none | Optional real closed-eye reference photo for OpenCV perspective-aligned blinking |
| `--brown` | `0.30` | Subtle natural brown iris warmth (`0.0` = raw photo, `1.0` = stronger warmth) |
| `--style` | `photoreal` | `photoreal` (`ASCII eyes` + `Colour -eye` fusion) or `cinematic` (dark editorial) |
| `--stills T...` | none | Export PNG stills at the given timestamps (seconds) and exit |
| `--live` | off | Play 24-bit ANSI truecolor animation live in the terminal |

### Optional Local Calibration (`eye_config.json`)

For pixel-accurate eyebrow protection and natural blinking on your own photo, create a local (git-ignored) `eye_config.json`:

```json
{
  "image": "your_eye.jpg",
  "crop": [0, 155, 1200, 1235],
  "iris": [660, 910, 136, 118],
  "pupil": [658, 902, 42, 40],
  "catchlight": [725, 908, 16],
  "upper_lid": [[352, 976], [520, 838], [665, 804], [825, 832], [946, 922]],
  "lower_lid": [[352, 976], [550, 1014], [630, 1028], [780, 1005], [946, 922]],
  "brow_box": [0, 165, 1200, 665],
  "lid_skin_sample": [500, 710, 790, 775]
}
```

---

## Interactive Web Studio (`index.html`)

Open `index.html` in any modern browser (or host via GitHub Pages):
- **Local Mode**: automatically plays your local rendered MP4 animations (`eye_155553_ascii.mp4` / `eye_ascii.mp4`).
- **Upload Mode**: drop any real close-up eye photo to render a truecolor `ASCII eyes` draw-in animation entirely inside your browser — zero uploads, zero fake placeholder eyes.

---

## License

MIT © 2026 **niss** ([Niss54](https://github.com/Niss54/3d-animation))
