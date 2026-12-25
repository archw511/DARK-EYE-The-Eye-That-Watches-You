# DARK-EYE

A living ASCII eye that watches you.

![DARK-EYE Demo](demo.gif)

**DARK-EYE** is a real-time, full-screen black-and-white surveillance-style ASCII eye built with Python and Pygame. It pairs procedural graphics and NumPy-accelerated rendering with ballistic eye movement, organic pupil deformation, and analog CCTV artifacts to create an eerie visual experience.

## Features

- **Real-Time Tracking & Ballistic Saccades:** Smooth cursor tracking combined with micro-saccades, sudden peripheral gaze probes, and high-speed catch-up snaps.
- **Organic Pupil Dynamics:** Multi-harmonic sphincter deformation, asymmetric contraction, subtle hippus oscillations, and velocity-driven elliptical squash/stretch.
- **3D-Inspired Corneal Reflections:** Parallax-shifted curved window catchlights, Fresnel rim highlights, pinpoint fill lights, and a wet lower-lid tear meniscus.
- **Procedural Eye Anatomy:** Layered iris fibers, thick limbal ring, mottled sclera with subtle veins, and eyelid ambient occlusion.
- **Automatic Blinking & Squinting:** Natural autonomous blink timing, manual blink/squint triggers, and eyelid tracking that follows vertical gaze.
- **Analog CCTV Effects:** Sensor grain, rolling hum bar, subtle signal flicker, scanlines, and occasional horizontal row-jitter glitches.
- **Post-Processing & Fallbacks:** Optional bloom/glow, color inversion, live HUD, and an automatic pure-Python fallback if NumPy is not installed.

## Requirements

- Python 3.10+
- `pygame` (or `pygame-ce`)
- `numpy` (recommended for 176x76 grid performance; falls back to 128x56 pure Python without it)

## Installation

```bash
git clone [https://github.com/archw511/DARK-EYE-The-Eye-That-Watches-You.git](https://github.com/archw511/DARK-EYE-The-Eye-That-Watches-You.git)
cd DARK-EYE-The-Eye-That-Watches-You
pip install pygame numpy
```

## Usage

```bash
python darkeyev1.py
```

## Controls

| Key / Input | Action |
| :--- | :--- |
| `ESC` | Exit |
| `SPACE` | Blink |
| `H` | Toggle HUD |
| `B` | Toggle bloom / glow |
| `N` | Toggle CCTV noise & glitch effects |
| `R` | Toggle corneal reflections |
| `G` | Toggle micro-saccades & sudden gaze darts |
| `I` | Invert black & white colors |
| `P` | Pause animation |
| `Q` | Toggle squint |
| `Mouse` | Track cursor |
| `Left Click (Hold)` | Focus & squint |
| `Right Click` | Blink |
| `Mouse Wheel` | Adjust pupil size |

## Project Details

- **Entrypoint:** `darkeyev1.py`
- **Resolution:** `1280x720` @ `60 FPS`
- **ASCII Grid:** `176x76` (with NumPy) / `128x56` (pure Python fallback)
- **Internal Build:** `v6 SURVEILLANCE`

## License

MIT License

## Contact

For questions or suggestions, feel free to reach out via [GitHub](https://github.com/archw511/DARK-EYE-The-Eye-That-Watches-You).
````[cite: 1, 2, 3]
