# kira-spatial-3d-viewer

Minimal real-time preview for `kira-spatial-3d` outputs.

Supported inputs (v1):
- `<prefix>.k3d.json`
- `<prefix>.k3d.bin`
- optional `polylines.json`

Pass `--polylines out/run.json` to switch between the contour layers recorded
by that run. A path to an individual polyline file opens that layer directly.

## Usage

```bash
cargo run -p kira-spatial-3d-viewer -- --mesh out/mesh --polylines out/run.json
```

## Controls

- `1/2/3`: camera presets (top/oblique/side)
- `LMB + drag`: orbit
- `Mouse wheel`: zoom
- `+/-`: increase/decrease vertical exaggeration
- `Q/E`: sensitivity mode (low/normal/high)
- `C`: toggle height colormap
- `L`: toggle contour visibility
- `,` and `.` (or `PageDown/PageUp`): previous/next contour level

The current values and hotkey legend are shown in the window title.

## Determinism

The viewer does not recompute or reorder geometry.
Given identical buffers and the same GPU/driver stack, render output is stable across runs.
