# Preset schema

Each `presets/<name>.yaml` describes one document type. The cropper turns a detected
face + head crown into an exact-size photo using these fields. All distances are in
**millimetres** (the physical print), converted to pixels with the chosen DPI.

```yaml
name: turkey_passport            # unique id (matches filename)
document: "Human-readable title"
description: "One-line summary"
sources: ["https://...", ...]    # authoritative requirement sources

photo:
  width_mm:  50                  # final printed photo width
  height_mm: 60                  # final printed photo height

print:
  default_dpi: 300               # 300 standard, 600 for very small photos

# --- vertical scale: how tall the head (chin -> crown/top-of-hair) must be ---
head_height_mm: { min: 32, target: 34, max: 36 }

# --- vertical position: ONE anchor that fixes where the head sits ---
vertical_anchor:
  mode: crown_top_margin         # crown_top_margin | eye_from_bottom
  mm:   { min: 4, target: 7, max: 10 }
  #  crown_top_margin -> distance from the top edge to the crown (top of hair)
  #  eye_from_bottom  -> distance from the bottom edge to the eye line

background:
  type: white                    # white | off_white | light_gray (label only)
  replace_rgb: [255, 255, 255]   # colour used when --replace-bg is set
  uniformity_max_std: 6.0        # max CIELAB L* std of the real bg for a PASS

digital:                         # optional online-submission variant
  enabled: true
  long_edge_px: 709              # downscale so the long edge == this
  max_bytes: 240000              # iteratively lower JPEG quality to fit

notes: ["free-form reminders shown to the user"]
```

Geometry: the head is scaled so `chin->crown == head_height_mm.target`, positioned by
the `vertical_anchor`, and centred horizontally on the eye-midpoint. The measured head
height and anchor are reported so compliance against `min/max` is auditable.
