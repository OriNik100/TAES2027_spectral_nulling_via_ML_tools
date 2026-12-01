# Image prompts for the README (Gemini)

The README uses **one illustration**: `hero_banner.png` at the top of the page. Generate it with Gemini, check every label, and save it as `docs/images/hero_banner.png`.
The **data plots** (`fig6_pareto.png`, `fig7_psd_52_nulls.png`) are **not** AI images. They come from the notebooks (`outputs/`) and are already in `docs/images/`.
Never let an AI image stand in for a result plot.

| File name | Where it appears in the README | Aspect ratio |
|---|---|---|
| `hero_banner.png` | top of the page | 3 : 1 (e.g. 2400 × 800) |

---

## Shared style block — paste this at the start of every prompt

> Clean, modern scientific infographic in a flat vector style, like a figure in a high-quality IEEE journal or a polished GitHub README.
> Pure white background, generous whitespace, thin dark-grey (#333333) outlines, rounded rectangles with soft 4-px corner radius, no drop shadows, no gradients, no 3-D effects, no clip-art, no people, no logos.
> Consistent colour palette: chirp / radar = blue #1F77B4; proposed method = green #2CA02C; sensing-oriented solution = red #D62728; linearized baseline = black, dashed; OFDM / data = orange #FF7F0E; neutral boxes = light grey #F2F2F2.
> Sans-serif font (Helvetica / Inter style), all text horizontal, legible at 50 % zoom. Use **only** the text labels I list, spelled exactly as written; add no other words, numbers, or watermarks.

---

## 1 · `hero_banner.png` — the idea in one picture

> [shared style block]
> A wide horizontal banner (3:1). A frequency-domain power spectrum is drawn as a smooth blue curve: a flat-topped band (the spectrum of a linear-frequency-modulated radar chirp) rising from the left, flat across the middle, falling on the right.
> Inside the flat middle section, the blue curve has a regular comb of about 15 deep, narrow, V-shaped notches going far down toward the baseline. Several notches each contain a thin orange vertical bar (an OFDM data subcarrier) that fits neatly inside the notch.
> Above the comb, a small bracket labelled "spectral nulls". Below the baseline, a thin horizontal axis arrow labelled "frequency".
> On the left third, in large dark-grey text: "Beyond First-Order Spectral Nulling". Beneath it in smaller grey text: "Phase-optimized ISAC waveforms".
> Minimal, elegant, lots of whitespace; it should read as a scientific banner, not an advertisement.

**Check before saving:** the title is spelled exactly; the notches look clean and evenly spaced; there are no extra labels.

---

### Practical tips
* Ask Gemini for **"PNG, white background, at least 1600 px wide"**, then crop the whitespace.
* AI images often misspell technical text. Zoom in on every label. If one is wrong, re-generate with *"keep everything identical, only fix the label X to read Y"*, or fix it in any image editor.
* Optional: add a dark-mode variant later with `<picture>` tags. Not required for review.
