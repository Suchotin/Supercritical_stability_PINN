# Native equation font control verified in PowerPoint

The source LaTeX uses `fontspec` + Times New Roman for prose, but its mathematical glyphs are Computer Modern (CMMI12/CMR12). Latin Modern Math is the closest native OpenType MATH replacement.

Changing only the text box's `a:defRPr` does not change the native equation font in PowerPoint for Mac. The tested, effective override is a DrawingML run property inside every OMML math run:

```xml
<m:r>
  <m:rPr>
    <m:scr m:val="roman"/>
    <m:sty m:val="i"/>
  </m:rPr>
  <a:rPr>
    <a:latin typeface="Latin Modern Math"/>
    <a:ea typeface="Latin Modern Math"/>
    <a:cs typeface="Latin Modern Math"/>
  </a:rPr>
  <m:t>h</m:t>
</m:r>
```

Reuse existing `a:rPr` where present, preserving its `sz` and other settings. In particular, the reduced underbrace-caption font sizes must remain intact. Do not set `b="0"` globally: math vector symbols retain their meaningful bold styles.

Structural properties may additionally contain `m:ctrlPr/a:rPr` with the same font. This is valid and was tested. In the PDE proof it did not change the result compared with explicit math-run fonts alone.

## Tested results

`font-variants.pdf` is an actual Microsoft PowerPoint export, not an artifact-tool preview.

| Slide | Override | Font actually embedded in PDF |
|---|---|---|
| 1 | Default Cambria Math | CambriaMath |
| 2 | STIX Two Math only on a:defRPr | CambriaMath |
| 3 | STIX Two Math on all m:r/a:rPr | STIXTwoMath-Regular |
| 4 | STIX Two Math on runs and m:ctrlPr | STIXTwoMath-Regular |
| 5 | Times New Roman on runs and m:ctrlPr | CambriaMath fallback |
| 6 | Latin Modern Math on runs and m:ctrlPr | CambriaMath fallback before LM registration |

The proof's sixth slide is ready to test again after Latin Modern Math is registered/installed for PowerPoint. STIX Two Math is already installed as a system math font and is a verified fallback.

`build.py` contains the exact font override implementation. It does not modify the shared equation JSON or the user's deck.
