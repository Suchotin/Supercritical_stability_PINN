# Native equations workflow

The installed `@oai/artifact-tool` exports native Office Math from a text math run. No image is produced. Use it to author equation text boxes:

```javascript
shape.text = [{ latex: 'x', displayMode: 'block' }];
shape.text.style = {
  typeface: 'Cambria Math', fontSize: 20, color: '#1E1E1E',
  verticalAlignment: 'top', autoFit: 'none', wrap: 'none',
  insets: { left: 0, right: 0, top: 0, bottom: 0 }
};
```

The resulting slide XML contains `p:sp/p:txBody/a:p/a14:m/m:oMathPara`. Replace only the child of `a14:m` with an equation's `omml_compatible` from `converted_equations.json`. Preserve the surrounding text box and `a:pPr/a:defRPr` font/size. Equation shapes are editable Office equation objects. No image part or drawing media relationship is needed.

## Reliable conversion

The artifact-tool built-in LaTeX parser has incomplete support. For example, `\\rho`, `\\Delta`, `\\quad`, and `\\mathbf` are not recognized, and shorthand `\\frac12` is parsed incorrectly. Do not use it on arbitrary equations.

`convert_equations.py` compiles the exact LaTeX in `equation_mapping.json` with installed TeX4ht (`make4ht`, pdfLaTeX, T2A input) to MathML. It then converts with Microsoft's installed transform:

`/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl`

The output retains native fractions, indices, n-ary operators, cases, accents, underbraces, Russian labels, and matrix/equation rows. No new packages were installed.

`normalize_omml.py` creates `omml_compatible`: equation-array rows become a one-column Office Math matrix. This preserves all mathematical contents and fixes an artifact-tool preview importer bug that renders each token of an `m:eqArr` on a separate row. Both representations remain native math.

`append_faces.py` adds the compact two-row donor flow/enthalpy definition, yielding 25 items.

## Proof files

- `proof_mathml.pptx`: editable fractions, indices, a matrix, and operators, with no media.
- `complex-native.pptx`: four original complicated formulas converted with the Microsoft transform and imported for preview.
- `complex-1.png` through `complex-4.png`: artifact-tool previews of those native equation objects.
- `faces-native.pptx`, `faces-1.png`: new compact face-value definitions.

The face-value proof uses a 610 × 90 pixel text box with font size 20 pixels (15 pt). Its visible content occupies approximately 590 × 50 pixels.

## Verification limits

Structural checks confirmed `a14:m` / `m:oMath` contents and absence of generated equation image parts. Artifact-tool imports and renders native OMML. Its preview does not faithfully stretch `m:groupChr` underbraces, even when the source OMML is correct. Native Microsoft PowerPoint rendering was not inspected: application scripting was unavailable under the current sandbox (Connection Invalid). The installed PowerPoint dictionary exposes native application scripting and PDF export, but no app state was changed.

## Verified PowerPoint compatibility fixes

Actual Microsoft PowerPoint PDF export was subsequently exercised successfully through application scripting with sandbox escalation. `complex-normalized-pp-1.png` and `complex-spaced-pp-4.png` show corrected native rendering.

TeX4ht emits supplementary mathematical alphabet code points (U+1Dxxx). PowerPoint for Mac dropped several of these from native equations. `normalize_math_alphabet.py` converts them to BMP letters and explicit native `m:rPr/m:scr` and `m:sty` properties. This restores t, z, rho, w, p, g and preserves bold/script variants. Do not omit this step.

`refine_mathml.py` also preserves TeX quad/qquad spaces as U+2003 with xml:space preservation, propagates MathML variants, restores script L, combines the digits in base 10 before exponentiation, and groups the LSQ squared bracket as a single expression. The current `converted_equations.json` includes all these corrections. Separate underbrace compatibility testing is owned by the forward_closure_check agent.
