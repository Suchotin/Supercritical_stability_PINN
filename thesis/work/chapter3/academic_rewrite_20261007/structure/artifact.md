# DOCX reference contract for academic chapter revision

Reference: `/Users/suchotin/Downloads/ВКР_доработанная_Word.docx`. SHA256 `7b4391da95dc737696185eea1627ba9b956606d7717b6a92cd8de43084e491e5`. Input is preserve-only. Final artifact must be a separate DOCX. Reference render: `reference_render`, 115 pages. XML extracted read-only into `revised.xml` and `revised.json`; package hashes in `package_inventory.json`; raw style/section evidence in `template_xml_evidence.json`.

## Scope and slots

Stable location is word/document.xml/w:body child index before edit, 0-based [start,end).
- Preserve user revised chapter1 [33,256) except addressable insertions/references needed to move methods out of appendices.
- Preserve chapter2 [256,435) physical/model/architecture content except explicit insertion slots and replace methods2.4 [395,430).
- Replace chapter3 [435,576).
- Preserve structure and update conclusions/abstract numerical claims [0,8), [576,587).
- Preserve bibliography [587,621) and append verified additional references if used.
- Remove methods appendicesБ [626,699) andВ [699,710) after incorporating needed content.
- Preserve А [621,626), Г [710,715), Д [715,724) unless result renumbering/replacement needs explicit changes. Parent will remove or revise obsolete result catalog if redundant.
- Preserve final section [724].
- Exact insertion text/anchors in `academic_insertions.json`. All current crossrefs and texts in `all_cross_references.json`.

## Page system

One portrait A4 section: w11906 h16838 twips; L1701 (~30mm), R850 (~15mm), T/B1134 (~20mm), header/footer454 (~8mm). One column. No different-first-page/odd-even-page behavior. Chapter Heading1 inserts page break before. Keep single section unless absolutely necessary.

## Typography

Default Times New Roman12pt, ru-RU, 1.5 line (360 automatic units). Normal: justified, first-line709twips (~12.5mm). BodyText inherits Normal.
Heading1: black bold17pt, centered, firstline0, pageBreakBefore, keepNext/keepLines, after12pt. Heading2:black bold14pt,left,outline1, before12/after6pt,keepNext/keepLines. Heading3:blackbold inherits12pt,left,outline2,before12/after6pt,keepNext/keepLines. Two erroneous assignments in source:2.4 and3.5 useHeading3; correct them toHeading2.
Equation:center, firstline0, before/after6pt, keepLines. Native OMML; do not replace equations with screenshots. Formula numbers are static text and require explicit renumbering.
Where:firstline0,left1213twips (~21.4mm). Figure:center, firstline0, before6/after3pt,singleline,keepNext. ImageCaption:centerblack,firstline0,after12pt. TableCaption:leftblack,firstline0,before6/after3pt,keepNext. Bibliography:hanging567twips(~10mm), inheritedbodyfont.

## Tables and figures

20 reference tables. Typical full-width table9350–9355twips(~165mm), fixed layout, outside+inside black0.5pt lines, no colorfill; headerrepetitionenabled. Source added table2.4 has TableGrid,9200twips,gray0.5ptborders. Preserve thesisstyle; new numeric tables may be10pt/singleline, keepcellsreadable, avoidjustified textinshortcolumns. Captionbeforetable, explanationsafter.
46 mediaparts, centered figures with captions; retain originalartwork outsideeditedscope. New plots require legible axis quantities/units, Russian labels, decimalcommas, differinglinestyles sufficient ingrayscale, bounds showingall data. New section3 should nothideN2.5behind an absentperiodmeasure.

## Recurring material and package preservation

Header1 is centeredgray reviewbanner, source text mentions olddateandLaTeX. Parent explicitly plans replacement withcurrent editorialWordversionbanner. Footer1 centeredPAGEnum. Source has comments/customXml/footnotes/endnotes/numbering/theme; preserveopaquepartsunless correspondingeditrequiresrepair. Sevencomments inventoried incomments.json, including one usercomment. Do not silentlyorphancomments whenreplacingchapter3. Mark resolved/retainreviewexplanationasappropriate. No contentcontrols.

## Fidelity checks

Source files remain byte-identical. Preserve formatting of uneditedphysical/modelcontent. Ensure no dangling appendix references, figure/formula labels or comment anchors. Render final and inspect allpages; compare unchangedpagepatterns withreference. Current reference inspected atfullsize45,60,64,109. Originalissues not to preserve: formulaВ.1overflow on109; emptyOMML squares in table2.1footnoteon45; overjustified tabletext; incorrectheadinglevels. Remainingreferencepages renderexists but comprehensivefinalQA remainsmandatory.
