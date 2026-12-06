# Poster

- `MMML_Poster_Submission.pdf`: the team's final submitted poster, "Does Bias Mitigation Transfer Across Modalities?"
- `references_qr.png` / `.svg`: QR code linking to `../REFERENCES.md`

## `assets/`: parts made for the poster (Shiv with Claude Code, Nov 29–30, 2026)

These were built in the team poster's style: red `#B22025`, teal `#008080`, grey `#5E5F5D`, Poppins headings and Noto Sans body text. Each PNG has its HTML source next to it, so it can be edited and re-rendered (open the HTML in Chrome and screenshot or print at 3× scale).

| File | What it is |
|---|---|
| `comic.png` / `comic.html` | Motivation comic strip, from the team's own robot illustrations (`img/p1`–`p6`) with speech bubbles and ✓ / ✗ / ✓ stamps |
| `fig1.png` / `fig1.html` | Results chart: looks-based flips, typed vs spoken, for Base, DPO-text and DPO-multi. Qwen is on the test split; Gemma is labelled validation because its test run was pending. Includes the 84% transfer callout. |
| `table1.png` / `table1.html` | Results table: what each fix removed (looks claims, record claims, behavior). Qwen test split, typed/spoken. |
| `img/dataset.png` | EgoNormia frame strip used in the Dataset panel |
| `poster.html`, `final_poster.pdf` | Full poster rebuilt in the team layout, 30×36 in |
| `poster_native.html`, `poster_editable.pdf` | The same poster with every chart and text block as vector text and shapes. This PDF was imported into Canva as page 4 of the team design, so each element is editable there. |
| `fonts/` | Noto Sans and Comic Neue TTFs (SIL Open Font License), used by `poster_native.html` so Chrome embeds real text instead of Type 3 glyphs |

Every number comes from `../POSTER_CONTEXT.md` and the result reports on this branch: Qwen from `results/qwen_fixeval/report_test.md`, Gemma from the validation reports.
