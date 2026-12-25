# Slides

Each milestone deck goes here as PPTX **and** PDF (course GitHub-submission guide):

- `proposal.pptx` / `proposal.pdf`: week 5, updated with the lecturer's feedback
- `midterm.pptx` / `midterm.pdf`: interim, week 9
- `final.pptx` / `final.pdf`: week 13

Numbers on the slides must match `results/metrics/*.json` and the README.

## Final deck (`final.pptx`, `final.pdf`, `final_speaker_notes.md`)

Generated, not hand-edited. Our result numbers come from
`results/` through `build/slide_data.json` (literature and pilot numbers are quoted in `build_deck.js` with their source); the images are
real outputs of the frozen seed-0 models on our own test receipts (no AIForge-Doc image is used). To rebuild:

```powershell
.venv\Scripts\python.exe scripts\measure_latency.py         # optional: speed per page (GPU must be idle)
.venv\Scripts\python.exe slides\build\slide_data.py        # numbers  -> slides/build/slide_data.json
.venv\Scripts\python.exe slides\build\make_assets.py build # images   -> slides/build/assets/ (needs GPU + data/)
cd slides\build; npm install; node build_deck.js           # deck     -> slides/final.pptx + final_speaker_notes.md
```

Then export `final.pdf` from PowerPoint (File > Export > PDF). Structure follows the course's final-presentation
guide: 13 main slides for 15 minutes (definition, method, results, interpretation and errors, iterations,
conclusion), then references and 8 backup slides for questions.
