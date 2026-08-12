# Annotation Instructions — shared_annotation_50.csv

## Setup
1. Start Doccano (Docker) and log in.
2. Create a new project:
   - Task type: **Document Classification**
   - Name: anything (e.g., "Shared Annotation 50")
3. Go to the **Dataset** tab → **Import**:
   - File: `shared_annotation_50.csv`
   - Format: **CSV**
   - Task: **Category Classification**
   - Column mapping: `text` → Text
4. Go to the **Labels** tab and create exactly these 4 labels:
   - `Positive` (hotkey `p`)
   - `Negative` (hotkey `n`)
   - `Neutral` (hotkey `u`)
   - `Irrelevant` (hotkey `i`)

## Annotating
5. Open an example → read the tweet → judge the sentiment **towards the entity mentioned in the tweet** (e.g., "Amazon" in "Google and Amazon were the biggest imitators..." — judge both) → press the hotkey or click the label.
6. Annotate ALL 53 rows. Do not skip any.

## Export
7. **Dataset** tab → **Export** → Format: **CSV** → **Export**.
8. Send the downloaded `admin.csv` (or whatever name) back.

## Notes
- Do not change any label names — the score script relies on exact names.
- If a row was already labeled in the file, ignore/overwrite it; your judgment is what counts.