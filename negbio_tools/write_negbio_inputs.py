# write_negbio_inputs.py: writes one text file per Open-I report, the input NegBio reads.
#
# The text is the same text docbias.py uses: the Findings and Impression sections joined with a space, for every report
# that has either section. Runs of whitespace are collapsed to one space, and "air space" is rewritten as "airspace"
# (any capitalization) so the text matches NegBio's opacity phrases. docbias.py applies the same rewrite when it checks
# for mention phrases.
#
# Usage, with any Python 3 (no packages needed), from the repository folder:
#     python3 negbio_tools/write_negbio_inputs.py [OPENI_DIR] [OUTPUT_DIR]
# Defaults: OPENI_DIR is ecgen-radiology, OUTPUT_DIR is ~/negbio_in (the folder run_negbio.sh reads).
# Expected output: 3927 files.
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

openi = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("ecgen-radiology")
out = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / "negbio_in"
out.mkdir(parents=True, exist_ok=True)

n = 0
for p in sorted(openi.glob("*.xml"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
    root = ET.parse(p).getroot()
    sec = {a.get("Label"): (a.text or "").strip() for a in root.iter("AbstractText")}
    text = (sec.get("FINDINGS", "") + " " + sec.get("IMPRESSION", "")).strip()
    if not text:
        continue
    text = " ".join(text.split())
    text = re.sub(r"\b(air) space", r"\1space", text, flags=re.IGNORECASE)
    (out / f"{p.stem}.txt").write_text(text, encoding="utf-8")
    n += 1
print(n, "files written to", out)
