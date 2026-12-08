import csv, glob, collections
import xml.etree.ElementTree as ET
from pathlib import Path

home = Path.home()
STATE = {"Positive": "pos", "Negative": "neg", "Uncertain": "unc"}
ids = [p.stem for p in sorted((home / "negbio_in").glob("*.txt"))]
labels = {}
for x in sorted(glob.glob(str(home / "negbio_out" / "chunk_??.xml"))):
    for doc in ET.parse(x).getroot().iter("document"):
        labels[doc.find("id").text] = {i.get("key").replace("CheXpert/", ""): i.text
                                       for i in doc.findall("infon")}
obs = sorted({k for d in labels.values() for k in d})
print("reports:", len(labels), "| observations found:", len(obs))
counts = collections.defaultdict(collections.Counter)
with open(home / "negbio_states_all.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["report_id", "observation", "state"])
    for i in ids:
        for o in obs:
            st = STATE.get(labels[i].get(o), "none")
            counts[o][st] += 1
            w.writerow([i, o, st])
print("%-32s%7s%7s%7s%7s" % ("observation", "pos", "neg", "unc", "none"))
for o in obs:
    print("%-32s" % o + "".join("%7d" % counts[o][s] for s in ["pos", "neg", "unc", "none"]))
print("wrote", home / "negbio_states_all.csv")
