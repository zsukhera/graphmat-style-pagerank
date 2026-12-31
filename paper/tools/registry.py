#!/usr/bin/env python3
"""Keeps the evidence registry of draft/manuscript.md in step with its text.

    python tools/registry.py            (run from paper/)

1. Gives every new claim marker written as [claim:C000] the next free id.
2. Rebuilds the References section from draft/source_manifest.json, in order of
   first citation ([@E...]).
3. Rebuilds draft/claims.csv: one row per claim id, with the SHA-256 of its
   normalized text. A claim keeps its verification status only while its text
   is unchanged, so an edited claim has to be verified again.

Marking a source or a claim as verified is done by hand, by a human author who
has opened the source; this script never does it.
"""
import csv
import hashlib
import json
import re

MS, SOURCES, CLAIMS = "draft/manuscript.md", "draft/source_manifest.json", "draft/claims.csv"
FIELDS = ["claim_id", "section", "claim_kind", "claim_text_sha256", "evidence_ids", "verification_status",
          "uncertainty", "analysis_intent"]
CLAIM = re.compile(r"\[claim:(C[0-9]{3,8})\]")
EVID = re.compile(r"\[evidence:([E0-9,\s]+)\]")
CITE = re.compile(r"\[@(E[0-9]{3,8})\]")
KIND = {"Abstract": "result", "Results": "result", "Conclusion": "result", "Implementation": "method",
        "The GraphMat baseline": "method", "Experimental setup": "method", "Discussion": "interpretive",
        "Author contributions": "declaration", "Funding": "declaration", "Competing interests": "declaration",
        "Ethics and consent": "declaration", "Data and code availability": "declaration",
        "AI-use disclosure": "declaration", "BFS and SSSP": "result"}
REF_BASE = 800  # the reference entry of source E0nn is claim C8nn


def normalize(text):
    text = re.sub(r"<!--|-->", " ", text)
    text = CLAIM.sub(" ", EVID.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip().lower()


def initials(name):
    parts = name.replace(".", "").split()
    if len(parts) < 2 or name.endswith("Corporation"):
        return name
    return " ".join(p[0] + "." for p in parts[:-1]) + " " + parts[-1]


def reference(n, s):
    a = [initials(x) for x in s["authors"]]
    who = a[0] + " et al." if len(a) > 6 else (", ".join(a[:-1]) + " and " + a[-1] if len(a) > 1 else a[0])
    ids = s["identifiers"]
    where = "doi:" + ids["doi"] if ids["doi"] else ids["url"]
    year = f", {s['year']}" if s["year"] else ""
    eid = s["evidence_id"]
    comma = "" if s["title"][-1] in "?!" else ","
    return (f"{n}. {who}, \"{s['title']}{comma}\" {s['locator']}{year}. {where} "
            f"<!-- [claim:C{REF_BASE + int(eid[1:]):03d}] [@{eid}] -->")


def main():
    text = open(MS, encoding="utf-8").read()
    sources = {s["evidence_id"]: s for s in json.load(open(SOURCES, encoding="utf-8"))["sources"]}

    used = [int(c[1:]) for c in CLAIM.findall(text) if 0 < int(c[1:]) < REF_BASE]
    nxt = [max(used, default=0) + 1]

    def number(m):
        nxt[0] += 1
        return f"[claim:C{nxt[0] - 1:03d}]"
    text, added = re.subn(r"\[claim:C000\]", number, text)

    head, rest = text.split("<!-- references:start -->")
    _, tail = rest.split("<!-- references:end -->")
    order = list(dict.fromkeys(CITE.findall(head)))
    missing = [e for e in order if e not in sources]
    if missing:
        raise SystemExit(f"cited but not in the source manifest: {missing}")
    refs = "\n".join(reference(i, sources[e]) for i, e in enumerate(order, 1))
    text = f"{head}<!-- references:start -->\n{refs}\n<!-- references:end -->{tail}"
    open(MS, "w", encoding="utf-8", newline="\n").write(text)

    old = {}
    try:
        old = {r["claim_id"]: r for r in csv.DictReader(open(CLAIMS, encoding="utf-8", newline=""))}
    except FileNotFoundError:
        pass
    claims, section, fenced = {}, "Front matter", False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        if fenced:
            continue
        if line.startswith("## "):
            section = line[3:].strip()
        ids = CLAIM.findall(line)
        ev = set(CITE.findall(line))
        for group in EVID.findall(line):
            ev.update(x.strip() for x in group.split(",") if x.strip())
        for cid in ids:
            c = claims.setdefault(cid, {"section": section, "text": [], "ev": set()})
            c["text"].append(line)
            c["ev"].update(ev)
    rows = []
    for cid in sorted(claims):
        c = claims[cid]
        kind = KIND.get(c["section"], "factual")
        digest = hashlib.sha256(normalize(" ".join(c["text"])).encode("utf-8")).hexdigest()
        prev = old.get(cid, {})
        rows.append({"claim_id": cid, "section": c["section"], "claim_kind": kind, "claim_text_sha256": digest,
                     "evidence_ids": ";".join(sorted(c["ev"])),
                     "verification_status": prev.get("verification_status", "unverified")
                     if prev.get("claim_text_sha256") == digest else "unverified",
                     "uncertainty": "not_estimated" if kind == "result" else "not_applicable",
                     "analysis_intent": "descriptive" if kind == "result" else "not_applicable"})
    with open(CLAIMS, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    uncited = sorted(set(sources) - set(order) - {e for c in claims.values() for e in c["ev"]})
    print(f"{added} new claim ids, {len(rows)} claims, {len(order)} references, sources never used: {uncited or 'none'}")
    no_ev = [r["claim_id"] for r in rows if not r["evidence_ids"]]
    if no_ev:
        print("claims without evidence:", no_ev)


if __name__ == "__main__":
    main()
