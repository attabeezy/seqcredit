#!/usr/bin/env python3
"""Check that every DOI in a text or markdown file resolves to the paper it is cited as.

Standard library only. Queries the free Crossref REST API (api.crossref.org).

For each DOI found, the script prints the title, first author, year, journal and
any retraction or correction notice Crossref lists. When the DOI sits in a
markdown link written as [Author Year](https://doi.org/...), the script also
compares the link text with the Crossref record and flags a mismatch in first
author surname or in year (a difference of one year is allowed, because a paper
can appear online the year before its issue).

Usage:
    python tools/check_refs.py docs/references.md
    python tools/check_refs.py paper.md --mailto you@example.org
    python tools/check_refs.py paper.md --csv results/ref_check.csv

Exit status is 0 when every DOI resolved without a mismatch, 1 otherwise.
If Crossref does not know a DOI the script tries DataCite, which registers arXiv
DOIs (10.48550). A DOI found at neither is reported as UNRESOLVED; check it by
hand before concluding anything. Retraction notices are only listed for Crossref
records, so a DataCite hit says nothing about retraction.
"""
import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

LINK_RE = re.compile(r"\[([^\]]+)\]\(<?https?://(?:dx\.)?doi\.org/([^)\s>]+)>?\)", re.I)
BARE_RE = re.compile(r"\b(10\.\d{4,9}/[^\s<>\"'\])]+)", re.I)
API = "https://api.crossref.org/works/"
DATACITE = "https://api.datacite.org/dois/"


def clean_doi(doi):
    doi = urllib.parse.unquote(doi).strip()
    return doi.rstrip(".,;:")


def extract(text):
    """Return a list of (doi, link_text or None), first occurrence of each DOI."""
    found, seen = [], set()
    for m in LINK_RE.finditer(text):
        doi = clean_doi(m.group(2))
        if doi.lower() not in seen:
            seen.add(doi.lower())
            found.append((doi, m.group(1)))
    for m in BARE_RE.finditer(text):
        doi = clean_doi(m.group(1))
        if doi.lower() not in seen:
            seen.add(doi.lower())
            found.append((doi, None))
    return found


def fetch(doi, mailto, retries=3, base=API):
    url = base + urllib.parse.quote(doi, safe="/")
    ua = "yara-seqcredit-check-refs/1.0"
    if mailto:
        ua += f" (mailto:{mailto})"
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
                return (data["message"] if "message" in data else data["data"]), None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, "not found"
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return None, f"HTTP {e.code}"
        except Exception as e:  # network trouble, timeout, bad JSON
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return None, f"request failed: {type(e).__name__}"
    return None, "request failed"


def summarize(msg):
    title = (msg.get("title") or [""])[0]
    authors = msg.get("author") or []
    first = (authors[0].get("family") or authors[0].get("name") or "") if authors else ""
    year = None
    for key in ("published", "published-print", "published-online", "issued"):
        parts = (msg.get(key) or {}).get("date-parts") or [[None]]
        if parts and parts[0] and parts[0][0]:
            year = parts[0][0]
            break
    journal = (msg.get("container-title") or [""])[0]
    notices = []
    for u in msg.get("updated-by", []) or []:
        notices.append(f"{u.get('type', 'notice')} ({u.get('DOI', '?')})")
    return {"title": title, "first_author": first, "year": year,
            "journal": journal, "notices": notices}


def summarize_datacite(msg):
    a = msg.get("attributes", {})
    titles = a.get("titles") or [{}]
    creators = a.get("creators") or [{}]
    first = creators[0].get("familyName") or creators[0].get("name") or ""
    container = (a.get("container") or {}).get("title") or a.get("publisher") or ""
    if isinstance(container, dict):
        container = container.get("name", "")
    return {"title": titles[0].get("title", ""), "first_author": first,
            "year": a.get("publicationYear"), "journal": container, "notices": []}


def compare(link_text, rec):
    """Return a list of problems comparing 'Author Year' link text with a record."""
    problems = []
    if not link_text:
        return problems
    years = re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", link_text)
    if years and rec["year"] and abs(int(years[0]) - int(rec["year"])) > 1:
        problems.append(f"year in text {years[0]} vs record {rec['year']}")
    words = re.findall(r"[^\W\d_]+", link_text, re.UNICODE)
    cited = words[0].lower() if words else ""
    surname = re.sub(r"[^\w]", "", rec["first_author"].lower())
    if cited and surname and cited not in surname and surname not in cited:
        problems.append(f"first author in text '{words[0]}' vs record '{rec['first_author']}'")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="text or markdown file containing DOIs")
    ap.add_argument("--mailto", default=None, help="your e-mail, sent in the User-Agent (Crossref asks for it)")
    ap.add_argument("--csv", default=None, help="also write the results to this CSV file")
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between requests")
    args = ap.parse_args()

    text = open(args.file, encoding="utf-8").read()
    items = extract(text)
    if not items:
        print("No DOIs found.")
        return 0

    rows, bad = [], 0
    for doi, link_text in items:
        msg, err = fetch(doi, args.mailto)
        registry = "Crossref"
        dc = None
        if msg is None and err == "not found":
            dc, _ = fetch(doi, args.mailto, base=DATACITE)
        if msg is None and dc is not None:
            registry = "DataCite"
            rec = summarize_datacite(dc)
            problems = compare(link_text, rec)
            status = "MISMATCH" if problems else "ok"
        elif msg is None:
            err = "not found at Crossref or DataCite" if err == "not found" else err
            status, rec, problems = "UNRESOLVED", {"title": "", "first_author": "", "year": "", "journal": "", "notices": []}, [err]
        else:
            rec = summarize(msg)
            problems = compare(link_text, rec)
            status = "MISMATCH" if problems else "ok"
            if rec["notices"]:
                problems = problems + ["Crossref lists: " + ", ".join(rec["notices"]) + " (open the notice before citing numbers)"]
                if status == "ok":
                    status = "NOTICE"
        if status != "ok":
            bad += 1
        print(f"[{status}] {doi}" + (f"  ({registry})" if status != "UNRESOLVED" else ""))
        if rec["title"]:
            t = rec["title"].rstrip(".")
            print(f"    {rec['first_author']} ({rec['year']}). {t}. {rec['journal']}")
        if link_text:
            print(f"    cited as: {link_text}")
        for p in problems:
            print(f"    ! {p}")
        rows.append({"doi": doi, "status": status, "cited_as": link_text or "",
                     "first_author": rec["first_author"], "year": rec["year"],
                     "title": rec["title"], "journal": rec["journal"],
                     "problems": "; ".join(problems)})
        time.sleep(args.delay)

    print(f"\n{len(items)} DOIs checked, {bad} need attention.")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.csv}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
