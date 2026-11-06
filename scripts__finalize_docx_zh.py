"""Populate the TOC and export a PDF for review.

Word 2007 COM: the TOC is built explicitly with TablesOfContents.Add on the
placeholder paragraph range, then updated so page numbers are correct. This is
more reliable than relying on Fields.Update() for a hand-written field.
"""
from __future__ import annotations

import sys
from pathlib import Path

DOCX = Path(sys.argv[1] if len(sys.argv) > 1 else "论文手稿_中文优化版.docx").resolve()
PDF = DOCX.with_suffix(".pdf")

import win32com.client as win32

PLACEHOLDER = "[[TOC]]"

word = win32.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(str(DOCX))

    # locate the placeholder paragraph
    target = None
    for para in doc.Paragraphs:
        if PLACEHOLDER in para.Range.Text:
            target = para
            break

    if target is not None:
        rng = target.Range
        # clear the placeholder text, keep the paragraph
        rng.Text = ""
        toc = doc.TablesOfContents.Add(
            Range=rng,
            UseHeadingStyles=True,
            UpperHeadingLevel=1,
            LowerHeadingLevel=2,
            IncludePageNumbers=True,
            RightAlignPageNumbers=True,
            UseHyperlinks=True,
        )
        toc.Update()
        print("toc entries:", toc.Range.Paragraphs.Count)
    else:
        print("placeholder paragraph not found")

    doc.Repaginate()
    pages = doc.ComputeStatistics(2)
    words = doc.ComputeStatistics(0)
    doc.Save()
    doc.SaveAs(str(PDF), FileFormat=17)
    doc.Close(SaveChanges=0)
    print(f"pages={pages} words={words}")
    print("pdf:", PDF)
finally:
    word.Quit()
