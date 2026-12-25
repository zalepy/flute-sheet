#!/bin/bash
# decode -> layout -> engrave -> PDF
cd "$(dirname "$0")"; set -e; mkdir -p work out; PY=venv/Scripts/python
$PY decode2.py > work/d.txt; tail -2 work/d.txt | head -1; $PY make_layout.py; $PY verify.py; $PY make_layout.py; $PY engrave.py
W=$(cygpath -m "$PWD"); "/c/Program Files/Google/Chrome/Application/chrome.exe" --headless --disable-gpu --user-data-dir="$W/work/chrome" --no-pdf-header-footer --print-to-pdf="$W/out/Sitno_horo_flute.pdf" "file:///$W/out/print.html" 2>/dev/null
$PY -c "
import fitz; d=fitz.open('out/Sitno_horo_flute.pdf'); print('pdf pages',len(d))
for i,p in enumerate(d): p.get_pixmap(dpi=110).save(f'work/pg{i+1}.png')"
