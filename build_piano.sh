#!/bin/bash
cd "$(dirname "$0")"; set -e; venv/Scripts/python piano_score.py; W=$(cygpath -m "$PWD")
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless --disable-gpu --user-data-dir="$W/work/chrome" --no-pdf-header-footer --print-to-pdf="$W/out/Sitno_horo_piano.pdf" "file:///$W/work/print_piano.html" 2>/dev/null
venv/Scripts/python -c "
import pymupdf; d=pymupdf.open('out/Sitno_horo_piano.pdf'); print('pdf pages',len(d))
for i,p in enumerate(d): p.get_pixmap(dpi=110).save(f'work/pp{i+1}.png')"
