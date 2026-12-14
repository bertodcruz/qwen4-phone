#!/bin/bash
# dump visible texts/descs with bounds
adb ${SERIAL:+-s $SERIAL} shell 'uiautomator dump /data/local/tmp/ui.xml >/dev/null 2>&1; cat /data/local/tmp/ui.xml' | python3 -c "
import sys,re
x=sys.stdin.read()
for m in re.finditer(r'<node [^>]*>',x):
  n=m.group(0); t=re.search(r' text=\"([^\"]*)\"',n).group(1); d=re.search(r'content-desc=\"([^\"]*)\"',n).group(1); b=re.search(r'bounds=\"([^\"]*)\"',n).group(1)
  c='C' if 'clickable=\"true\"' in n else ' '
  if t or d: print(c,repr(t[:60]),repr(d[:60]),b)
"
