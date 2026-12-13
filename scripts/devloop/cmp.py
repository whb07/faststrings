#!/usr/bin/env python3
"""cmp.py base.txt new.txt [regex] : side-by-side fast ns + ratio"""
import sys,re
def load(f):
    d={}
    for l in open(f):
        m=re.match(r'^(\S.*?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x \[',l)
        if m: d[m.group(1)]=(float(m.group(2)),float(m.group(3)),float(m.group(4)))
    return d
a,b=load(sys.argv[1]),load(sys.argv[2])
rx=re.compile(sys.argv[3]) if len(sys.argv)>3 else None
for k in b:
    if rx and not rx.search(k): continue
    if k in a:
        ga,fa,ra=a[k]; gb,fb,rb=b[k]
        flag = '' 
        if rb>1.05: flag='LOSS'
        elif rb<0.95: flag='win'
        d = '++' if rb<ra-0.06 else ('--' if rb>ra+0.06 else '')
        print(f"{k:<44} glibc {gb:8.1f} | fast {fa:8.1f} -> {fb:8.1f} | {ra:5.2f} -> {rb:5.2f} {flag:4} {d}")
