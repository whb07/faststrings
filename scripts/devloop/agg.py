#!/usr/bin/env python3
"""agg.py file -> median per case over concatenated runs; writes 'case glibc fast ratio' """
import sys,re,statistics as st
from collections import defaultdict,OrderedDict
d=OrderedDict()
for l in open(sys.argv[1]):
    m=re.match(r'^(\S.*?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x \[',l)
    if m: d.setdefault(m.group(1),[]).append(tuple(float(m.group(i)) for i in (2,3,4)))
import math
tot=0;n=0;w=l_=0
out=open(sys.argv[1]+'.med','w')
for k,v in d.items():
    g=st.median(x[0] for x in v); f=st.median(x[1] for x in v); r=st.median(x[2] for x in v)
    out.write(f"{k:<52} {g:11.1f} {f:11.1f} {r:7.2f}x [\n")
    tot+=math.log(max(r,0.005));n+=1; w+=r<0.95; l_+=r>1.05
print(f"{n} cases: {w} faster, {l_} slower; geomean {math.exp(tot/n):.3f}")
