#!/bin/bash
# fn.sh <asmfile> <symbol substring> [maxlines]
awk -v pat="$2>:" -v max="${3:-400}" 'index($0,pat){p=1;c=0} p&&/^$/{exit} p{print; if(++c>=max) exit}' "$1" | sed -E 's/<faststrings::[a-z_:]*\+(0x[0-9a-f]+)>/<+\1>/; s/^ +//'
