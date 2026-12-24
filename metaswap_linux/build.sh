#!/bin/bash
# usage: build.sh <folder with MetaSWAP.dll>; needs gcc and x86_64-w64-mingw32-gcc
set -e
here=$(dirname "$(readlink -f "$0")")
x86_64-w64-mingw32-gcc -O2 -Wall -static -o "$1/msw_host.exe" "$here/msw_host.c"
/usr/bin/gcc -O2 -Wall -shared -fPIC -fvisibility=hidden -o "$1/libMetaSWAP.so" "$here/libmetaswap.c" -lutil -lpthread -ldl
