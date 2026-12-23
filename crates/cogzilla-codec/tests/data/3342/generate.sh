#!/bin/sh
# Regenerate with libjpeg-turbo 3.2.0. The 53x37 files are lossless transcodes
# of ../2995/53x37.jpg, so ../2995/standalone.rgb is their djpeg output too.
set -eu
cd "$(dirname "$0")"
scans=$(mktemp)
trap 'rm -f "$scans"' EXIT

printf 'P6\n1 3\n255\n\377\0\0\377\0\0\0\0\377' |
    cjpeg -quality 90 -sample 2x2 >1x3.jpg

echo '0; 1; 2;' >"$scans"
{ printf 'P6\n1 9\n255\n'; head -c 27 /dev/zero | tr '\0' '\377'; } |
    cjpeg -sample 2x2 -scans "$scans" >1x9-scans.jpg

transcode() {
    echo "$1" >"$scans"
    jpegtran -optimize -restart 2B -scans "$scans" ../2995/53x37.jpg >"$2"
    djpeg "$2" | tail -c 5883 | cmp - ../2995/standalone.rgb
}
transcode '0; 1; 2;' 53x37-y-cb-cr.jpg
transcode '0 1; 2;' 53x37-ycb-cr.jpg
transcode '1 2; 0;' 53x37-cbcr-y.jpg
