"""Packs the Yale Bright Star Catalogue (http://tdc-www.harvard.edu/catalogs/bsc5.dat.gz) for the sky.

    python3 tools/stars.py bsc5.dat assets/stars.bin

Six bytes per star, brightest first: right ascension and declination in 16 bits each, magnitude and B-V in 8 bits.
"""

import struct
import sys

LIMIT = 6.3

stars = []
for line in open(sys.argv[1], encoding="latin1"):
    ra, dec, mag, bv = line[75:83], line[83:90], line[102:107], line[109:114]
    if not ra.strip() or not mag.strip() or float(mag) > LIMIT:
        continue
    hours = int(ra[:2]) + int(ra[2:4]) / 60 + float(ra[4:]) / 3600
    degrees = int(dec[1:3]) + int(dec[3:5]) / 60 + int(dec[5:]) / 3600
    if dec[0] == "-":
        degrees = -degrees
    stars.append((float(mag), hours / 24, degrees / 180 + 0.5, float(bv) if bv.strip() else 0.5))
stars.sort()
with open(sys.argv[2], "wb") as out:
    for mag, ra, dec, bv in stars:
        byte = lambda x: max(0, min(255, round(x)))
        out.write(struct.pack("<HHBB", round(ra * 65535), round(dec * 65535), byte((mag + 2) * 28), byte((bv + 0.5) * 100)))
print(len(stars), "stars")
