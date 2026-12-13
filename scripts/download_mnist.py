#!/usr/bin/env python3
"""Download the MNIST dataset into ./data (about 11 MB compressed).

The four IDX files come from Google's public MNIST mirror and are
decompressed locally, because the C program reads the raw IDX format.
Only the Python standard library is used.

Usage:  python scripts/download_mnist.py [output_dir]
"""

import gzip
import os
import struct
import sys
import urllib.request

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte": (2051, 60000),
    "train-labels-idx1-ubyte": (2049, 60000),
    "t10k-images-idx3-ubyte": (2051, 10000),
    "t10k-labels-idx1-ubyte": (2049, 10000),
}


def verify(path, expected_magic, expected_count):
    with open(path, "rb") as f:
        header = f.read(8)
    if len(header) < 8:
        return False
    magic, count = struct.unpack(">II", header)
    return magic == expected_magic and count == expected_count


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    os.makedirs(out_dir, exist_ok=True)

    for name, (magic, count) in FILES.items():
        dest = os.path.join(out_dir, name)
        if os.path.exists(dest) and verify(dest, magic, count):
            print(f"{name}: already downloaded, OK")
            continue
        url = BASE_URL + name + ".gz"
        print(f"Downloading {url} ...")
        with urllib.request.urlopen(url) as response:
            compressed = response.read()
        data = gzip.decompress(compressed)
        with open(dest, "wb") as f:
            f.write(data)
        if not verify(dest, magic, count):
            print(f"ERROR: {name} failed verification", file=sys.stderr)
            return 1
        print(f"{name}: {len(data) / 1e6:.1f} MB, verified")

    print(f"\nMNIST is ready in '{out_dir}/'. Now train with:")
    print("  make mnist        (or run the mnist executable)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
