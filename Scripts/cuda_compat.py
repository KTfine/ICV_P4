"""Match CUDA 12 math declarations to glibc 2.41 in a private toolkit only."""
from pathlib import Path
import argparse
import os
import platform
import re
import shutil


def prepare(toolkit, cache):
    system, version = platform.libc_ver()
    if system != 'glibc' or tuple(map(int, version.split('.')[:2])) < (2, 41):
        return
    toolkit, cache = Path(toolkit).resolve(), Path(cache).resolve()
    header = toolkit / 'include/crt/math_functions.h'
    source = header.read_text()
    pattern = r'(^extern[^\n]*\b(?:sinpi|sinpif|cospi|cospif)\([^;\n]*\))\s*;'
    corrected, count = re.subn(pattern, r'\1 noexcept (true);', source, flags=re.MULTILINE)
    if not count:
        return
    if count != 4:
        raise ValueError('Unexpected CUDA math header; inspect before applying compatibility changes.')
    if not toolkit.is_relative_to(cache):
        raise ValueError('Use a private CUDA toolkit under CV_PROJECT_CACHE on glibc 2.41+. The installer never patches a system/shared toolkit.')
    backup = header.with_suffix('.h.original')
    if not backup.exists():
        shutil.copy2(header, backup)
    header.write_text(corrected)
    print('Applied the glibc 2.41 declaration fix to the private CUDA toolkit.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('toolkit')
    parser.add_argument('--cache', default=os.environ.get('CV_PROJECT_CACHE', str(Path.home()/'.cache/cv-project4')))
    args = parser.parse_args()
    prepare(args.toolkit, args.cache)
