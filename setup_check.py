"""Check the exact local dependency lock before the Windows launcher starts."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version as installed_version
from pathlib import Path
import re
import subprocess
import sys


def _pip_check():
    return subprocess.run([sys.executable, '-m', 'pip', 'check']).returncode == 0


def check(requirements, marker, version=installed_version, pip_check=_pip_check):
    """Return 0 for a valid environment, 1 when dependency repair is needed."""
    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
        raise ValueError('Setup receipt must be an ordinary file.')
    data = requirements.read_bytes()
    pins = []
    for line in data.decode('utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        match = re.fullmatch(r'([A-Za-z0-9][A-Za-z0-9_.-]*)==([A-Za-z0-9][A-Za-z0-9.+!_-]*)', line)
        if not match:
            raise ValueError('Requirements must contain exact version pins.')
        pins.append(match.groups())
    if not pins:
        raise ValueError('Requirements must contain exact version pins.')

    mismatches = []
    for name, expected in pins:
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            mismatches.append(f'{name}: expected {expected}, found {actual}')
    if mismatches or not pip_check():
        marker.unlink(missing_ok=True)
        for message in mismatches:
            print(message)
        return 1

    # A receipt, not an authority: installed versions are checked on every run.
    receipt = ('sha256:' + sha256(data).hexdigest() + chr(10)).encode('ascii')
    if not marker.is_file() or marker.read_bytes() != receipt:
        marker.write_bytes(receipt)
    return 0


def main():
    root = Path(__file__).resolve().parent
    marker = root / '.venv' / 'privacy-setup-complete'
    if (sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32
            or Path(sys.prefix).resolve() != (root / '.venv').resolve()):
        print('Expected the project 64-bit Python 3.11 virtual environment.', file=sys.stderr)
        return 2
    try:
        return check(root / 'requirements.txt', marker)
    except (OSError, ValueError) as exc:
        print(f'Setup validation failed: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
