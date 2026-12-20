"""Stream one file to a named Android phone, publishing only verified bytes."""
import hashlib
import os
import re
from pathlib import Path
from shlex import quote
import subprocess
import sys
import time

ROUNDS = 3


def expected_digest(source):
    # The manifest pins the final bytes; avoid an extra full host read.
    expected = os.environ.get('EXPECTED_SHA256')
    if expected is not None:
        if not re.fullmatch('[0-9a-fA-F]{64}', expected):
            sys.exit('Invalid EXPECTED_SHA256')
        return expected.lower()
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def send(primary, serial, source, directory, name, digest):
    adb = ['adb', '-s', serial, 'shell', '-T']
    part = f'.qwen-{digest}.part'
    if name.endswith('.part'):
        sys.exit('Input name collides with the staging-file pattern')
    setup = 'set -e\n'
    if serial != primary:
        # A Wi-Fi IP can be reassigned. Check on each connection before writing.
        setup += f'[ "$(getprop ro.serialno)" = {quote(primary)} ] || exit 43\n'
    setup += f'''
mkdir -p {quote(directory)}
cd {quote(directory)}
part={part}
[ ! -L {quote('./' + name)} ] || {{ echo 'Refusing symlink' >&2; exit 1; }}
[ ! -d {quote('./' + name)} ] || {{ echo 'Destination is a directory' >&2; exit 1; }}
if [ -e "$part" ] || [ -L "$part" ]; then
    [ -f "$part" ] && [ ! -L "$part" ] || {{ echo 'Invalid staging file' >&2; exit 1; }}
    [ "$(stat -c %h "$part")" = 1 ] || {{ echo 'Linked staging file' >&2; exit 1; }}
fi
[ -e "$part" ] || (set -C; : > "$part")
[ "$(stat -c %h "$part")" = 1 ] || {{ echo 'Invalid staging file' >&2; exit 1; }}
'''
    probe = setup + 'exec 3>>"$part"\nstat -c %s "$part"'
    offset = subprocess.check_output(adb + [probe], stdin=subprocess.DEVNULL, timeout=30).strip()
    if not offset.isdigit():
        sys.exit('Invalid remote offset')
    source.seek(int(offset))
    size = os.fstat(source.fileno()).st_size
    # Compare byte counts as strings: Android shell arithmetic may be 32-bit.
    upload = setup + f'''
[ "$(stat -c %s "$part")" = {int(offset)} ] || exit 1
exec 3>>"$part"
cat >> "$part"
[ "$(stat -c %s "$part")" = {size} ] || exit 1
sum=$(sha256sum "$part")
if [ "${{sum%% *}}" != {digest} ]; then
    echo 'checksum mismatch' >&2
    rm -f "$part"
    exit 42
fi
mv -f "$part" {quote('./' + name)}
echo "${{sum%% *}}"
'''
    ack = subprocess.check_output(adb + [upload], stdin=source, timeout=7200)
    if ack.strip() != digest.encode():
        sys.exit('Missing verification acknowledgement')


def transfer(path, directory):
    primary = os.environ.get('ADB_SERIAL') or os.environ.get('SERIAL', '')
    if not re.fullmatch(r'\S{1,256}', primary):
        sys.exit('Set ADB_SERIAL, SERIAL, or a valid device serial')
    wifi = os.environ.get('WIFI_SERIAL', '')
    if wifi and not re.fullmatch(r'\S{1,256}', wifi):
        sys.exit('Invalid WIFI_SERIAL')
    targets = [primary, wifi] if wifi and wifi != primary else [primary]
    with path.open('rb') as source:
        digest = expected_digest(source)
        for attempt in range(ROUNDS):
            if attempt:
                time.sleep(1)
            for serial in targets:
                try:
                    send(primary, serial, source, directory, path.name, digest)
                except subprocess.CalledProcessError as error:
                    if error.returncode == 42:
                        sys.exit(f'Checksum mismatch: {path.name}')
                    if error.returncode == 43:
                        sys.exit(f'Refusing Wi-Fi target {serial}: wrong phone')
                    print(f'{serial}: adb exited {error.returncode}', file=sys.stderr)
                except subprocess.TimeoutExpired:
                    print(f'{serial}: adb timed out', file=sys.stderr)
                else:
                    print(f'OK {path.name} verified')
                    return
    sys.exit(f'Failed to transfer {path.name}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: push_chunked.sh LOCAL_FILE REMOTE_DIR')
    try:
        transfer(Path(sys.argv[1]), sys.argv[2])
    except OSError as error:
        sys.exit(str(error))
