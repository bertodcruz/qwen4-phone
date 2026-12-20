# Maintainer runtime provisioning

`phone/prepare_runtime.py` builds the Android runtime for a local model pack. It is a maintainer tool;
it does not download anything and is not used by `phone/push.sh` or the phone playbook.

## Requirements

- Linux host with `make` and Python 3 (standard library only).
- An Android NDK containing
  `toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang` (for example NDK r30).
- A maintainer Python environment with `gguf==0.19.0` (`python3 -m pip install gguf==0.19.0`).
  Only this tool needs `gguf`; the phone runtime does not.
- `PACK_DIR/vocab-qwen4.gguf` matching the entry for `vocab-qwen4.gguf` in `pack/manifest.json`
  (SHA-256 `cbd095fac98a2b8fb3e2783a84ddcab122ad81bf474d1837ed016ee0f9173588`).
  The check uses the manifest in this checkout; the GGUF file is not copied into `runtime/`.

## Run

```sh
python3 phone/prepare_runtime.py PACK_DIR --ndk /path/to/android-ndk-r30
# or, using the default:
ANDROID_NDK_HOME=/path/to/android-ndk-r30 python3 phone/prepare_runtime.py PACK_DIR
```

The command produces `PACK_DIR/runtime/` only on success:

| File | Purpose |
| --- | --- |
| `nord-r13` | `make -B -C engine/nord nord-android NDK=...` engine binary |
| `nordchat` | statically linked `aarch64-linux-android29-clang -O2 -static` chat server |
| `vocab.txt` | `tokenizer.ggml.tokens`, one token per line |
| `merges.txt` | `tokenizer.ggml.merges`, one merge per line |
| `vocab.json.gz` | gzip JSON `{"t": [...], "m": [...], "special": [...]}` for the web UI |
| `SHA256SUMS` | GNU `sha256sum` format (`<hex>  <name>`) for exactly the five files above |

Verify the result with:

```sh
(cd PACK_DIR/runtime && sha256sum -c SHA256SUMS)
```

`special` lists every token whose `tokenizer.ggml.token_type` is not `NORMAL` (control and unused
entries included), matching the ids `tok.js` expects.

## Safeguards and assumptions

- An existing `PACK_DIR/runtime` is never overwritten or replaced; move it aside first.
- Tokenization and compilation happen in a temporary `.runtime-*` directory under `PACK_DIR`. The
  final `runtime` directory appears only by an atomic rename after all outputs and checks succeed;
  failures clean up the staging directory.
- The build runs in a staged copy of `engine/nord`, `engine/nvqb`, `engine/gpuoff`, and the OpenCL
  headers under `engine/gpu/third_party/OpenCL-Headers`. `engine/nord/nord-android` is never written
  into the tracked tree, and the NDK path is passed through a staging symlink to keep it safe in
  the Makefile recipe.
- Both binaries are checked as 64-bit little-endian AArch64 ELF files. `nordchat` must have no
  `PT_INTERP` program header (static). `nord-r13` must contain the `--serve` marker in its first
  MiB; the engine itself is the normal Android PIE built by the Makefile.
- The NDK prebuilt host layout `linux-x86_64` is assumed, matching the existing Makefile and chat
  build instructions.
- `vocab.txt`, `merges.txt`, and `vocab.json.gz` are derived from GGUF metadata keys
  `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, and `tokenizer.ggml.token_type`. Both text files
  are UTF-8 with an LF after every entry (including the last), as counted by `engine/chat/nordchat.c`.

## Tests

Offline (standard library, skips real builds):

```sh
python3 -B -m unittest discover -s tests
python3 -B docs/cards/build.py --check
```

Real build integration tests need the `gguf` environment, the verified GGUF, and the NDK:

```sh
NORD_RUNTIME_VOCAB=/path/to/vocab-qwen4.gguf \
ANDROID_NDK_HOME=/path/to/android-ndk-r30 \
/path/to/venv/bin/python -B -m unittest discover -s tests -v
```

They expect a few minutes for the builds and verify the published files, checksums, ELF headers,
static link, `--serve` marker, and tokenizer contents. Use a throwaway pack directory for manual
runs; do not leave `runtime/` build artifacts in the tracked tree.
