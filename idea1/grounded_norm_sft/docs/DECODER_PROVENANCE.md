# Decoder wheel provenance (Pillow / PyAV)

`scripts/verify_decoder_provenance.py` is a CPU-only, metadata-only check. Given explicit local
wheel files, it verifies that the installed distributions correspond **byte-for-byte** to those
wheels. It uses only the standard library plus the installed packages, never executes or extracts
wheel contents, and never downloads anything.

```bash
python -I scripts/verify_decoder_provenance.py \
  --wheel <pillow-13.0.0-…whl> [--wheel <av-18.1.0-…whl>] --output <receipt.json> [--skip-import-facts]
```

Exit codes: 0 verified, 1 a verification failure (the receipt is still written and lists the
problems), 2 a usage or IO error. Receipts are deterministic JSON with no timestamps, and they are
write-once: an existing file with different content is never overwritten.

## What is checked

1. **The wheel itself:**
   - the file's SHA-256 and size;
   - the PEP 427 filename (name, version and expanded tags) against the wheel's own `METADATA` (Name/Version) and `WHEEL` (Tag lines).
2. **The wheel's `RECORD`:**
   - it parses as three-column CSV;
   - every path is safe (relative, with no `..`, backslash, drive prefix or control characters);
   - it lists every zip member exactly once;
   - only `RECORD`, `RECORD.jws` and `RECORD.p7s` may be unhashed;
   - every member's sha256 (urlsafe base64) and size match its bytes.

   Duplicate members, symlink members and `.data/` scheme directories fail.
3. **The installed files** (via `importlib.metadata`):
   - the distribution has the same normalized name and the exact version;
   - every hash-bearing file from the wheel, including bundled native libraries such as `PIL/.dylibs`, `pillow.libs` and `av.libs`, exists with identical sha256 and size;
   - the installed `RECORD` agrees with the wheel;
   - wheel dist-info files (`METADATA`, `WHEEL`, licenses) are installed byte-identical.

   Files the installer adds itself are allowed: `INSTALLER`, `REQUESTED`, `direct_url.json`,
   `RECORD`, bytecode under `__pycache__`, and console scripts when the wheel declares them in
   `entry_points.txt`. Any other extra installed file fails.
4. **Import facts** (unless `--skip-import-facts`):
   - the imported module file must be the verified installed file;
   - `__version__` must equal the distribution version;
   - the receipt records `PIL.features.version('libjpeg_turbo')` and `av.library_versions`.

**Scope:** this establishes that the supplied wheel files and the installed files correspond. It
does **not** establish publisher authenticity (no signature or attestation check), how a wheel was
obtained, or how the binaries behave.

## Receipts on record (both `status: verified`)

| Environment | Wheel | Wheel SHA-256 | Files verified | Imported versions |
|---|---|---|---|---|
| Linux PSC `.venv` (CPython 3.11.6, linux-x86_64), `provenance/decoder_provenance_linux_v1.json` | `av-18.1.0-cp311-abi3-manylinux_2_28_x86_64.whl` | `8a032e8d…` | 259/259 | av 18.1.0; libavcodec 62.28.102, libavdevice 62.3.102, libavfilter 11.14.102, libavformat 62.12.102, libavutil 60.26.102, libswresample 6.3.102, libswscale 9.5.102 |
| same | `pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `a625df9a…` | 138/138 | Pillow 13.0.0, libjpeg_turbo 3.2.0 |
| local macOS `.venv` (CPython 3.11.6), `private/decoder_provenance_macos_v1.json` | `pillow-13.0.0-cp311-cp311-macosx_11_0_arm64.whl` | `37290fbe…` | 137/137 | Pillow 13.0.0, libjpeg_turbo 3.2.0 |

The full hashes are pinned in `configs/runtime_pins.json` under `decoder_provenance`. The receipt
files' own SHA-256s are left `null` there: the code author ran no commands, so the manager records them.

The Linux receipt's FFmpeg library versions equal the pins in `scripts/egonormia_media.py`
`PINNED_FFMPEG`. The verified Linux packages live in `.venv`, which is the CPU decode environment,
not `.venv-runtime`.

## Not established by any of this

No Ego decode, overlap audit, Seal A or result has run. The macOS environment has no verified PyAV
wheel. The remaining decode pins (ImageHash, numpy, scipy, PyWavelets) are covered by
`scripts/egonormia_media.py` version checks at decode time, not by wheel receipts.
