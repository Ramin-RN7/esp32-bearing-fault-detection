Status (14 Dec 2026): Gates 1 to 3 passed on this board: Gate 2 (model parity) and Gate 3 (WAV to PCM). Filters, features and real-time operation are not done.

## Board facts (Gate 1, 13 Dec 2026)

Board: Espressif ESP32-DEV KIT C-VE (Conrad article 002383855), module ESP32-WROVER-E (shield text, top line probably N8R8, not fully legible). Chip ESP32-D0WD-V3 (rev v3.1), 40 MHz crystal, CPU 160 MHz.

PHYSICAL (esptool): flash 8 MB. PSRAM size not confirmed from markings.

USABLE (measured, MicroPython v1.29.0 SPIRAM build): heap about 4.17 MB free after boot; 13 x 256 KB blocks plus one 1 MB block allocated OK. Largest single block: 3.8 MiB (3.9 MiB failed).

Firmware: ESP32_GENERIC-SPIRAM-20260824-v1.29.0.bin (MicroPython v1.29.0). The generic (non-SPIRAM) build gave only 154,928 bytes free, so PSRAM needs the SPIRAM build.

File system: about 6 MB (1536 x 4 KB blocks); free: 1533 blocks x 4096 B = 6,279,168 B.

hashlib sha256: works. ulab: not in this build.

Test file on board: H_10_0_mic_16000Hz.wav (320,044 B), copied OK.

## Gate 2, model parity (13 Dec 2026)

Input: the golden features are copied in, so the checker's feature check passes trivially and proves nothing. Computed on the board: standardised values, PCA scores, hidden activations, window probabilities, recording scores and decisions. check_board.py: 5 of 5 golden recordings PASS (274 checks each, worst check 0.029 of its tolerance), decisions match the reference.

Timing, model loaded once, 1,000 calls, ticks_diff: median 6.95 ms, p95 10.7 ms per window (model step only). Model load 71 ms, about 9.9 KB heap. This is not a feature, filter or real-time result.

## Gate 3, WAV to PCM (14 Dec 2026)

The board reads each WAV from its file system, applies the normalisation (gain), cuts the 9 windows (length 32,000, hop 16,000) and prints the SHA-256, sum, min and max of the int16 PCM of every window, plus a hash of the normalised signal. PC side: board/compare_pcm.py compares this output with reference/a5/golden/.

Result: 5 of 5 golden recordings PASS (H_10_0, B_11_2, C_19_2, H_13_0, H_2_0): 9 of 9 windows, the normalised hash and the gain all match. The window hashes cover every sample.

Limits: the gain was 1.0 on all five recordings, so the gain-below-1 (scaling) branch was not exercised. No timing was measured for this gate. PCM only: no filter, feature or real-time result.

## Gate 4, first timing look (14 Dec 2026)

One window of 32,000 samples in pure MicroPython (biquad loops on array('f')): high-pass 9.7 s, pre-emphasis 1.8 s, notch (two passes, without the 9-sample padding) 6.5 s, total 18.0 s. Synthetic input, so this is a timing look only and checks no values. ulab is not in this build. This is over the plan's 5 s limit, so decision D1 applies.

D1 decision: not taken yet.
