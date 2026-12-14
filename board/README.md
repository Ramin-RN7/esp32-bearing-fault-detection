Status (14 Dec 2026): Gates 1 to 4 passed on this board: Gate 2 (model parity), Gate 3 (WAV to PCM) and Gate 4 (high-pass, pre-emphasis and notch filters, in pure MicroPython and again with native emlearn modules). Features (Gate 5; only an FFT timing so far), the full run (Gate 6) and real-time operation are not done.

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

## Gate 4, filters (14 Dec 2026)

The board cuts each window as in Gate 3, then runs the high-pass (5th-order Butterworth, 3 biquads), pre-emphasis (0.97) and the zero-phase 50 Hz notch with the 9-sample odd padding, in pure MicroPython float32 (board/gate4_filters.py). For each stage it prints peak, rms, mean and 15 probe samples; board/compare_stage.py compares them with reference/a5/golden/ at the contract tolerances (high-pass 2e-4, pre-emphasis 1e-4, notch 4e-3 of the window peak), and also checks the window's PCM hash.

Result: 45 of 45 windows PASS (all 9 windows of H_10_0, B_11_2, C_19_2, H_13_0, H_2_0). The check compares peak, rms, mean and 15 probe samples per stage, not every sample. Gain was 1.0 on all five recordings. Speed: about 16-18 s per window (see the timing look below); not real-time. No feature, FFT or model-from-board-signal result yet.

### Timing look

One window of 32,000 samples in pure MicroPython (biquad loops on array('f')): high-pass 9.7 s, pre-emphasis 1.8 s, notch (two passes, without the 9-sample padding) 6.5 s, total 18.0 s. Synthetic input, so this is a timing look only and checks no values. ulab is not in this build. This is over the plan's 5 s limit, so decision D1 applies.

With @micropython.native on the filter loop: 16.6 s (high-pass 8.8 s, pre-emphasis 1.8 s, notch x2 5.9 s), about 8% faster.

D1 decision (14 Dec 2026): filters in pure MicroPython, checked on the 5 golden recordings only (about 16-18 s per window, so 45 windows take roughly 13 minutes). Not real-time. ulab was to be reconsidered at the Gate 5 go/no-go (17 Dec); the native emlearn modules (Gate 4b) now cover the same need without reflashing. The ulab firmware found in the lab (MicroPython v1.20, built for M5Stack Core2 with 16 MB flash) was not flashed: it is for a different board and older than the v1.29.0 used for all measurements here.

### Gate 4b, filters with native emlearn modules (14 Dec 2026)

emlearn-micropython provides prebuilt native modules for this firmware (mpy 6.3, xtensawin; installed to /lib with `python -m mpremote mip install https://emlearn.github.io/emlearn-micropython/builds/0.10.0/xtensawin_6.3/<module>.mpy`): emlearn_fft, emlearn_iir, emlearn_arrayutils. ulab is not part of it, and no reflash was needed.

emlearn_iir uses 6 coefficients per section [b0, b1, b2, 1, a1, a2] (scipy sign convention; the negated a gives inf). Test on 32,000 samples (board/gate5_iir_test.py): high-pass in 62 ms (pure MicroPython: 9.7 s), worst difference to the float64 reference 1.0e-5 of the peak (tolerance 2e-4).
The module always starts from zero state. The notch is run as: subtract the first sample, filter from zero, add it back. This equals starting in steady state because the notch has DC gain 1. Pre-emphasis runs as one section [1, -0.97, 0, 1, 0, 0].

Result (board/gate4_filters_iir.py): 45 of 45 windows PASS, the same 5 recordings and the same checker and tolerances as Gate 4. Same limits as Gate 4: checked on peak, rms, mean and 15 probe samples per stage; gain 1.0 on all five recordings.

## Gate 5, first look: one 65,536-point FFT (14 Dec 2026)

Pure MicroPython, iterative radix-2, float32 (array('f')), twiddle tables in RAM, synthetic input (board/gate5_fft_time.py). Four buffers (two 256 KB signal buffers, two 128 KB twiddle tables) allocated without a memory error; free heap 4,181,920 B before.
Timing, one 65,536-point FFT: setup 5.8 s, bit reversal 6.0 s, butterflies 143.4 s, total 149.3 s.
Accuracy check, bin 5 against a direct sum with an integer-reduced angle: FFT -0.20360058 / -0.0062186328, direct -0.20360008 / -0.006217432 (differences 5e-7 and 1.2e-6).
This is a timing and accuracy look only. No Bluestein DFT, STFT, feature or golden comparison has been run. Same FFT with emlearn_fft (native, board/gate5_emlearn_fft.py): one 65,536-point FFT in 3,503.6 ms (pure MicroPython: 149.3 s, about 43 times faster). Bin 5 -0.20360058 / -0.0062186328, identical to the pure-MicroPython result. Only bin 5 was checked, not the whole spectrum, and nothing beyond this single synthetic input.
Not yet run: Bluestein 32,000-point DFT, STFT, autocorrelation, features, any golden comparison. Gate 5 go/no-go: not taken yet.
