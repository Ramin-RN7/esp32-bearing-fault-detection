Board: ESP32-D0WD-V3 (rev v3.1), 40 MHz crystal, CPU 160 MHz

PHYSICAL (esptool): flash 8 MB. PSRAM size not confirmed from markings.

USABLE (measured, MicroPython v1.29.0 SPIRAM build): heap about 4.17 MB free after boot; 13 x 256 KB blocks plus one 1 MB block allocated OK.

Filesystem: about 6 MB (1536 x 4 KB blocks).

hashlib sha256: works. ulab: not in this build.

Generic (non-SPIRAM) build gave only 154,928 bytes free, so PSRAM needs the SPIRAM build.

Date: 13 Dec 2026

Firmware: ESP32\_GENERIC-SPIRAM-20260824-v1.29.0.bin (MicroPython v1.29.0)

Free file system: 1533 blocks x 4096 B = 6,279,168 B

Test file on board: H\_10\_0\_mic\_16000Hz.wav (320,044 B), copied OK
Largest single block: 3.8 MiB (3.9 MiB failed)

"Gate 1 board facts":

Module: ESP32-WROVER-E (shield text, top line probably N8R8, not fully legible)

Kit: Espressif ESP32-DEV KIT C-VE, Conrad article 002383855

