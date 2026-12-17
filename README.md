# LoRa SDR GUI

A small Python GUI for sending and receiving text over LoRa-like chirp spread spectrum using SDR hardware.

- **Transmit:** HackRF
- **Receive:** HackRF or RTL-SDR
- **Supported settings:** SF7–SF12, 125/250/500 kHz bandwidth, explicit header
- **Payload size:** 1–255 bytes

This is a standalone experimental PHY implementation, not a LoRaWAN device. It does not implement LoRaWAN networking, encryption, or authentication.

## Requirements

- Python 3
- `numpy` and `scipy`
- Tkinter (usually included with the standard Windows Python installer)
- For transmitting or HackRF reception: `hackrf_transfer`
- For RTL-SDR reception: `rtl_sdr`

Install the Python dependencies from PowerShell:

```powershell
py -m pip install numpy scipy
```

Install the command-line tools supplied for your SDR hardware. On Windows, the app checks `PATH` and several common locations, including folders beside the script, `bin`, PothosSDR and HackRF folders under Program Files, and MSYS2 `mingw64`/`ucrt64` folders. If a tool is installed elsewhere, add its folder to `PATH` and restart the app.

## Run

From the folder containing `lora_gui.py`:

```powershell
py lora_gui.py
```

The GUI uses a dark navy/cyan theme with grouped radio settings, transmit controls, a live status indicator, and an expandable packet log. Resize the window to give the log more room.

To use a custom logo, place a PNG named `logo.png` beside `lora_gui.py`. It will appear in the header and as the window icon. If the file is absent, the app draws a simple LoRa-style placeholder.

The GUI starts with these settings:

| Setting | Default |
| --- | --- |
| RX device | RTL-SDR |
| Frequency | 436.0 MHz |
| Spreading factor | SF7 |
| Bandwidth | 125 kHz |
| TX coding rate | 4/5 |
| RX gain | 30 dB |
| TX gain | 10 (HackRF gain setting) |

Set the receive device and radio parameters to match the transmitter. The frequency field is shared by receive and transmit. The receiver reads the coding rate from the explicit packet header; the coding-rate selector is used for transmission.

The PHY uses an 8-symbol preamble and private sync word `0x12` (commonly represented as `0x1424` in radio configurations). Transmitters must use compatible packet settings and explicit headers.

## Using the GUI

- **Start RX / Stop RX:** start or stop receiving.
- **Send (HackRF):** transmit the text in the entry field using HackRF.
- After transmission finishes, the app automatically starts RX again.
- **Copy RX text:** copy the text from the most recently received packet.
- **Clear log:** clear the on-screen log.

Received packets are logged with CRC status, coding rate, estimated frequency offset, decoded payload bytes in hexadecimal (`RAW`), and decoded text. On CRC failure, the log also shows the received and calculated CRC values. The `RAW` field is the decoded payload, not raw I/Q samples.

The RX waterfall shows a live spectrum beside the packet log and grows or shrinks with the window. The horizontal axis is frequency offset from the configured receive frequency, with a span of twice the selected bandwidth; newer samples appear at the top. Colors indicate relative power per FFT bin, not calibrated RF power. The display pauses when RX stops or while transmitting, and resets when RX starts again.

## Self-test

Run the built-in software loopback test without SDR hardware:

```powershell
py lora_gui.py --selftest
```

It generates and demodulates test packets across SF7–SF12 and two coding-rate/bandwidth combinations. This checks the software path; it does not verify over-the-air compatibility with a particular radio.

## Troubleshooting

- **Command not found:** install the relevant SDR command-line tools, add their folder to `PATH` if it is outside the searched locations, and restart the app.
- **SDR device unavailable:** the app captures receiver errors and shows an `RX WARNING` status and warning dialog if the SDR process exits unexpectedly. Check the message in the log for details; also confirm the device is connected and not being used by another application.
- **No packets or CRC failures:** verify frequency, spreading factor, bandwidth, sync word, explicit-header mode, and CRC settings on both radios. The frequency must match exactly; the GUI default is 436.0 MHz.
- **Unreadable payload:** inspect the `RAW` hex bytes and CRC values in the log to distinguish decoded-byte errors from a text-encoding issue.

Transmit only on frequencies and at power levels permitted in your location. The HackRF TX gain value is a device gain setting, not a calibrated dBm output-power value.
