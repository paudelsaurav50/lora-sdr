import io
import queue
import unittest

import numpy as np

import lora_gui


class WaterfallTests(unittest.TestCase):
    def test_spectrum_finds_tone_and_handles_silence(self):
        samples = np.arange(lora_gui.WATERFALL_BINS * 8)
        tone = np.exp(2j * np.pi * 31 * samples / lora_gui.WATERFALL_BINS)
        spectrum = lora_gui.waterfall_spectrum(tone)
        self.assertEqual(np.argmax(spectrum), lora_gui.WATERFALL_BINS // 2 + 31)
        self.assertAlmostEqual(float(spectrum.max()), 0.0, places=5)
        self.assertTrue(np.isfinite(lora_gui.waterfall_spectrum(np.zeros(256))).all())
        with self.assertRaises(ValueError):
            lora_gui.waterfall_spectrum(np.zeros(255))

    def test_receiver_produces_centered_waterfall_without_blocking(self):
        fs = lora_gui.RATE["hackrf"]
        samples = np.arange(fs // 10)
        tone_hz = 25000
        wave = 0.5 * np.exp(2j * np.pi * (lora_gui.OFFSET + tone_hz) * samples / fs)
        iq = np.empty(2 * len(samples), dtype=np.int8)
        iq[0::2] = np.round(wave.real * 127).astype(np.int8)
        iq[1::2] = np.round(wave.imag * 127).astype(np.int8)

        class Process:
            stdout = io.BytesIO(iq.tobytes() * 2)
            stderr = io.BytesIO()

            def wait(self):
                return 0

            def poll(self):
                return 0

        proc = Process()
        events = queue.Queue()
        waterfall = queue.Queue(maxsize=1)
        lora_gui.receive(proc, "hackrf", 7, 125000, events, waterfall)
        source, spectrum = waterfall.get_nowait()
        self.assertIs(source, proc)
        peak_hz = (np.argmax(spectrum) - lora_gui.WATERFALL_BINS // 2) * 250000 / lora_gui.WATERFALL_BINS
        self.assertLess(abs(peak_hz - tone_hz), 1000)
        self.assertEqual(events.get_nowait()[0], "rx_exit")


if __name__ == "__main__":
    unittest.main()
