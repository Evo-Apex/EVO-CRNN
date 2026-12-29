from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
class ModelTests(unittest.TestCase):
    def test_charset_roundtrip(self) -> None:
        from model.charset import CHARSET, NUM_CLASSES, decode_text, encode_text

        self.assertEqual(CHARSET, "0123456789+-?")
        self.assertEqual(NUM_CLASSES, 14)
        text = "-48+?10"
        self.assertEqual(decode_text(encode_text(text)), text)

    def test_crnn_output_shape(self) -> None:
        from model.charset import NUM_CLASSES
        from model.crnn import CRNN

        model = CRNN(num_classes=NUM_CLASSES).eval()
        self.assertEqual(model.in_channels, 2)
        self.assertEqual(model.channels, (24, 56, 96, 80, 80))
        self.assertEqual(model.rnn_hidden, 64)
        with torch.no_grad():
            logits = model(torch.randn(2, 2, 32, 96))
        self.assertEqual(tuple(logits.shape), (24, 2, 14))


if __name__ == "__main__":
    unittest.main()
