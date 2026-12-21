import unittest

from bpe import Tokenizer


class TokenizerTest(unittest.TestCase):
    def test_round_trip_unseen_and_unicode(self):
        tok = Tokenizer()
        tok.train("low lower lowest " * 10, 290)
        for text in ("", "lowly", "héllo 世界 🚀"):
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_compresses_repeated_text(self):
        tok = Tokenizer()
        tok.train("abababab" * 10, 260)
        self.assertLess(len(tok.encode("abababab")), 8)

    def test_stops_when_nothing_repeats(self):
        tok = Tokenizer()
        tok.train("abc", 500)
        self.assertEqual(tok.merges, {})


if __name__ == "__main__":
    unittest.main()
