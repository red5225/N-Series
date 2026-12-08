import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from data_tools import ByteTokenizer, next_token_windows

class DataToolsTests(unittest.TestCase):
    def test_unicode_round_trip(self):
        text = "N-Series café 🚀"
        tok = ByteTokenizer()
        self.assertEqual(tok.decode(tok.encode(text)), text)
    def test_vocabulary(self):
        self.assertEqual(ByteTokenizer.vocab_size, 256)
    def test_next_token_windows(self):
        self.assertEqual(list(next_token_windows([1,2,3,4],2)),
                         [([1,2],[2,3]),([2,3],[3,4])])
    def test_invalid_context(self):
        with self.assertRaises(ValueError):
            list(next_token_windows([1,2],0))

if __name__=="__main__":
    unittest.main()
