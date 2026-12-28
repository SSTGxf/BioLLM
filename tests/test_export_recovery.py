import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src import sinclair as ai


class ExportRecovery(unittest.TestCase):
    def test_failure_then_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "Sinclair"
            tok = Mock()
            tok.save.side_effect = lambda path: path.write_text("{}")
            tensor = Mock()

            def write(stream):
                self.assertFalse(target.exists())
                stream.write(b"data")

            tensor.tofile.side_effect = write
            with patch.object(ai, "load", return_value=({}, tok, {"x": tensor})):
                with patch.object(ai.rdna, "put_json", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        ai.export(root, target)
                self.assertEqual(list(root.iterdir()), [])
                ai.export(root, target)
                self.assertEqual(list(root.iterdir()), [target])
                self.assertEqual((target / "weights.f32").read_bytes(), b"data")
                self.assertTrue((target / "sinclair.json").is_file())

    def test_existing_folder_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ai, "load") as load:
            target = Path(tmp) / "existing"
            target.mkdir()
            with self.assertRaises(FileExistsError):
                ai.export(tmp, target)
            load.assert_not_called()
            self.assertEqual(list(target.iterdir()), [])

    def test_destination_created_during_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "concurrent"
            tok = Mock()

            def save(path):
                path.write_text("{}")
                target.mkdir()
                (target / "keep").write_text("original")

            tok.save.side_effect = save
            with patch.object(ai, "load", return_value=({}, tok, {})):
                with self.assertRaises(FileExistsError):
                    ai.export(tmp, target)
            self.assertEqual((target / "keep").read_text(), "original")
            self.assertEqual(list(Path(tmp).iterdir()), [target])
