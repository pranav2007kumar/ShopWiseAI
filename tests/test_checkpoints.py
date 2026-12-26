"""Real tensor tests for complete best-checkpoint restoration."""
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from src.checkpoints import restore_classification_checkpoint


class CheckpointTests(unittest.TestCase):
    def model(self):
        model = torch.nn.Module()
        model.LayerNorm = torch.nn.LayerNorm(4)
        model.classifier = torch.nn.Linear(4, 3)
        return model

    def restore(self, legacy):
        model = self.model()
        expected = {key: value.clone() for key, value in model.state_dict().items()}
        state = {(key.replace("LayerNorm.weight", "LayerNorm.gamma")
                  .replace("LayerNorm.bias", "LayerNorm.beta") if legacy else key): value
                 for key, value in expected.items()}
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(99)
        with tempfile.TemporaryDirectory() as folder:
            save_file(state, str(Path(folder) / "model.safetensors"))
            audit = restore_classification_checkpoint(model, folder)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]), key)
        self.assertTrue(audit["strict_restore"])
        self.assertEqual(len(audit["legacy_keys_renamed"]), 2 if legacy else 0)

    def test_legacy_names_restore_all_original_tensors(self):
        self.restore(True)

    def test_current_names_restore_all_original_tensors(self):
        self.restore(False)

    def test_incomplete_checkpoint_fails_before_changing_any_tensor(self):
        model = self.model()
        original = {key: value.clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            save_file({"classifier.bias": original["classifier.bias"] + 99},
                      str(Path(folder) / "model.safetensors"))
            with self.assertRaisesRegex(RuntimeError, "Checkpoint mismatch"):
                restore_classification_checkpoint(model, folder)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]))

    def test_colliding_legacy_and_current_keys_are_rejected(self):
        model = self.model()
        state = dict(model.state_dict())
        state["LayerNorm.gamma"] = state["LayerNorm.weight"].clone()
        with tempfile.TemporaryDirectory() as folder:
            save_file(state, str(Path(folder) / "model.safetensors"))
            with self.assertRaisesRegex(RuntimeError, "collision"):
                restore_classification_checkpoint(model, folder)

    def test_wrong_tensor_shape_is_rejected_before_loading(self):
        model = self.model()
        state = dict(model.state_dict())
        state["classifier.bias"] = torch.ones(4)
        with tempfile.TemporaryDirectory() as folder:
            save_file(state, str(Path(folder) / "model.safetensors"))
            with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
                restore_classification_checkpoint(model, folder)


if __name__ == "__main__":
    unittest.main()
