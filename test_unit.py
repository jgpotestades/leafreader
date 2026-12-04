import unittest
import numpy as np
from app_pc import preprocess_image, parse_3class_predictions, DEFAULT_CLASSES

class TestLettuceDiagnostic3Class(unittest.TestCase):

    def test_preprocess_image_shape(self):
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        processed = preprocess_image(dummy_frame, target_size=(224, 224))
        self.assertEqual(processed.shape, (1, 224, 224, 3))

    def test_parse_3class_predictions(self):
        # Alphabetical order: Black_Leaf_Spot, Healthy, Leaf_Miner
        mock_probs = [0.82, 0.12, 0.06]
        top_label, top_conf, scores = parse_3class_predictions(mock_probs, DEFAULT_CLASSES)
        self.assertEqual(top_label, "Black_Leaf_Spot")
        self.assertAlmostEqual(top_conf, 82.0)
        self.assertAlmostEqual(scores["Healthy"], 12.0)
        self.assertAlmostEqual(scores["Leaf_Miner"], 6.0)

if __name__ == '__main__':
    unittest.main()