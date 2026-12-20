import unittest
from research_demo import demo_result, load_model, model_status

class ResearchDemoTests(unittest.TestCase):
    def test_metadata_disables_patient_prediction(self):
        status = model_status()
        self.assertTrue(status["demo_ready"])
        self.assertFalse(status["patient_predictions_enabled"])
        self.assertFalse(status["image_model_ready"])
        self.assertFalse(status["metrics"]["clinical_validation"])
        self.assertEqual(status["metrics"]["overlapping_feature_patterns"], 0)
    def test_all_fictional_cases(self):
        model = load_model()
        for case in model["examples"]:
            result = demo_result(case["case_id"])
            self.assertTrue(result["synthetic"])
            self.assertTrue(result["not_clinical"])
            self.assertIn(result["predicted_class"], model["classes"])
            self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=3)
    def test_no_arbitrary_patient_input(self):
        for invalid in (0, 999, -1):
            with self.assertRaises(ValueError):
                demo_result(invalid)

if __name__ == "__main__":
    unittest.main()
