import io
from unittest import TestCase
from unittest.mock import patch
from PIL import Image
from fastapi import HTTPException
from server_scan import analyze

class ResearchScanTests(TestCase):
    @patch("server_scan.matches_reference", return_value=True)
    def test_reject_invalid_or_uniform(self, _match):
        for size in (64,300,1281):
            out=io.BytesIO()
            Image.new("RGB",(size,size),"gray").save(out,"JPEG")
            for data in (b"bad",out.getvalue()):
                with self.assertRaises(HTTPException) as err:
                    analyze(data)
                self.assertEqual(err.exception.status_code,422)

    @patch("server_scan.matches_reference", return_value=True)
    def test_preprocessing(self, _match):
        out=io.BytesIO()
        Image.linear_gradient('L').convert('RGB').save(out,"JPEG")
        with patch('server_scan.infer', return_value=[.125]*8) as fn:
            self.assertEqual(analyze(out.getvalue()),[.125]*8)
            self.assertEqual(fn.call_args.args[0].shape,(1,3,224,224))

    def test_reference_only(self):
        import numpy as np
        from server_scan import signature
        image = Image.linear_gradient("L").convert("RGB")
        ref = np.frombuffer(signature(image), dtype=np.uint8).reshape(1,67)
        with patch("server_scan.references", return_value=ref), patch("server_scan.infer") as model:
            for angle in [90,180,270]:
                out = io.BytesIO()
                image.rotate(angle).save(out, "JPEG")
                with self.assertRaises(HTTPException) as err:
                    analyze(out.getvalue())
                self.assertEqual(err.exception.status_code,422)
                self.assertEqual(err.exception.headers["X-Scan-Status"], "no-reference-match")
            model.assert_not_called()
            out = io.BytesIO()
            image.save(out, "JPEG", quality=94)
            analyze(out.getvalue())
            model.assert_called_once()
