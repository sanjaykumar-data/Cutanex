import io
from unittest import TestCase
from unittest.mock import patch
from PIL import Image
from fastapi import HTTPException
from server_scan import analyze

class ResearchScanTests(TestCase):
    def test_reject_invalid_or_uniform(self):
        for size in (64,300,1281):
            out=io.BytesIO()
            Image.new("RGB",(size,size),"gray").save(out,"JPEG")
            for data in (b"bad",out.getvalue()):
                with self.assertRaises(HTTPException) as err:
                    analyze(data)
                self.assertEqual(err.exception.status_code,422)

    def test_preprocessing(self):
        out=io.BytesIO()
        Image.linear_gradient('L').convert('RGB').save(out,"JPEG")
        with patch('server_scan.infer', return_value=[.125]*8) as fn:
            self.assertEqual(analyze(out.getvalue()),[.125]*8)
            self.assertEqual(fn.call_args.args[0].shape,(1,3,224,224))
