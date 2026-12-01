import json
from pathlib import Path
import tempfile
import unittest
from envbridge import TARGETS,convert,rewrite


class ConversionTests(unittest.TestCase):
    def test_four_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"demo.ipynb"
            raw=(Path(__file__).resolve().parents[1]/"examples/source.ipynb").read_bytes()
            src.write_bytes(raw)
            for target,(data,work) in TARGETS.items():
                result=convert(src,target,gpu="auto")
                book=json.loads(Path(result["output"]).read_text())
                sources=[c["source"] for c in book["cells"]]
                self.assertIn(data+"/flowers/train.csv",sources[3])
                self.assertIn("%pip install pandas",sources[2])
                self.assertEqual("drive.mount" in sources[1],target=="colab")
                self.assertIn("torch.cuda.is_available()",sources[4])
                self.assertEqual(book["cells"][3]["outputs"],[])
                with self.assertRaises(FileExistsError): convert(src,target)
            self.assertEqual(src.read_bytes(),raw)

    def test_custom_root_and_unicode(self):
        s='é = "/kaggle/input/flowers"'
        converted,_=rewrite(s,"jupyter","/mnt/data",".","keep")
        values={}
        exec(converted,values)
        self.assertEqual(values["é"],"/mnt/data/flowers")

    def test_unsupported_and_strings(self):
        for s in ["%%bash\necho /content/test", "x = f'/content/{name}'", "x = '''example\n!pip install pandas\n'''", "!pip install x && rm example", "from google.colab import files\nfiles.upload()"]:
            self.assertEqual(rewrite(s,"jupyter","./data",".","keep")[0],s)

    def test_local_to_hosted(self):
        s="open('./data/flowers/train.csv')"
        self.assertIn("/kaggle/input/flowers/train.csv",rewrite(s,"kaggle","/kaggle/input","/kaggle/working","keep")[0])
