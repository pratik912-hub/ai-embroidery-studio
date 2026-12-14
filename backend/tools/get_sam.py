"""Download the MobileSAM ONNX models (Segment Anything, ~44 MB) used by 'AI elements' in AI Digitize.

    python backend/tools/get_sam.py

Source: https://huggingface.co/Acly/MobileSAM (MIT; MobileSAM weights Apache-2.0). Files are checked by SHA-256.
After this the app runs SAM fully offline.
"""
import hashlib
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline import sam  # noqa: E402

os.makedirs(sam.MODEL_DIR, exist_ok=True)
for path, url in sam.URLS.items():
    if os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == sam.SHA256[path]:
        print("ok      ", os.path.basename(path))
        continue
    print("download", url)
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    digest = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
    if digest != sam.SHA256[path]:
        os.remove(tmp)
        sys.exit(f"checksum mismatch for {os.path.basename(path)}: {digest}")
    os.replace(tmp, path)
    print("saved   ", path)
print("SAM ready:", sam.available())
