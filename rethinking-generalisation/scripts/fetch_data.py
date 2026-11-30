"""Download CIFAR-10 (Python version) into .cifar/ and check its published MD5.

    python -m scripts.fetch_data
"""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
DEST = Path(__file__).resolve().parent.parent / ".cifar"


def main():
    DEST.mkdir(exist_ok=True)
    if (DEST / "cifar-10-batches-py" / "test_batch").exists():
        print("CIFAR-10 already in .cifar/")
        return
    archive = DEST / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"downloading {URL} (163 MB)")
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"MD5 mismatch: got {digest}, expected {MD5}")
    with tarfile.open(archive) as t:
        t.extractall(DEST, filter="data")
    archive.unlink()
    print("CIFAR-10 ready in .cifar/cifar-10-batches-py")


if __name__ == "__main__":
    main()
