import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name):
    p = ROOT / "data" / f"{name}.json"
    if not p.exists():
        pytest.skip(f"data/{name}.json not exported yet")
    return json.loads(p.read_text())


@pytest.fixture
def data():
    return load
