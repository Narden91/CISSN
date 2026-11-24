import sys
import os
from pathlib import Path
from uuid import uuid4

import pytest

if __name__ == "__main__":
    # Ensure the project root is in the path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))

    # Unit tests build small synthetic CSV fixtures that will never match the
    # real-dataset integrity fingerprints in cissn/data/registry.py.
    os.environ.setdefault('CISSN_SKIP_DATA_VERIFY', '1')

    sys.exit(pytest.main([
        str(root / "tests"), "-v", "-p", "no:cacheprovider",
        "--basetemp", str(root / "results" / f"_pytest_{uuid4().hex}"),
        *sys.argv[1:],
    ]))
