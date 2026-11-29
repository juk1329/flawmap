"""One whole take as it was recorded, to check it: TAKE=<name> python compose.py --edl edl_check --out <file>."""
import os
SEGMENTS = [{"take": os.environ.get("TAKE", "ipad"), "a": 0.0, "b": "end"}]
