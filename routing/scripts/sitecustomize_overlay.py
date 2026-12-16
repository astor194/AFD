import os
import sys

_overlay_dir = "${OVERLAY_DIR}"
if os.path.isdir(_overlay_dir) and _overlay_dir not in sys.path:
    sys.path.insert(0, _overlay_dir)
if os.environ.get("MOONCAKE_CROSS_VENDOR_SRC"):
    import mooncake_cross_vendor_overlay_v2
    mooncake_cross_vendor_overlay_v2.install_if_enabled(fail_fast=True)
