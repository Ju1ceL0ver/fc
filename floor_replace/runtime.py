from __future__ import annotations

import warnings


def install_runtime_warning_filters() -> None:
    warnings.filterwarnings(
        "ignore",
        message="urllib3 v2 only supports OpenSSL 1.1.1+.*",
    )
    warnings.filterwarnings(
        "ignore",
        message="The following named arguments are not valid for `Mask2FormerImageProcessor.__init__`.*",
    )
