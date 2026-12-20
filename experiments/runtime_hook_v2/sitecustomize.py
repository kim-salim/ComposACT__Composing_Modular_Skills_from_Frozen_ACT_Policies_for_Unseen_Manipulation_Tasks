"""Final explicit startup hook for the external transition profiler."""

import os

if (
    os.environ.get("A0509_COST_INSTRUMENTATION") == "1"
    and os.environ.get("MULTI_STAGE_PLAN")
):
    from composact_cost.runtime_instrumentation_safe_v2 import install

    install()
