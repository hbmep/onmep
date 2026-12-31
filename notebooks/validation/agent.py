import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.99")
from datetime import datetime

import matplotlib as mpl
os.environ.setdefault("MPLBACKEND", "Agg")
mpl.use("Agg", force=True)

import onmep as one

from default_kw import TrialLSL_kw
from constants import UNIQUE_ID

BUILD_DIR = os.path.expanduser(
    "~/reports/onmep-trial-deployment/onmep/"
    f"{UNIQUE_ID}/{datetime.now().strftime('%Y%m%d')}"
)


def main():
    one.run_agent(
        inlet_name=UNIQUE_ID,
        output_dir=BUILD_DIR,
        config_cls=TrialLSL_kw,
    )
    return


if __name__ == "__main__":
    main()
