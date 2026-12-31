import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path

import onmep as one

from constants import UNIQUE_ID

TOML_PATH = Path(__file__).resolve().parent / "test.toml"


def main():
    one.run_simulator(
        inlet_name=UNIQUE_ID,
        toml_path=TOML_PATH,
    )
    return


if __name__ == "__main__":
    main()
