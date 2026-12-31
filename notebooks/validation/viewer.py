import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import onmep as one

from constants import UNIQUE_ID


def main():
    one.run_viewer(inlet_name=UNIQUE_ID)
    return


if __name__ == "__main__":
    main()
