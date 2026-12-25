"""Run a matched control using the same training loop as the named GPU pilot."""

import sys

from checks.scale_models import Study
from haru.v4_pilot import parser, run

if __name__ == "__main__":
    result = run(parser().parse_args(sys.argv[2:]), study=Study(sys.argv[1]))
    print(result["product"], result["final_nll"], result["tokens_per_second"])
