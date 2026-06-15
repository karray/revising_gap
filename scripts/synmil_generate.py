"""Generate the synthetic multi-object dataset. See revising_gap/synmil/generate.py.

    python scripts/synmil_generate.py --output data/synmil \
        --train 500000 --val 50000 --test 50000 --seed 0 --workers 16
"""

from revising_gap.synmil.generate import main

if __name__ == "__main__":
    main()
