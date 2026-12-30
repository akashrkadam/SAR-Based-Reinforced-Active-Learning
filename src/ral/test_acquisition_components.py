
import numpy as np
import pandas as pd

from src.ral.oracle import SimulatedAnnotationOracle
from src.ral.batch_selector import (
    select_batch,
    remove_selected_candidates,
)


def main():

    print("=" * 65)
    print("TESTING RAL ACQUISITION COMPONENTS")
    print("=" * 65)

    
    # 1. Initialize oracle
    

    oracle = SimulatedAnnotationOracle()

    assert oracle.total_candidates == 412
    assert oracle.revealed_count == 0

    print("\n[PASS] Oracle initialization")

    
    # 2. Test batch selection
    

    candidates = pd.DataFrame({
        "image_id": [
            "A", "B", "C", "D", "E", "F"
        ],
        "mmsi": [
            "100", "100", "200", "300", "300", "400"
        ],
    })

    scores = np.array([
        0.95, 0.90, 0.85, 0.80, 0.75, 0.70
    ])

    selected = select_batch(
        candidates,
        scores,
        batch_size=4,
    )

    print("\nSelected test batch:")
    print(selected.to_string(index=False))

    assert len(selected) == 4
    assert selected["mmsi"].nunique() == 4

    print("\n[PASS] One image per MMSI constraint")

    
    # 3. Test candidate removal
    

    selected_ids = selected["image_id"].tolist()

    remaining = remove_selected_candidates(
        candidates,
        selected_ids,
    )

    assert len(remaining) == len(candidates) - len(selected)
    assert not set(selected_ids) & set(remaining["image_id"])

    print("[PASS] Candidate removal")

    
    # 4. Test oracle label revelation
    

    agent_metadata = pd.read_csv(
        "outputs/ral/states/candidate_state_metadata.csv",
        dtype={"mmsi": str},
    )

    selected_real_ids = agent_metadata["image_id"].head(3).tolist()

    annotations = oracle.reveal(selected_real_ids)

    assert len(annotations) == 3
    assert set(annotations.columns) == {"image_id", "label"}
    assert oracle.revealed_count == 3

    print("\nRevealed annotations:")
    print(annotations.to_string(index=False))

    print("\n[PASS] Oracle reveals selected labels only")

    
    # 5. Test duplicate annotation rejection
    

    try:
        oracle.reveal(selected_real_ids)
        raise AssertionError(
            "Oracle should reject repeated annotation."
        )

    except ValueError:
        print("[PASS] Duplicate annotation rejected")

    
    # 6. Test invalid IDs
    

    try:
        oracle.reveal(["NOT_AN_AGENT_IMAGE"])
        raise AssertionError(
            "Oracle should reject IDs outside Agent pool."
        )

    except ValueError:
        print("[PASS] Invalid candidate ID rejected")

    print("\n" + "=" * 65)
    print("ALL ACQUISITION COMPONENT TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
