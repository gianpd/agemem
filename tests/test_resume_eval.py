"""
Tests for resume_hotpotqa.py log parsing accuracy.

Verifies that:
1. Sample IDs parsed from log match actual dataset sample IDs
2. Sample order/index matches the dataset order
3. j_score values are extracted correctly
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.resume_hotpotqa import parse_eval_log
from evaluation.run_hotpotqa import load_hotpotqa_hf


def test_parsed_sample_ids_match_dataset():
    """
    Take 5 parsed sample IDs from the log and verify they match
    the actual HotpotQA dataset sample IDs at the same positions.
    """
    log_path = Path("evaluation/logs/hotpotqa_20260326_120905.log")

    if not log_path.exists():
        print(f"SKIP: Log file not found: {log_path}")
        return

    # Parse the log
    parse_result = parse_eval_log(log_path)

    # Load the actual dataset
    print("Loading HotpotQA validation dataset...")
    dataset_samples = load_hotpotqa_hf(split="validation", setting="distractor", limit=0)

    # Create a lookup by sample ID
    dataset_by_id = {s.id: s for s in dataset_samples}

    # Create a lookup by position (0-indexed)
    dataset_by_position = {i: s for i, s in enumerate(dataset_samples)}

    print(f"\nParsed {len(parse_result.evaluated)} samples from log")
    print(f"Dataset has {len(dataset_samples)} samples")

    # Test 5 samples: first, last successful, middle, first failed, last parsed
    test_indices = [1, 36, 50, 65, 69]  # 1-indexed from log

    print("\n" + "=" * 70)
    print("VERIFYING PARSED SAMPLE IDs MATCH DATASET")
    print("=" * 70)

    all_match = True

    for idx in test_indices:
        # Find the parsed sample at this index
        parsed = [s for s in parse_result.evaluated if s.index == idx]

        if not parsed:
            print(f"\n[FAIL] No parsed sample found at index {idx}")
            all_match = False
            continue

        parsed = parsed[0]

        # Get the dataset sample at position (idx - 1) since log is 1-indexed
        dataset_sample = dataset_by_position.get(idx - 1)

        if not dataset_sample:
            print(f"\n[FAIL] No dataset sample at position {idx - 1}")
            all_match = False
            continue

        # Compare IDs
        ids_match = parsed.sample_id == dataset_sample.id

        status = "✓ MATCH" if ids_match else "✗ MISMATCH"
        print(f"\nIndex {idx}: {status}")
        print(f"  Parsed ID   : {parsed.sample_id}")
        print(f"  Dataset ID  : {dataset_sample.id}")
        print(f"  J-score     : {parsed.j_score}")
        print(f"  Status      : {parsed.status}")

        if not ids_match:
            all_match = False

    # Additional check: verify all parsed IDs exist in dataset
    print("\n" + "=" * 70)
    print("VERIFYING ALL PARSED IDs EXIST IN DATASET")
    print("=" * 70)

    missing_ids = []
    for sample in parse_result.evaluated:
        if sample.sample_id not in dataset_by_id:
            missing_ids.append(sample.sample_id)

    if missing_ids:
        print(f"[FAIL] {len(missing_ids)} parsed IDs not found in dataset:")
        for mid in missing_ids[:5]:
            print(f"  - {mid}")
        all_match = False
    else:
        print(f"[OK] All {len(parse_result.evaluated)} parsed IDs exist in dataset")

    # Verify j_score extraction for a known value
    print("\n" + "=" * 70)
    print("VERIFYING J-SCORE EXTRACTION")
    print("=" * 70)

    # Sample at index 36 has j_score=0.9 (the only non-1.0 score among ok status)
    sample_36 = [s for s in parse_result.evaluated if s.index == 36][0]
    expected_score = 0.9

    if sample_36.j_score == expected_score:
        print(f"[OK] Sample 36 j_score = {sample_36.j_score} (expected {expected_score})")
    else:
        print(f"[FAIL] Sample 36 j_score = {sample_36.j_score} (expected {expected_score})")
        all_match = False

    print("\n" + "=" * 70)
    if all_match:
        print("ALL TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    print("=" * 70)

    assert all_match, "Parsed sample IDs do not match dataset"


def test_log_parsing_counts():
    """Verify that parsing counts match manual grep counts."""
    log_path = Path("evaluation/logs/hotpotqa_20260326_120905.log")

    if not log_path.exists():
        print(f"SKIP: Log file not found: {log_path}")
        return

    parse_result = parse_eval_log(log_path)

    # Manual counts via grep
    import subprocess

    ok_count = int(subprocess.check_output(
        ["grep", "-c", "status=ok", str(log_path)]
    ).decode().strip())

    fail_count = int(subprocess.check_output(
        ["grep", "-c", "status=parse_failure", str(log_path)]
    ).decode().strip())

    print("\n" + "=" * 70)
    print("VERIFYING PARSED COUNTS MATCH GREP COUNTS")
    print("=" * 70)

    print(f"Successful (ok): parsed={len(parse_result.successful_ids)} grep={ok_count}")
    print(f"Failed:          parsed={len(parse_result.failed_ids)} grep={fail_count}")
    print(f"Total:           parsed={len(parse_result.evaluated)} grep={ok_count + fail_count}")

    assert len(parse_result.successful_ids) == ok_count, \
        f"Successful count mismatch: {len(parse_result.successful_ids)} != {ok_count}"

    assert len(parse_result.failed_ids) == fail_count, \
        f"Failed count mismatch: {len(parse_result.failed_ids)} != {fail_count}"

    assert len(parse_result.evaluated) == ok_count + fail_count, \
        f"Total count mismatch: {len(parse_result.evaluated)} != {ok_count + fail_count}"

    print("[OK] All counts match")


def test_sample_74_not_in_checkpoint():
    """
    Verify that sample 74 (which was in progress when killed)
    is NOT in the evaluated list.
    """
    log_path = Path("evaluation/logs/hotpotqa_20260326_120905.log")

    if not log_path.exists():
        print(f"SKIP: Log file not found: {log_path}")
        return

    parse_result = parse_eval_log(log_path)

    # Sample 74 (5ae37c765542992f92d822d4) was in progress when killed
    # It should NOT be in the evaluated list
    sample_74_id = "5ae37c765542992f92d822d4"

    print("\n" + "=" * 70)
    print("VERIFYING SAMPLE 74 (IN PROGRESS) IS NOT IN CHECKPOINT")
    print("=" * 70)

    in_evaluated = sample_74_id in parse_result.successful_ids or \
                   sample_74_id in parse_result.failed_ids

    print(f"Sample 74 ID: {sample_74_id}")
    print(f"In successful_ids: {sample_74_id in parse_result.successful_ids}")
    print(f"In failed_ids: {sample_74_id in parse_result.failed_ids}")

    assert not in_evaluated, \
        f"Sample 74 should not be in evaluated list (was in progress when killed)"

    print("[OK] Sample 74 correctly excluded from checkpoint")


if __name__ == "__main__":
    print("Running resume evaluation tests...\n")

    test_log_parsing_counts()
    test_parsed_sample_ids_match_dataset()
    test_sample_74_not_in_checkpoint()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)