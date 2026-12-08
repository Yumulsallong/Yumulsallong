
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

MODEL_ID = "E_B"
RANDOM_SEED = 42
TOLERANCE = 1e-10

WEIGHT_COLUMNS = {
    "U": "uniform_weight",
    "SQRT": "sqrt_inverse_weight",
    "INV": "inverse_weight"
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(target):
    artifact_path = (
        PROCESSED_DIR / f"artifacts_{target}_processed.jsonl"
    )

    with artifact_path.open(encoding="utf-8") as file:
        artifacts = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    artifacts = [
        item for item in artifacts
        if item["analysis_eligible"]
    ]

    similarity_dir = (
        PROCESSED_DIR / f"similarity_{target}"
    )

    similarity = np.load(
        similarity_dir / f"{MODEL_ID}_similarity.npy",
        allow_pickle=False
    ).astype(np.float64)

    index = pd.read_csv(
        similarity_dir / "artifact_index.csv",
        dtype={"artifact_id": str}
    )

    weight_df = pd.read_csv(
        PROCESSED_DIR
        / f"weighted_{target}"
        / "selection_weights.csv",
        dtype={
            "artifact_id": str,
            "normalized_name": str
        },
        keep_default_na=False
    )

    artifact_ids = [item["id"] for item in artifacts]
    names = np.array([
        item["normalized_name"]
        for item in artifacts
    ])

    require(len(artifacts) == target, "Artifact count mismatch")
    require(len(set(artifact_ids)) == target, "Duplicate IDs")
    require(len(index) == target, "Index count mismatch")
    require(len(weight_df) == target, "Weight count mismatch")

    require(
        index["row_index"].tolist() == list(range(target)),
        "Similarity row index mismatch"
    )

    require(
        weight_df["row_index"].tolist() == list(range(target)),
        "Weight row index mismatch"
    )

    require(
        artifact_ids == index["artifact_id"].tolist(),
        "Similarity ID order mismatch"
    )

    require(
        artifact_ids == weight_df["artifact_id"].tolist(),
        "Weight ID order mismatch"
    )

    require(
        names.tolist() == weight_df["normalized_name"].tolist(),
        "Normalized name mismatch"
    )

    require(
        np.all(names != ""),
        "Empty normalized name"
    )

    require(
        similarity.shape == (target, target),
        "Invalid similarity matrix shape"
    )

    require(
        np.isfinite(similarity).all(),
        "NaN or Infinity in similarity matrix"
    )

    require(
        similarity.min() >= -1e-5
        and similarity.max() <= 1.0 + 1e-5,
        "Invalid similarity range"
    )

    require(
        np.allclose(
            similarity, similarity.T,
            atol=1e-5, rtol=0
        ),
        "Similarity matrix is not symmetric"
    )

    require(
        np.allclose(
            np.diag(similarity), 1.0,
            atol=1e-5, rtol=0
        ),
        "Invalid similarity diagonal"
    )

    expected_frequency = pd.Series(names).map(
        pd.Series(names).value_counts()
    ).to_numpy()

    require(
        np.array_equal(
            weight_df["name_frequency"].to_numpy(),
            expected_frequency
        ),
        "Name frequency mismatch"
    )

    weights = {}

    for weight_id, column in WEIGHT_COLUMNS.items():
        values = weight_df[column].to_numpy(dtype=np.float64)

        require(
            np.isfinite(values).all(),
            f"Invalid weights: {weight_id}"
        )

        require(
            np.all(values > 0),
            f"Non-positive weights: {weight_id}"
        )

        require(
            np.isclose(values.sum(), 1.0, atol=1e-8, rtol=0),
            f"Weight sum mismatch: {weight_id}"
        )

        weights[weight_id] = values / values.sum()

    raw_expected = {
        "U": np.ones(target),
        "SQRT": 1.0 / np.sqrt(expected_frequency),
        "INV": 1.0 / expected_frequency
    }

    for weight_id, values in raw_expected.items():
        values = values / values.sum()

        require(
            np.allclose(
                weights[weight_id], values,
                atol=1e-10, rtol=1e-7
            ),
            f"Weight formula mismatch: {weight_id}"
        )

    return artifacts, names, similarity, weights


def build_similarity_experiments(raw):
    indices = np.triu_indices(len(raw), k=1)
    values = raw[indices]

    minimum = float(values.min())
    q75 = float(np.percentile(values, 75))
    q95 = float(np.percentile(values, 95))

    require(minimum < 1.0, "Constant similarity matrix")
    require(q75 < 1.0, "Invalid percentile threshold")

    experiments = {
        "S1": np.clip(raw, 0.0, 1.0),
        "S2": np.clip(
            (raw - minimum) / (1.0 - minimum),
            0.0,
            1.0
        ),
        "S3": np.clip(
            (raw - q75) / (1.0 - q75),
            0.0,
            1.0
        )
    }

    for matrix in experiments.values():
        require(
            np.isfinite(matrix).all(),
            "Invalid transformed similarity"
        )

        np.fill_diagonal(matrix, 1.0)

    thresholds = {
        "minimum": minimum,
        "percentile_75": q75,
        "percentile_95": q95
    }

    return experiments, thresholds


def generate_random_sequences(names, max_k, trials):
    rng = np.random.default_rng(RANDOM_SEED)

    unique_names = np.unique(names)

    groups = [
        np.flatnonzero(names == name)
        for name in unique_names
    ]

    sequences = []

    for _ in range(trials):
        # 고유 유물명 그룹을 균등하게 무작위 선택
        group_indices = rng.choice(
            len(groups), size=max_k, replace=False
        )

        sequence = [
            int(rng.choice(groups[group_index]))
            for group_index in group_indices
        ]

        sequences.append(sequence)

    return sequences


def random_baseline(matrix, weights, sequences, max_k):
    scores = np.zeros((len(sequences), max_k))

    for trial, sequence in enumerate(sequences):
        coverage = np.zeros(len(matrix))

        for step, index in enumerate(sequence):
            coverage = np.maximum(
                coverage, matrix[:, index]
            )

            scores[trial, step] = weights @ coverage

    return {
        "mean": scores.mean(axis=0),
        "p05": np.percentile(scores, 5, axis=0),
        "p95": np.percentile(scores, 95, axis=0)
    }


def pairwise_diversity(raw, selected):
    if len(selected) < 2:
        return np.nan

    submatrix = raw[np.ix_(selected, selected)]

    values = submatrix[
        np.triu_indices(len(selected), k=1)
    ]

    return float(1.0 - values.mean())


def greedy_facility_location(
    matrix,
    raw,
    weights,
    reference_weights,
    names,
    artifacts,
    experiment_id,
    max_k,
    thresholds,
    baseline
):
    n = len(matrix)

    coverage = np.zeros(n)
    raw_coverage = np.zeros(n)
    available = np.ones(n, dtype=bool)

    selected = []
    curves = []
    selection_rows = []

    previous_score = 0.0

    for step in range(1, max_k + 1):
        # 각 후보가 추가로 제공하는 대표성
        improvements = np.maximum(
            matrix - coverage[:, None],
            0.0
        )

        gains = weights @ improvements

        # 이미 선정한 유물명에 해당하는 모든 후보 제외
        gains[~available] = -np.inf

        best_gain = float(gains.max())

        require(
            np.isfinite(best_gain),
            "No eligible candidate remains"
        )

        # 동점일 경우 기존 행렬 인덱스 순으로 결정
        best_index = int(np.flatnonzero(
            gains >= best_gain - TOLERANCE
        )[0])

        selected.append(best_index)

        available[names == names[best_index]] = False

        coverage = np.maximum(
            coverage, matrix[:, best_index]
        )

        raw_coverage = np.maximum(
            raw_coverage, raw[:, best_index]
        )

        score = float(weights @ coverage)
        marginal_gain = score - previous_score

        require(
            marginal_gain >= -1e-9,
            "Objective score decreased"
        )

        require(
            np.isclose(
                marginal_gain, gains[best_index],
                atol=1e-9, rtol=0
            ),
            "Marginal gain calculation mismatch"
        )

        require(
            len(set(names[selected])) == len(selected),
            "Duplicate normalized name selected"
        )

        previous_score = score

        random_mean = float(baseline["mean"][step - 1])

        # 실험 방식과 무관한 공통 기준으로도 대표성 측정
        raw_uniform_coverage = float(raw_coverage.mean())

        raw_inverse_coverage = float(
            reference_weights @ raw_coverage
        )

        high_similarity_coverage = float(
            reference_weights @ (
                raw_coverage >= thresholds["percentile_95"]
            )
        )

        diversity = pairwise_diversity(raw, selected)

        item = artifacts[best_index]

        curves.append({
            "experiment_id": experiment_id,
            "k": step,
            "objective_score": score,
            "marginal_gain": marginal_gain,
            "random_mean": random_mean,
            "random_p05": float(baseline["p05"][step - 1]),
            "random_p95": float(baseline["p95"][step - 1]),
            "random_improvement": score - random_mean,
            "raw_uniform_coverage": raw_uniform_coverage,
            "raw_inverse_coverage": raw_inverse_coverage,
            "high_similarity_coverage": (
                high_similarity_coverage
            ),
            "pairwise_diversity": diversity,
            "selected_id": item["id"],
            "selected_name": item["name"]
        })

        selection_rows.append({
            "experiment_id": experiment_id,
            "selection_order": step,
            "row_index": best_index,
            "artifact_id": item["id"],
            "name": item["name"],
            "normalized_name": item["normalized_name"],
            "era": item["era"],
            "material": item["material"],
            "purpose": item["purpose"],
            "museum": item["museum"],
            "objective_score": score,
            "marginal_gain": marginal_gain
        })

    return curves, selection_rows, selected


def validate_experiment(curves, selected, names, max_k):
    scores = np.array([
        row["objective_score"]
        for row in curves
    ])

    gains = np.array([
        row["marginal_gain"]
        for row in curves
    ])

    checks = {
        "selection_count_passed": len(selected) == max_k,
        "unique_index_passed": len(set(selected)) == max_k,
        "unique_name_passed": (
            len(set(names[selected])) == max_k
        ),
        "score_range_passed": bool(
            np.all(scores >= -1e-9)
            and np.all(scores <= 1.0 + 1e-9)
        ),
        "monotonic_passed": bool(
            np.all(np.diff(scores) >= -1e-9)
        ),
        "diminishing_returns_passed": bool(
            np.all(np.diff(gains) <= 1e-9)
        )
    }

    checks["passed"] = all(checks.values())

    return checks


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument("--max-k", type=int, default=40)
    parser.add_argument("--random-trials", type=int, default=100)

    args = parser.parse_args()

    target = args.target
    max_k = args.max_k
    trials = args.random_trials

    require(target >= 2, "Target must be at least 2")
    require(max_k >= 2, "Max K must be at least 2")
    require(trials >= 1, "Random trials must be positive")

    print("=" * 65)
    print("유물살롱 Facility Location 대표 유물 선정")
    print("=" * 65)

    artifacts, names, raw, weights = load_inputs(target)

    unique_name_count = len(np.unique(names))

    require(
        max_k <= unique_name_count,
        "Max K exceeds unique artifact names"
    )

    experiments, thresholds = (
        build_similarity_experiments(raw)
    )

    sequences = generate_random_sequences(
        names, max_k, trials
    )

    print(f"분석 유물: {target:,}개")
    print(f"고유 유물명: {unique_name_count:,}개")
    print(f"최대 선정 개수: {max_k}")
    print(f"전체 실험: {len(experiments) * len(weights)}개")
    print(f"무작위 비교 실험: {trials}회")
    print(f"Random Seed: {RANDOM_SEED}")
    print("입력 데이터 검증: PASS")

    print("\n[유사도 보정 기준]")

    for key, value in thresholds.items():
        print(f"{key}: {value:.6f}")

    all_curves = []
    all_selected = []
    validations = {}
    selected_sets = {}

    for similarity_id, matrix in experiments.items():
        for weight_id, weight in weights.items():
            experiment_id = f"{similarity_id}_{weight_id}"

            baseline = random_baseline(
                matrix, weight, sequences, max_k
            )

            curves, selections, selected = (
                greedy_facility_location(
                    matrix,
                    raw,
                    weight,
                    weights["INV"],
                    names,
                    artifacts,
                    experiment_id,
                    max_k,
                    thresholds,
                    baseline
                )
            )

            checks = validate_experiment(
                curves, selected, names, max_k
            )

            require(
                checks["passed"],
                f"Experiment validation failed: {experiment_id}"
            )

            validations[experiment_id] = checks
            selected_sets[experiment_id] = selected

            all_curves.extend(curves)
            all_selected.extend(selections)

            print(f"\n[{experiment_id}]")

            frame = pd.DataFrame(curves)

            preview_k = sorted({
                k for k in [1, 4, 8, 10, 16, 24, 32, max_k]
                if k <= max_k
            })

            print(frame.loc[
                frame["k"].isin(preview_k),
                [
                    "k",
                    "objective_score",
                    "marginal_gain",
                    "random_mean",
                    "raw_inverse_coverage",
                    "pairwise_diversity",
                    "selected_name"
                ]
            ].round(6).to_string(index=False))

            print("검증 결과: PASS")

    # 원본과 Min-Max 보정 결과 비교
    linear_comparison = {}

    for weight_id in weights:
        first = selected_sets[f"S1_{weight_id}"]
        second = selected_sets[f"S2_{weight_id}"]

        linear_comparison[weight_id] = {
            "same_selection_order": first == second,
            "same_selected_set": set(first) == set(second),
            "overlap_count": len(
                set(first).intersection(second)
            )
        }

    curve_df = pd.DataFrame(all_curves)
    selected_df = pd.DataFrame(all_selected)

    expected_rows = len(experiments) * len(weights) * max_k

    require(
        len(curve_df) == expected_rows,
        "Curve output count mismatch"
    )

    require(
        len(selected_df) == expected_rows,
        "Selection output count mismatch"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    curve_path = (
        RESULTS_DIR / f"facility_location_curves_{target}.csv"
    )

    selected_path = (
        RESULTS_DIR / f"facility_location_selected_{target}.csv"
    )

    summary_path = (
        RESULTS_DIR / f"facility_location_summary_{target}.json"
    )

    curve_df.to_csv(
        curve_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f"
    )

    selected_df.to_csv(
        selected_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f"
    )

    report = {
        "target_count": target,
        "unique_name_count": unique_name_count,
        "model_id": MODEL_ID,
        "max_k": max_k,
        "random_trials": trials,
        "random_seed": RANDOM_SEED,
        "random_sampling": "uniform_unique_name_groups",
        "experiment_count": len(validations),
        "candidate_policy": "one_per_normalized_name",
        "thresholds": thresholds,
        "linear_scaling_comparison": linear_comparison,
        "experiment_validations": validations,
        "expected_output_rows": expected_rows,
        "curve_count": len(curve_df),
        "selection_count": len(selected_df),
        "overall_passed": True
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            report, file,
            ensure_ascii=False,
            indent=2
        )

    print("\n[S1과 S2 선정 결과 비교]")

    for weight_id, comparison in linear_comparison.items():
        print(f"{weight_id}: {comparison}")

    print("\n" + "=" * 65)
    print("Facility Location 실험 결과")
    print("=" * 65)

    print(f"전체 실험: {len(validations)}")
    print(
        f"성공: {sum(v['passed'] for v in validations.values())}"
    )
    print(f"대표성 평가 데이터: {len(curve_df)}건")
    print(f"대표 유물 선정 데이터: {len(selected_df)}건")

    print(f"\n파일 저장 완료: {curve_path.name}")
    print(f"파일 저장 완료: {selected_path.name}")
    print(f"파일 저장 완료: {summary_path.name}")
    print("최종 Facility Location 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
