
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RANDOM_SEED = 42
TOLERANCE = 1e-10

EXPERIMENTS = [
    ("S1_INV", "S1", "INV"),
    ("S3_SQRT", "S3", "SQRT"),
    ("S3_INV", "S3", "INV"),
]

REPORT_KS = [8, 10, 16, 24, 32, 40]


def require(condition, message):
    if not condition:
        raise ValueError(message)


# 1. 기존 분석 데이터 로드 및 검증
def load_inputs(target):
    candidate_dir = (
        PROCESSED_DIR / f"worldcup_candidates_{target}"
    )

    similarity_dir = (
        PROCESSED_DIR / f"similarity_{target}"
    )

    weighted_dir = (
        PROCESSED_DIR / f"weighted_{target}"
    )

    audit = pd.read_csv(
        candidate_dir / "candidate_audit.csv",
        dtype=str,
        keep_default_na=False,
    )

    index_df = pd.read_csv(
        similarity_dir / "artifact_index.csv",
        dtype=str,
        keep_default_na=False,
    )

    weight_df = pd.read_csv(
        weighted_dir / "selection_weights.csv",
        dtype=str,
        keep_default_na=False,
    )

    raw = np.load(
        similarity_dir / "E_B_similarity.npy",
        allow_pickle=False,
    ).astype(np.float64)

    require(len(audit) == target, "후보 건수 불일치")
    require(len(index_df) == target, "인덱스 건수 불일치")
    require(len(weight_df) == target, "가중치 건수 불일치")

    ids = audit["artifact_id"].tolist()

    require(len(set(ids)) == target, "ID 중복")
    require(
        all(ids),
        "빈 ID 존재",
    )

    require(
        index_df["artifact_id"].tolist() == ids,
        "유사도 인덱스 불일치",
    )

    require(
        weight_df["artifact_id"].tolist() == ids,
        "가중치 인덱스 불일치",
    )

    for df in [audit, index_df, weight_df]:
        require(
            df["row_index"].astype(int).tolist()
            == list(range(target)),
            "행 순서 불일치",
        )

    require(
        raw.shape == (target, target),
        "유사도 행렬 크기 불일치",
    )

    require(np.isfinite(raw).all(), "유사도 비정상 값")
    require(np.allclose(raw, raw.T), "유사도 비대칭")

    require(
        np.allclose(np.diag(raw), 1.0, atol=1e-5),
        "대각 원소 오류",
    )

    require(
        raw.min() >= -1.00001
        and raw.max() <= 1.00001,
        "유사도 범위 오류",
    )

    names = audit["normalized_name"].to_numpy()

    require(
        all(str(name).strip() for name in names),
        "정규화 유물명 누락",
    )

    require(
        weight_df["normalized_name"].tolist()
        == names.tolist(),
        "가중치 유물명 불일치",
    )

    statuses = audit["final_status"].to_numpy()

    require(
        set(statuses).issubset({
            "ELIGIBLE", "REVIEW", "EXCLUDED"
        }),
        "유효하지 않은 판정 상태",
    )

    weights = {
        "U": weight_df[
            "uniform_weight"
        ].astype(float).to_numpy(),

        "SQRT": weight_df[
            "sqrt_inverse_weight"
        ].astype(float).to_numpy(),

        "INV": weight_df[
            "inverse_weight"
        ].astype(float).to_numpy(),
    }

    for key, values in weights.items():
        require(
            np.isfinite(values).all(),
            f"{key} 가중치 비정상 값",
        )

        require(
            (values > 0).all(),
            f"{key} 가중치 범위 오류",
        )

        require(
            np.isclose(values.sum(), 1),
            f"{key} 가중치 합계 오류",
        )

    return audit, np.clip(raw, -1, 1), names, statuses, weights


# 2. 유사도 실험 구성
def build_similarity_matrices(raw):
    upper = raw[np.triu_indices(len(raw), k=1)]

    q75 = float(np.quantile(upper, 0.75))
    q95 = float(np.quantile(upper, 0.95))

    require(q75 < 1.0, "유사도 보정 기준 오류")

    s1 = np.clip(raw, 0, 1)

    s3 = np.clip(
        (raw - q75) / (1 - q75),
        0,
        1,
    )

    return {
        "S1": s1,
        "S3": s3,
    }, q75, q95


# 3. 참가 후보 집합 생성
def build_candidate_pools(statuses):
    return {
        "BASELINE": np.ones(len(statuses), dtype=bool),
        "STRICT": statuses == "ELIGIBLE",
        "RELAXED": statuses != "EXCLUDED",
    }


# 4. 무작위 비교 실험용 후보 순서 생성
def generate_random_sequences(
    names,
    candidate_mask,
    max_k,
    trials,
):
    rng = np.random.default_rng(RANDOM_SEED)

    groups = {}

    for index in np.flatnonzero(candidate_mask):
        groups.setdefault(
            names[index], []
        ).append(index)

    group_names = sorted(groups)

    require(
        len(group_names) >= max_k,
        "고유 후보 유물명 부족",
    )

    sequences = []

    for _ in range(trials):
        sampled_names = rng.choice(
            group_names,
            size=max_k,
            replace=False,
        )

        selected = [
            int(rng.choice(groups[name]))
            for name in sampled_names
        ]

        sequences.append(selected)

    return sequences


# 5. 무작위 선정 성능 계산
def calculate_random_baseline(matrix, weights, sequences):
    trial_scores = []

    for sequence in sequences:
        coverage = np.zeros(matrix.shape[0])
        scores = []

        for selected in sequence:
            coverage = np.maximum(
                coverage,
                matrix[:, selected],
            )

            scores.append(
                float(weights @ coverage)
            )

        trial_scores.append(scores)

    scores = np.array(trial_scores)

    return {
        "mean": scores.mean(axis=0),
        "p05": np.quantile(scores, 0.05, axis=0),
        "p95": np.quantile(scores, 0.95, axis=0),
    }


# 6. 후보 제약 조건을 적용한 Facility Location
def select_representatives(
    matrix,
    raw,
    adjusted,
    audit,
    names,
    statuses,
    candidate_mask,
    weights,
    reference_weights,
    pool_id,
    model_id,
    max_k,
    q95,
    random_result,
):
    available = candidate_mask.copy()

    coverage = np.zeros(len(raw))
    raw_coverage = np.full(len(raw), -1.0)
    adjusted_coverage = np.zeros(len(raw))

    selected = []
    curve_rows = []
    selection_rows = []

    previous_score = 0.0

    for k in range(1, max_k + 1):
        # 가능한 후보에 대해서만 한계효용 계산
        candidates = np.flatnonzero(available)

        require(
            len(candidates) > 0,
            "참가 가능 후보 소진",
        )

        gains = weights @ np.maximum(
            matrix[:, candidates] - coverage[:, None],
            0,
        )

        maximum_gain = gains.max()

        # 동점인 경우 기존 행 순서 우선
        local_index = np.flatnonzero(
            gains >= maximum_gain - TOLERANCE
        )[0]

        best = int(candidates[local_index])

        selected.append(best)

        coverage = np.maximum(
            coverage,
            matrix[:, best],
        )

        raw_coverage = np.maximum(
            raw_coverage,
            raw[:, best],
        )

        adjusted_coverage = np.maximum(
            adjusted_coverage,
            adjusted[:, best],
        )

        # 동일한 유물명은 중복 선정하지 않음
        available[names == names[best]] = False

        objective_score = float(weights @ coverage)

        marginal_gain = (
            objective_score - previous_score
        )

        previous_score = objective_score

        raw_inverse_coverage = float(
            reference_weights @ raw_coverage
        )

        adjusted_inverse_coverage = float(
            reference_weights @ adjusted_coverage
        )

        high_similarity_coverage = float(
            reference_weights @ (raw_coverage >= q95)
        )

        if k >= 2:
            selected_matrix = raw[
                np.ix_(selected, selected)
            ]

            pairwise = selected_matrix[
                np.triu_indices(k, k=1)
            ]

            pairwise_diversity = float(
                1.0 - pairwise.mean()
            )
        else:
            pairwise_diversity = None

        selected_statuses = statuses[selected]

        review_count = int(
            (selected_statuses == "REVIEW").sum()
        )

        excluded_count = int(
            (selected_statuses == "EXCLUDED").sum()
        )

        random_mean = float(
            random_result["mean"][k - 1]
        )

        row = audit.iloc[best]

        experiment_id = f"{pool_id}_{model_id}"

        curve_rows.append({
            "experiment_id": experiment_id,
            "pool_id": pool_id,
            "model_id": model_id,
            "k": k,
            "objective_score": objective_score,
            "marginal_gain": marginal_gain,
            "raw_inverse_coverage": raw_inverse_coverage,
            "adjusted_inverse_coverage": (
                adjusted_inverse_coverage
            ),
            "high_similarity_coverage": (
                high_similarity_coverage
            ),
            "pairwise_diversity": pairwise_diversity,
            "review_count": review_count,
            "excluded_count": excluded_count,
            "random_mean": random_mean,
            "random_p05": float(
                random_result["p05"][k - 1]
            ),
            "random_p95": float(
                random_result["p95"][k - 1]
            ),
            "random_improvement": (
                objective_score - random_mean
            ),
            "selected_id": row["artifact_id"],
            "selected_name": row["name"],
        })

        selection_rows.append({
            "experiment_id": experiment_id,
            "pool_id": pool_id,
            "model_id": model_id,
            "selection_order": k,
            "row_index": best,
            "artifact_id": row["artifact_id"],
            "name": row["name"],
            "normalized_name": row["normalized_name"],
            "era": row["era"],
            "material": row["material"],
            "purpose": row["purpose"],
            "museum": row["museum"],
            "candidate_status": row["final_status"],
            "rule_id": row["rule_id"],
            "auto_reason": row["auto_reason"],
            "objective_score": objective_score,
            "marginal_gain": marginal_gain,
        })

    return curve_rows, selection_rows, selected


# 7. 실험 결과 검증
def validate_experiment(
    curves,
    selected,
    names,
    candidate_mask,
    max_k,
):
    objective = np.array([
        row["objective_score"]
        for row in curves
    ])

    gains = np.array([
        row["marginal_gain"]
        for row in curves
    ])

    validation = {
        "count_passed": len(selected) == max_k,
        "unique_id_passed": len(set(selected)) == max_k,
        "unique_name_passed": (
            len(set(names[selected])) == max_k
        ),
        "candidate_constraint_passed": bool(
            candidate_mask[selected].all()
        ),
        "finite_passed": bool(
            np.isfinite(objective).all()
            and np.isfinite(gains).all()
        ),
        "range_passed": bool(
            (objective >= -1e-8).all()
            and (objective <= 1 + 1e-8).all()
        ),
        "monotonic_passed": bool(
            (np.diff(objective) >= -1e-8).all()
        ),
        "diminishing_returns_passed": bool(
            (np.diff(gains) <= 1e-8).all()
        ),
    }

    validation["passed"] = all(validation.values())

    return validation


# 8. 실행
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target", type=int, default=1000
    )

    parser.add_argument(
        "--max-k", type=int, default=40
    )

    parser.add_argument(
        "--random-trials", type=int, default=100
    )

    args = parser.parse_args()

    require(args.target >= 2, "target은 2 이상")
    require(args.max_k >= 1, "max-k는 양수")
    require(args.random_trials >= 1, "random-trials는 양수")

    target = args.target
    max_k = args.max_k

    print("=" * 65)
    print("유물살롱 월드컵 참가 후보 대표 유물 재선정")
    print("=" * 65)

    audit, raw, names, statuses, weights = load_inputs(
        target
    )

    matrices, q75, q95 = build_similarity_matrices(raw)
    pools = build_candidate_pools(statuses)

    require(
        np.all(pools["STRICT"] <= pools["RELAXED"]),
        "후보 집합 포함 관계 오류",
    )

    print(f"전체 분석 대상: {target:,}건")
    print(f"유사도 행렬 크기: {raw.shape}")
    print(f"유사도 Q75: {q75:.6f}")
    print(f"유사도 Q95: {q95:.6f}")
    print(f"최대 선정 개수: {max_k}")
    print(f"무작위 실험 횟수: {args.random_trials}")

    all_curves = []
    all_selections = []
    validations = []
    pool_summary = {}

    for pool_id, candidate_mask in pools.items():
        candidate_count = int(candidate_mask.sum())

        unique_name_count = len(
            set(names[candidate_mask])
        )

        require(
            unique_name_count >= max_k,
            f"{pool_id}: 고유 후보 유물명 부족",
        )

        pool_summary[pool_id] = {
            "candidate_count": candidate_count,
            "unique_name_count": unique_name_count,
        }

        print("\n" + "-" * 65)
        print(f"[{pool_id}]")
        print(f"참가 후보: {candidate_count:,}건")
        print(f"고유 유물명: {unique_name_count:,}개")

        sequences = generate_random_sequences(
            names,
            candidate_mask,
            max_k,
            args.random_trials,
        )

        for model_id, matrix_id, weight_id in EXPERIMENTS:
            matrix = matrices[matrix_id]

            experiment_weights = weights[weight_id]

            random_result = calculate_random_baseline(
                matrix,
                experiment_weights,
                sequences,
            )

            curves, selections, selected = (
                select_representatives(
                    matrix=matrix,
                    raw=raw,
                    adjusted=matrices["S3"],
                    audit=audit,
                    names=names,
                    statuses=statuses,
                    candidate_mask=candidate_mask,
                    weights=experiment_weights,
                    reference_weights=weights["INV"],
                    pool_id=pool_id,
                    model_id=model_id,
                    max_k=max_k,
                    q95=q95,
                    random_result=random_result,
                )
            )

            validation = validate_experiment(
                curves,
                selected,
                names,
                candidate_mask,
                max_k,
            )

            validation["experiment_id"] = (
                f"{pool_id}_{model_id}"
            )

            validations.append(validation)
            all_curves.extend(curves)
            all_selections.extend(selections)

            print(f"\n[{pool_id}_{model_id}]")

            print(
                f"검증: "
                f"{'PASS' if validation['passed'] else 'FAIL'}"
            )

            print("상위 10개 선정 유물")

            for item in selections[:10]:
                print(
                    f"{item['selection_order']:2d}. "
                    f"{item['name']} "
                    f"[{item['candidate_status']}]"
                )

    curves_df = pd.DataFrame(all_curves)
    selected_df = pd.DataFrame(all_selections)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    curves_path = (
        RESULTS_DIR
        / f"worldcup_selection_curves_{target}.csv"
    )

    selected_path = (
        RESULTS_DIR
        / f"worldcup_selection_selected_{target}.csv"
    )

    summary_path = (
        RESULTS_DIR
        / f"worldcup_selection_summary_{target}.json"
    )

    curves_df.to_csv(
        curves_path, index=False, encoding="utf-8-sig"
    )

    selected_df.to_csv(
        selected_path, index=False, encoding="utf-8-sig"
    )

    expected_count = len(pools) * len(EXPERIMENTS) * max_k

    overall_passed = all([
        len(curves_df) == expected_count,
        len(selected_df) == expected_count,
        all(item["passed"] for item in validations),
    ])

    report = curves_df[
        curves_df["k"].isin(REPORT_KS)
    ][[
        "experiment_id",
        "k",
        "objective_score",
        "marginal_gain",
        "raw_inverse_coverage",
        "adjusted_inverse_coverage",
        "high_similarity_coverage",
        "pairwise_diversity",
        "review_count",
        "excluded_count",
        "random_improvement",
    ]]

    print("\n" + "=" * 65)
    print("선정 개수별 실험 결과")
    print("=" * 65)

    print(report.round(6).to_string(index=False))

    # RELAXED에서 선정된 검토 대상 중복 제거
    review_selected = selected_df[
        (selected_df["pool_id"] == "RELAXED")
        & (selected_df["candidate_status"] == "REVIEW")
    ].sort_values("selection_order")

    review_selected = review_selected.drop_duplicates(
        subset=["artifact_id"]
    )

    print("\n[우선 검토 대상]")
    print(f"고유 유물 수: {len(review_selected)}건")

    print(
        review_selected[[
            "artifact_id",
            "name",
            "material",
            "selection_order",
            "rule_id",
            "auto_reason",
        ]].to_string(index=False)
    )

    summary = {
        "target_count": target,
        "max_k": max_k,
        "random_seed": RANDOM_SEED,
        "random_trials": args.random_trials,
        "model_id": "E_B",
        "image_used": False,
        "target_population_preserved": True,
        "q75": q75,
        "q95": q95,
        "candidate_pools": pool_summary,
        "experiment_count": len(validations),
        "expected_result_count": expected_count,
        "curve_count": len(curves_df),
        "selection_count": len(selected_df),
        "priority_review_count": len(review_selected),
        "priority_review_ids": (
            review_selected["artifact_id"].tolist()
        ),
        "validations": validations,
        "overall_passed": overall_passed,
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 65)
    print("월드컵 참가 후보 재선정 결과")
    print("=" * 65)

    print(f"전체 실험: {len(validations)}개")

    print(
        f"성공: "
        f"{sum(item['passed'] for item in validations)}개"
    )

    print(
        f"실패: "
        f"{sum(not item['passed'] for item in validations)}개"
    )

    print(f"선정 결과: {len(selected_df)}건")
    print(f"저장 파일: {curves_path.name}")
    print(f"저장 파일: {selected_path.name}")
    print(f"저장 파일: {summary_path.name}")

    print(
        f"최종 검증: "
        f"{'PASS' if overall_passed else 'FAIL'}"
    )

    print("=" * 65)

    if not overall_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()