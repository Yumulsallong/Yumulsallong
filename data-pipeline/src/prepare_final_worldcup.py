
import argparse
import json
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

EXPERIMENT_ID = "STRICT_S3_INV"
SELECTED_K = 10


def load_data(target):
    selected_path = (
        RESULTS_DIR
        / f"worldcup_selection_selected_{target}.csv"
    )

    comparison_path = (
        RESULTS_DIR
        / f"worldcup_selection_comparison_{target}.csv"
    )

    audit_path = (
        PROCESSED_DIR
        / f"worldcup_candidates_{target}"
        / "candidate_audit.csv"
    )

    selected = pd.read_csv(
        selected_path,
        dtype={"artifact_id": str},
        keep_default_na=False,
    )

    comparison = pd.read_csv(comparison_path)

    audit = pd.read_csv(
        audit_path,
        dtype={"artifact_id": str},
        keep_default_na=False,
    )

    return selected, comparison, audit


def extract_finalists(selected, audit):
    finalists = selected[
        (selected["experiment_id"] == EXPERIMENT_ID)
        & (selected["selection_order"] <= SELECTED_K)
    ].copy()

    finalists = finalists.sort_values(
        "selection_order"
    ).reset_index(drop=True)

    if selected["selection_order"].dtype.kind not in "iu":
        raise ValueError("선정 순서 자료형 오류")

    if len(finalists) != SELECTED_K:
        raise ValueError("최종 선정 유물 수 불일치")

    if audit["artifact_id"].duplicated().any():
        raise ValueError("검증 데이터의 유물 ID 중복")

    audit_columns = [
        "artifact_id",
        "name",
        "normalized_name",
        "era",
        "material",
        "purpose",
        "museum",
        "description",
        "auto_status",
        "rule_id",
        "auto_reason",
        "manual_status",
        "manual_reason",
        "final_status",
    ]

    result = finalists[[
        "selection_order",
        "artifact_id",
        "experiment_id",
    ]].merge(
        audit[audit_columns],
        on="artifact_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not result["_merge"].eq("both").all():
        raise ValueError("선정 유물과 검증 데이터 불일치")

    result = result.drop(columns="_merge")

    return result


def validate_finalists(finalists, audit, target, performance):
    validation = {
        "audit_count_passed": len(audit) == target,
        "selected_count_passed": (
            len(finalists) == SELECTED_K
        ),
        "unique_id_passed": (
            finalists["artifact_id"].nunique()
            == SELECTED_K
        ),
        "unique_name_passed": (
            finalists["normalized_name"].nunique()
            == SELECTED_K
        ),
        "selection_order_passed": (
            finalists["selection_order"].tolist()
            == list(range(1, SELECTED_K + 1))
        ),
        "name_passed": bool(
            finalists["name"].str.strip().ne("").all()
        ),
        "normalized_name_passed": bool(
            finalists["normalized_name"]
            .str.strip().ne("").all()
        ),
        "eligibility_passed": bool(
            finalists["final_status"].eq("ELIGIBLE").all()
        ),
        "performance_eligibility_passed": (
            int(performance["review_count"]) == 0
            and int(performance["excluded_count"]) == 0
        ),
        "match_count_passed": (
            int(performance["worldcup_match_count"])
            == SELECTED_K - 1
        ),
        "pareto_passed": (
            str(performance["is_pareto_optimal"]).lower()
            == "true"
        ),
    }

    validation["passed"] = bool(
        all(validation.values())
    )

    return validation


def run(target):
    selected, comparison, audit = load_data(target)

    performance_rows = comparison[
        (comparison["experiment_id"] == EXPERIMENT_ID)
        & (comparison["k"] == SELECTED_K)
    ]

    if len(performance_rows) != 1:
        raise ValueError("최종 모델 성능 데이터 불일치")

    performance = performance_rows.iloc[0]

    finalists = extract_finalists(
        selected, audit
    )

    validation = validate_finalists(
        finalists, audit, target, performance
    )

    print("=" * 65)
    print("유물살롱 최종 월드컵 참가 후보 검증")
    print("=" * 65)

    print(f"분석 대상: {target:,}건")
    print(f"선정 모델: {EXPERIMENT_ID}")
    print(f"선정 개수: {SELECTED_K}")
    print(f"필요 선택 횟수: {SELECTED_K - 1}")

    print("\n[선정 성능]")

    metrics = [
        "raw_inverse_coverage",
        "adjusted_inverse_coverage",
        "high_similarity_coverage",
        "pairwise_diversity",
        "gain_recovery_ratio",
        "random_improvement",
    ]

    for metric in metrics:
        print(f"{metric}: {performance[metric]:.6f}")

    print("\n[최종 선정 유물]")

    display_columns = [
        "selection_order",
        "artifact_id",
        "name",
        "era",
        "material",
        "purpose",
        "final_status",
    ]

    print(
        finalists[display_columns].to_string(
            index=False
        )
    )

    print("\n[시대별 분포]")
    print(finalists["era"].value_counts().to_string())

    print("\n[재질별 분포]")
    print(finalists["material"].value_counts().to_string())

    print("\n[용도별 분포]")
    print(finalists["purpose"].value_counts().to_string())

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    if not validation["passed"]:
        raise RuntimeError("최종 참가 후보 검증 실패")

    output_dir = (
        PROCESSED_DIR
        / f"worldcup_candidates_{target}"
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    review_path = (
        output_dir
        / "finalist_review.csv"
    )

    summary_path = (
        RESULTS_DIR
        / f"worldcup_finalist_summary_{target}.json"
    )

    review = finalists.copy()

    review["final_review_status"] = ""
    review["final_review_reason"] = ""

    if review_path.exists():
        existing = pd.read_csv(
            review_path,
            dtype={"artifact_id": str},
            keep_default_na=False,
        )

        if not existing[
            ["artifact_id", "selection_order"]
        ].equals(review[
            ["artifact_id", "selection_order"]
        ]):
            raise ValueError(
                "기존 검토 파일과 선정 결과가 다릅니다."
            )

        for column in [
            "final_review_status",
            "final_review_reason",
        ]:
            if column in existing.columns:
                review[column] = existing[column]

    review.to_csv(
        review_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "target_count": target,
        "experiment_id": EXPERIMENT_ID,
        "selected_k": SELECTED_K,
        "worldcup_match_count": SELECTED_K - 1,
        "decision_method": (
            "Elbow sensitivity and Pareto comparison"
        ),
        "performance": {
            metric: float(performance[metric])
            for metric in metrics
        },
        "selected_artifacts": [
            {
                "selection_order": int(
                    row["selection_order"]
                ),
                "artifact_id": row["artifact_id"],
                "name": row["name"],
            }
            for _, row in finalists.iterrows()
        ],
        "validation": validation,
        "human_review_completed": False,
        "image_validation_completed": False,
    }

    with summary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n[파일 저장]")
    print(review_path.name)
    print(summary_path.name)

    print("\n최종 참가 후보 구조 검증: PASS")
    print("최종 수동 검토: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target", type=int, default=1000
    )

    args = parser.parse_args()

    run(args.target)
