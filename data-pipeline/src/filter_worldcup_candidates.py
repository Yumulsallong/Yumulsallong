
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
CONFIG_DIR = BASE_DIR / "config"

VALID_STATUSES = {
    "ELIGIBLE",
    "REVIEW",
    "EXCLUDED",
}

RULE_VERSION = "1.1.0"

# 유물의 원래 형태를 식별하기 어려운 일반적인 파편 명칭
GENERIC_FRAGMENT_PATTERN = re.compile(
    r"^(?:토기|도기|도자기|자기|기와|암키와|수키와|"
    r"칠기|직물|목기|금속|석기|유리|"
    r"철기|골각기|청동기)?"
    r"(?:구연부|아가리|저부|바닥|동체부|동체|몸체)?"
    r"(?:조각|파편|편)$"
)

GENERIC_CHINESE_FRAGMENTS = {
    "土器片",
    "陶器片",
    "磁器片",
    "瓦片",
    "木器片",
    "漆器片",
    "織物片",
    "口緣部片",
    "底部片",
    "胴體部片",
}

# 이름만으로 구체적인 유형을 판단하기 어려운 명칭
GENERIC_NAMES = {
    "석기",
    "石器",
    "토기",
    "土器",
    "목기",
    "木器",
    "철기",
    "鐵器",
    "금속기",
    "골각기",
    "장식품",
    "부속품",
    "목재",
    "자연",
    "기타",
    "기타자료",
    "유물",
    "미상",
    "불명",
    "스티커",
    "청년",
    "靑年",
    "青年",
    "비디오테이프",
    "비디오카세트",
    "녹음테이프",
    "VHS",
}

REVIEW_MATERIALS = {
    "화석",
    "종자",
    "광물",
}

MODERN_ERAS = {
    "광복이후",
    "2000년이후",
}


def clean(value):
    if value is None:
        return ""

    return unicodedata.normalize(
        "NFKC",
        str(value)
    ).strip()


def compact(value):
    return re.sub(r"\s+", "", clean(value))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify_candidate(artifact):
    name = clean(artifact.get("name"))
    normalized_name = clean(
        artifact.get("normalized_name")
    )

    name_key = compact(normalized_name or name)

    era = compact(artifact.get("era"))
    material = clean(artifact.get("material"))
    purpose = clean(artifact.get("purpose"))
    description = clean(
        artifact.get("description")
    )

    # R01. 유효한 유물명 없음
    if not name_key:
        return (
            "EXCLUDED",
            "R01",
            "유효한 유물명 없음",
        )

    # R02. 다른 유물을 촬영한 유리건판
    glass_negative = (
        "유리건판" in name_key
        or (
            material == "유리/보석"
            and purpose == "미디어"
            and (
                "원판번호" in compact(description)
                or "유제면" in description
            )
        )
    )

    if glass_negative:
        return (
            "EXCLUDED",
            "R02",
            "다른 대상을 촬영한 유리건판 기록물",
        )

    # R03. 구체적인 원형을 식별하기 어려운 파편
    generic_fragment = (
        GENERIC_FRAGMENT_PATTERN.fullmatch(name_key)
        is not None
        or name_key in GENERIC_CHINESE_FRAGMENTS
    )

    if generic_fragment and name_key not in {
        "조각", "편", "파편"
    }:
        return (
            "EXCLUDED",
            "R03",
            "원형 식별이 어려운 일반적인 유물 파편",
        )

    # R04. 구체적인 명칭이 있는 파편
    # 문양이나 형태를 식별할 수 있으므로 별도 검토
    # R04. 구체적인 명칭 또는 부위 정보가 있는 파편
    specific_fragment = (
        "조각" in name_key
        or "파편" in name_key
        or re.search(
            r"(?:구연부|구연|저부|동체부|동체|"
            r"몸체|몸통|손잡이|굽|대각|바닥|"
            r"기와|막새|토기|칠기|직물|자기|"
            r"바리|호|발|완|대접|접시)"
            r"편(?:$|[()])",
            name_key
        ) is not None
        or re.search(
            r"片(?:$|[()])",
            name_key
        ) is not None
        or re.search(
            r"(?:토기|도기|도자기|자기|"
            r"기와|목기|칠기)"
            r".*?(?:구연부|저부|동체부|몸통|"
            r"굽|대각|손잡이|바닥)"
            r"(?:$|[()])",
            name_key
        ) is not None
    )

    if specific_fragment:
        return (
            "REVIEW",
            "R04",
            "파편 또는 유물 일부로서 형태 및 문양 확인 필요",
        )

    # R05. 유형을 알기 어려운 명칭
    # 일반 명칭 뒤에 붙은 관리 번호 제거
    base_name = re.sub(
        r"\(?\d+(?:[-./]\d+)*\)?$",
        "",
        name_key,
    ).strip()

    if (
        name_key in GENERIC_NAMES
        or base_name in GENERIC_NAMES
        or name_key.startswith(
            ("불명", "미상", "용도불명")
        )
        or name_key in {
            "조각",
            "편",
            "파편",
        }
    ):
        return (
            "REVIEW",
            "R05",
            "구체적인 유물 유형 또는 명칭 확인 필요",
        )

    # R06. 자연사 자료 및 가공 여부 검토
    if (
        material in REVIEW_MATERIALS
        or "화석" in name_key
        or "표본" in name_key
    ):
        return (
            "REVIEW",
            "R06",
            "자연사 자료 또는 가공 유물 여부 검토 필요",
        )

    # R07. 기타 재질이며 용도 정보가 없는 자료
    if (
        material == "기타"
        and purpose in {"", "기타자료"}
    ):
        return (
            "REVIEW",
            "R07",
            "유물의 구체적인 성격과 용도 확인 필요",
        )

    # R08. 현대 자료 중 정보가 부족한 자료
    # 현대 유물이라는 이유만으로 제외하지 않음
    if (
        era in MODERN_ERAS
        and not purpose
        and description in {
            "",
            "특징",
            "특징:",
        }
    ):
        return (
            "REVIEW",
            "R08",
            "현대 자료의 문화적 성격 확인 필요",
        )

    # R09. 유효한 분석 대상이 아닌 경우
    if not artifact.get(
        "analysis_eligible",
        True
    ):
        return (
            "EXCLUDED",
            "R09",
            "기존 분석 대상 적격성 미충족",
        )

    # R00. 참가 후보 조건 충족
    return (
        "ELIGIBLE",
        "R00",
        "텍스트 기반 초기 참가 적합성 기준 충족",
    )


def load_artifacts(target):
    input_path = (
        PROCESSED_DIR
        / f"artifacts_{target}_processed.jsonl"
    )

    with input_path.open(
        encoding="utf-8"
    ) as file:
        artifacts = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    require(
        len(artifacts) == target,
        "분석 대상 건수 불일치"
    )

    ids = [
        clean(artifact.get("id"))
        for artifact in artifacts
    ]

    require(
        all(ids),
        "누락된 유물 ID 존재"
    )

    require(
        len(set(ids)) == target,
        "중복 유물 ID 존재"
    )

    # 기존 유사도 행렬과 행 순서 검증
    index_path = (
        PROCESSED_DIR
        / f"similarity_{target}"
        / "artifact_index.csv"
    )

    index_df = pd.read_csv(
        index_path,
        dtype=str,
        keep_default_na=False,
    )

    require(
        index_df["artifact_id"].tolist() == ids,
        "유사도 행렬과 유물 ID 순서 불일치"
    )

    require(
        index_df["row_index"].astype(int).tolist()
        == list(range(target)),
        "유사도 행렬 row_index 불일치"
    )

    return artifacts


def load_overrides(target, valid_ids):
    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    override_path = (
        CONFIG_DIR
        / f"worldcup_candidate_overrides_{target}.csv"
    )

    columns = [
        "artifact_id",
        "manual_status",
        "manual_reason",
    ]

    # 기존 수동 검토 결과가 있으면 덮어쓰지 않음
    if not override_path.exists():
        pd.DataFrame(columns=columns).to_csv(
            override_path,
            index=False,
            encoding="utf-8",
        )

    override_df = pd.read_csv(
        override_path,
        dtype=str,
        keep_default_na=False,
    )

    require(
        set(columns).issubset(
            override_df.columns
        ),
        "수동 검토 파일 컬럼 오류"
    )

    overrides = {}

    for _, row in override_df.iterrows():
        artifact_id = clean(
            row["artifact_id"]
        )

        status = clean(
            row["manual_status"]
        ).upper()

        reason = clean(
            row["manual_reason"]
        )

        require(
            artifact_id in valid_ids,
            f"존재하지 않는 ID: {artifact_id}"
        )

        require(
            artifact_id not in overrides,
            f"수동 검토 ID 중복: {artifact_id}"
        )

        require(
            status in VALID_STATUSES,
            f"잘못된 수동 상태: {status}"
        )

        require(
            bool(reason),
            f"수동 검토 근거 누락: {artifact_id}"
        )

        overrides[artifact_id] = (
            status,
            reason
        )

    return overrides


def build_candidate_audit(artifacts, overrides):
    rows = []

    for row_index, artifact in enumerate(
        artifacts
    ):
        artifact_id = clean(
            artifact["id"]
        )

        status, rule_id, reason = (
            classify_candidate(artifact)
        )

        manual_status, manual_reason = (
            overrides.get(
                artifact_id,
                ("", "")
            )
        )

        final_status = (
            manual_status
            if manual_status
            else status
        )

        rows.append({
            "row_index": row_index,
            "artifact_id": artifact_id,
            "name": artifact.get("name", ""),
            "normalized_name": artifact.get(
                "normalized_name", ""
            ),
            "era": artifact.get("era", ""),
            "material": artifact.get(
                "material", ""
            ),
            "purpose": artifact.get(
                "purpose", ""
            ),
            "museum": artifact.get(
                "museum", ""
            ),
            "description": artifact.get(
                "description", ""
            ),
            "auto_status": status,
            "rule_id": rule_id,
            "auto_reason": reason,
            "manual_status": manual_status,
            "manual_reason": manual_reason,
            "final_status": final_status,
            "candidate_eligible": (
                final_status == "ELIGIBLE"
            ),
        })

    return pd.DataFrame(rows)


def validate_candidates(
    df,
    artifacts,
    target,
    max_k
):
    eligible = df[
        df["candidate_eligible"]
    ]

    eligible_names = (
        eligible["normalized_name"]
        .fillna("")
        .str.strip()
    )

    unique_names = int(
        eligible_names[
            eligible_names != ""
        ].nunique()
    )

    validation = {
        "target_count": target,
        "audit_count": len(df),
        "unique_id_count": int(
            df["artifact_id"].nunique()
        ),
        "asset_order_passed": (
            df["artifact_id"].tolist()
            == [
                clean(artifact["id"])
                for artifact in artifacts
            ]
        ),
        "row_order_passed": (
            df["row_index"].tolist()
            == list(range(target))
        ),
        "status_passed": bool(
            df["final_status"].isin(
                VALID_STATUSES
            ).all()
        ),
        "candidate_flag_passed": bool(
            (
                df["candidate_eligible"]
                == (
                    df["final_status"]
                    == "ELIGIBLE"
                )
            ).all()
        ),
        "eligible_count": len(eligible),
        "eligible_unique_name_count": (
            unique_names
        ),
        "max_k": max_k,
        "enough_unique_candidates": (
            unique_names >= max_k
        ),
    }

    validation["passed"] = all([
        validation["audit_count"] == target,
        validation["unique_id_count"] == target,
        validation["asset_order_passed"],
        validation["row_order_passed"],
        validation["status_passed"],
        validation["candidate_flag_passed"],
        validation["enough_unique_candidates"],
    ])

    return validation


def distribution(df, field):
    table = pd.crosstab(
        df[field].fillna("").replace(
            "", "(미상)"
        ),
        df["final_status"],
    )

    table = table.reindex(
        columns=[
            "ELIGIBLE",
            "REVIEW",
            "EXCLUDED",
        ],
        fill_value=0,
    )

    table["total"] = table.sum(axis=1)

    table["eligible_ratio"] = (
        table["ELIGIBLE"]
        / table["total"]
        * 100
    ).round(2)

    return table


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--max-k",
        type=int,
        default=40,
    )

    args = parser.parse_args()

    target = args.target
    max_k = args.max_k

    require(
        target > 0 and max_k > 0,
        "target과 max-k는 양수여야 합니다."
    )

    print("=" * 65)
    print("유물살롱 월드컵 참가 후보 적합성 검증")
    print("=" * 65)

    artifacts = load_artifacts(target)

    overrides = load_overrides(
        target,
        {
            clean(artifact["id"])
            for artifact in artifacts
        },
    )

    df = build_candidate_audit(
        artifacts,
        overrides
    )

    validation = validate_candidates(
        df,
        artifacts,
        target,
        max_k,
    )

    output_dir = (
        PROCESSED_DIR
        / f"worldcup_candidates_{target}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_dir / "candidate_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    review_df = df[
        df["final_status"] == "REVIEW"
    ]

    review_df.to_csv(
        output_dir / "review_required.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"전체 분석 대상: {target:,}건")
    print(f"수동 검토 적용: {len(overrides):,}건")

    print("\n[자동 판정 분포]")

    for status in [
        "ELIGIBLE",
        "REVIEW",
        "EXCLUDED",
    ]:
        count = int(
            (df["auto_status"] == status).sum()
        )

        print(
            f"{status}: "
            f"{count:,}건 "
            f"({count / target * 100:.2f}%)"
        )

    print("\n[최종 판정 분포]")

    status_counts = {}

    for status in [
        "ELIGIBLE",
        "REVIEW",
        "EXCLUDED",
    ]:
        count = int(
            (df["final_status"] == status).sum()
        )

        status_counts[status] = count

        print(
            f"{status}: "
            f"{count:,}건 "
            f"({count / target * 100:.2f}%)"
        )

    print("\n[판정 규칙별 건수]")

    rule_counts = (
        df.groupby(
            ["rule_id", "auto_reason"]
        )
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False
        )
    )

    print(
        rule_counts.to_string(index=False)
    )

    print("\n[재질별 참가 후보 분포]")

    material_distribution = distribution(
        df, "material"
    )

    print(
        material_distribution.to_string()
    )

    print("\n[시대별 참가 후보 분포]")

    era_distribution = distribution(
        df, "era"
    )

    print(
        era_distribution.to_string()
    )

    for status in [
        "ELIGIBLE",
        "REVIEW",
        "EXCLUDED",
    ]:
        print(f"\n[{status} 판정 예시]")

        examples = df[
            df["final_status"] == status
        ][[
            "name",
            "era",
            "material",
            "rule_id",
            "auto_reason",
        ]].head(10)

        print(
            examples.to_string(index=False)
        )

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    summary = {
        "target_count": target,
        "rule_version": RULE_VERSION,
        "image_used": False,
        "target_population_preserved": (
            validation["asset_order_passed"]
            and len(df) == target
        ),
        "auto_status_counts": {
            status: int(
                (
                    df["auto_status"]
                    == status
                ).sum()
            )
            for status in sorted(
                VALID_STATUSES
            )
        },
        "final_status_counts": status_counts,
        "manual_override_count": len(overrides),
        "rule_counts": (
            rule_counts.to_dict(
                orient="records"
            )
        ),
        "material_distribution": (
            material_distribution
            .reset_index()
            .to_dict(orient="records")
        ),
        "era_distribution": (
            era_distribution
            .reset_index()
            .to_dict(orient="records")
        ),
        "validation": validation,
    }

    summary_path = (
        RESULTS_DIR
        / f"worldcup_candidate_summary_{target}.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 65)
    print("월드컵 참가 후보 필터링 결과")
    print("=" * 65)

    print("파일 저장: candidate_audit.csv")
    print("파일 저장: review_required.csv")
    print(f"파일 저장: {summary_path.name}")

    result = (
        "PASS"
        if validation["passed"]
        else "FAIL"
    )

    print(f"최종 검증: {result}")
    print("=" * 65)

    if not validation["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
