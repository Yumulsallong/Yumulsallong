import argparse
import csv
import hashlib
import json
import re

from collections import Counter, defaultdict
from pathlib import Path


# 1. 경로 및 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data/processed/v2"

INPUT_RESULT_DIR = BASE_DIR / "results/v2/preprocessing"

RESULT_DIR = BASE_DIR / "results/v2/candidates"

OVERRIDE_PATH = (
    BASE_DIR / "config/v2/worldcup_candidate_overrides_500.csv"
)

TARGET = 500
K = 8

STATUSES = (
    "ELIGIBLE",
    "REVIEW",
    "EXCLUDED"
)


# 2. 일반적인 파편 명칭

GENERIC_FRAGMENTS = {
    "토기편",
    "토기조각",
    "토기구연부편",
    "토기저부편",
    "토기동체편",
    "토기몸통편",
    "토기몸통조각",
    "토기파편",
    "구연부편",
    "저부편",
    "동체편",
    "기와편",
    "기와조각",
    "암키와편",
    "암키와조각",
    "수키와편",
    "수키와조각",
    "평와편",
    "와편",
    "平瓦片",
    "瓦片",
    "土器片",
    "土器底部片",
    "土器口緣部片",
    "백자편",
    "청자편",
    "도자기편",
    "도자기조각",
    "白磁片",
    "靑磁片",
    "陶磁器片",
    "칠기조각",
    "직물조각"
}


# 3. 구체적인 유형 확인이 필요한 명칭

GENERIC_NAMES = {
    "불명",
    "미상",
    "기타",
    "자료",
    "유물",
    "유물일부",
    "석기",
    "토기",
    "철기",
    "목재",
    "금속",
    "나무",
    "돌",
    "장식품",
    "부속품",
    "부속구",
    "도구",
    "개",
    "편",
    "조각",
    "파편"
}


# 4. 파편이라도 추가 검토할 근거

REFERENCE_EVIDENCE = (
    "문양",
    "무늬",
    "명문",
    "文樣",
    "銘文",
    "상감",
    "채색",
    "복원",
    "접합",
    "인물"
)


# 5. 공통 함수

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def text(value):

    return value.strip() if isinstance(value, str) else ""


# 6. 자동 참가 적합성 판별

def classify(row):

    name = text(row.get("normalized_name"))

    compact = re.sub(
        r"\s+", "", name
    ).casefold()

    description = text(
        row.get("description_for_analysis")
    )

    material = text(row.get("material"))
    purpose = text(row.get("purpose"))

    era = re.sub(
        r"\s+", "", text(row.get("era"))
    )

    # R01. 유물명 또는 분석 정보 부족

    if not name or not row.get("analysis_eligible"):

        return (
            "REVIEW",
            "R01",
            "유물명 또는 분석 정보 확인 필요"
        )

    # R02. 유리건판 기록물

    glass_media = (
        material == "유리/보석"
        and purpose == "미디어"
    )

    plate_evidence = (
        "원판번호" in description
        or (
            "유제면" in description
            and "유리면" in description
        )
    )

    if glass_media and plate_evidence:

        return (
            "EXCLUDED",
            "R02",
            "다른 대상을 기록한 유리건판으로 판단"
        )

    # R03, R04. 일반 유물 파편

    if compact in GENERIC_FRAGMENTS:

        if any(
            token in description or token in name
            for token in REFERENCE_EVIDENCE
        ):

            return (
                "REVIEW",
                "R04",
                "일반 파편이나 문양 또는 복원 여부 확인 필요"
            )

        return (
            "EXCLUDED",
            "R03",
            "구체적인 형태 식별이 어려운 일반 유물 파편"
        )

    # R04. 구체적인 종류가 명시된 파편

    if re.search(
        r"(?:파편|조각|편|片)(?=$|[()（）])",
        compact
    ):

        return (
            "REVIEW",
            "R04",
            "파편 또는 일부 유물의 형태 및 식별 가능성 검토"
        )

    # R05. 불명확한 유물명

    if (
        compact in GENERIC_NAMES
        or compact.startswith(("불명", "미상"))
    ):

        return (
            "REVIEW",
            "R05",
            "구체적인 유물 유형 또는 명칭 확인 필요"
        )

    # R06. 자연사 자료

    if (
        material in {"종자", "화석", "광물"}
        or any(
            token in compact
            for token in (
                "화석",
                "표본",
                "박제",
                "노린재",
                "먼지벌레"
            )
        )
    ):

        return (
            "REVIEW",
            "R06",
            "자연사 자료 또는 가공 유물 여부 확인 필요"
        )

    # R07. 기타 재질

    if material == "기타":

        return (
            "REVIEW",
            "R07",
            "기타 재질 자료의 유물 성격 확인 필요"
        )

    # R08. 미디어 및 일부 현대 기록물

    if (
        purpose == "미디어"
        or "유리건판" in compact
        or (
            era in {"광복이후", "2000년이후"}
            and any(
                token in compact
                for token in (
                    "광고",
                    "cf",
                    "vhs",
                    "카세트",
                    "비디오",
                    "레코드",
                    "dvd",
                    "전단",
                    "팸플릿"
                )
            )
        )
    ):

        return (
            "REVIEW",
            "R08",
            "기록물 또는 현대 자료의 문화적 성격 확인 필요"
        )

    # R09. 설명상 형태 또는 용도 불명확

    if any(
        token in description
        for token in (
            "원형 식별 불가",
            "형태 파악 불가",
            "용도 불명",
            "형태 불명"
        )
    ):

        return (
            "REVIEW",
            "R09",
            "설명상 유물의 형태 또는 용도 확인 필요"
        )

    # R00. 초기 참가 적합성 충족

    return (
        "ELIGIBLE",
        "R00",
        "텍스트 기준 초기 참가 적합성 충족"
    )


# 7. CSV 저장

def save_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# 8. 수동 판정 파일 생성 및 불러오기

def load_overrides(path, run_id, rows, classes):

    # 기존 수동 검토 결과가 있으면 덮어쓰지 않음

    if not path.exists():

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        template = [
            {
                "run_id": run_id,
                "artifact_id": row["id"],
                "name": row["name"],
                "era": row["era"],
                "material": row["material"],
                "purpose": row["purpose"],
                "auto_rule": classes[row["id"]][1],
                "decision": "",
                "reason": ""
            }
            for row in rows
            if classes[row["id"]][0] == "REVIEW"
        ]

        save_csv(
            path,
            template,
            [
                "run_id",
                "artifact_id",
                "name",
                "era",
                "material",
                "purpose",
                "auto_rule",
                "decision",
                "reason"
            ]
        )

    seen = set()
    overrides = {}

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            artifact_id = text(
                row.get("artifact_id")
            )

            decision = text(
                row.get("decision")
            ).upper()

            reason = text(
                row.get("reason")
            )

            if (
                row.get("run_id") != run_id
                or artifact_id not in classes
                or artifact_id in seen
            ):

                raise ValueError(
                    "수동 검토 파일의 실행 ID, "
                    "유물 ID 또는 중복 오류"
                )

            seen.add(artifact_id)

            if not decision and not reason:

                continue

            if decision not in STATUSES or not reason:

                raise ValueError(
                    f"수동 판정 또는 사유 누락: {artifact_id}"
                )

            overrides[artifact_id] = (
                decision,
                reason
            )

    return overrides


# 9. 분류별 판정 분포 계산

def distribution(audit, field):

    groups = defaultdict(Counter)

    for row in audit:

        name = row[field] or "(미상)"

        groups[name][row["final_status"]] += 1

    return [
        {
            "name": name,
            **{
                status: counts[status]
                for status in STATUSES
            },
            "total": sum(counts.values())
        }
        for name, counts in sorted(groups.items())
    ]


# 10. 메인 실행

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DIR
    )

    parser.add_argument(
        "--input-result-dir",
        type=Path,
        default=INPUT_RESULT_DIR
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_DIR
    )

    parser.add_argument(
        "--overrides",
        type=Path,
        default=OVERRIDE_PATH
    )

    args = parser.parse_args()

    # 전처리 검증 결과 불러오기

    source = read_json(
        args.input_result_dir
        / "preprocessing_summary_500.json"
    )

    run_id = source["run_id"]

    if (
        not source["validation"]["passed"]
        or not run_id.isalnum()
    ):

        raise ValueError("전처리 검증 실패")

    run_dir = args.processed_dir / run_id

    input_path = (
        run_dir / "artifacts_500_processed.jsonl"
    )

    # 원본 데이터 변경 여부 확인

    if sha256(input_path) != source["output_sha256"]:

        raise ValueError(
            "검증 이후 전처리 데이터 변경"
        )

    rows = [
        json.loads(line)
        for line in input_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    # 입력 데이터 검증

    if (
        len(rows) != TARGET
        or len({
            row["id"]
            for row in rows
            if row["id"]
        }) != TARGET
        or any(
            row["_sampling"]["run_id"] != run_id
            for row in rows
        )
    ):

        raise ValueError("분석 대상 데이터 오류")

    # 자동 적합성 판별

    classes = {
        row["id"]: classify(row)
        for row in rows
    }

    # 수동 판정 불러오기

    overrides = load_overrides(
        args.overrides,
        run_id,
        rows,
        classes
    )

    audit = []

    # 자동 판정과 수동 판정 결합

    for i, row in enumerate(rows):

        auto_status, rule, auto_reason = classes[
            row["id"]
        ]

        final_status, reason = overrides.get(
            row["id"],
            (auto_status, auto_reason)
        )

        if (
            not row["analysis_eligible"]
            and final_status == "ELIGIBLE"
        ):

            raise ValueError(
                "분석 부적합 유물을 후보로 "
                "지정할 수 없습니다."
            )

        audit.append({
            "run_id": run_id,
            "row_index": i,
            "artifact_id": row["id"],
            "name": row["name"],
            "normalized_name": row["normalized_name"],
            "era": row["era"],
            "material": row["material"],
            "purpose": row["purpose"],
            "museum": row["museum"],
            "description": row["description_for_analysis"],
            "auto_status": auto_status,
            "rule_id": rule,
            "auto_reason": auto_reason,
            "final_status": final_status,
            "final_reason": reason,
            "override_applied": row["id"] in overrides,
            "candidate_eligible": final_status == "ELIGIBLE"
        })

    eligible = [
        row for row in audit
        if row["candidate_eligible"]
    ]

    review = [
        row for row in audit
        if row["final_status"] == "REVIEW"
    ]

    # 데이터 무결성 검증

    validation = {
        "audit_count": len(audit),

        "unique_id_count": len({
            row["artifact_id"]
            for row in audit
        }),

        "same_id_order": (
            [row["artifact_id"] for row in audit]
            == [row["id"] for row in rows]
        ),

        "valid_status": all(
            row["final_status"] in STATUSES
            for row in audit
        ),

        "candidate_flag_passed": all(
            row["candidate_eligible"]
            == (row["final_status"] == "ELIGIBLE")
            for row in audit
        )
    }

    validation["passed"] = (
        validation["audit_count"] == TARGET
        and validation["unique_id_count"] == TARGET
        and validation["same_id_order"]
        and validation["valid_status"]
        and validation["candidate_flag_passed"]
    )

    if not validation["passed"]:

        raise ValueError(
            "후보 판정 무결성 검증 실패"
        )

    # 결과 저장 경로

    output_dir = run_dir / "worldcup_candidates"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    args.result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = list(audit[0])

    # 전체 500건 판정 결과

    save_csv(
        output_dir / "candidate_audit.csv",
        audit,
        fields
    )

    # 수동 검토 대상

    save_csv(
        output_dir / "review_required.csv",
        review,
        fields
    )

    # 월드컵 참가 가능 대상

    save_csv(
        output_dir / "eligible_candidates.csv",
        eligible,
        fields
    )

    auto_counts = Counter(
        row["auto_status"]
        for row in audit
    )

    final_counts = Counter(
        row["final_status"]
        for row in audit
    )

    unique_names = len({
        row["normalized_name"]
        for row in eligible
    })

    # 최종 요약

    summary = {
        "run_id": run_id,

        "rules_version": "V2_TEXT_CANDIDATE_1",

        "source_data_sha256": source["output_sha256"],

        "overrides_sha256": sha256(args.overrides),

        "target_count": TARGET,

        "worldcup_k": K,

        "auto_counts": {
            status: auto_counts[status]
            for status in STATUSES
        },

        "final_counts": {
            status: final_counts[status]
            for status in STATUSES
        },

        "rule_counts": dict(
            Counter(
                row["rule_id"]
                for row in audit
            )
        ),

        "manual_override_count": len(overrides),

        "eligible_unique_name_count": unique_names,

        "enough_unique_names": unique_names >= K,

        "unresolved_review_count": len(review),

        "image_validation_completed": False,

        "material_distribution": distribution(
            audit, "material"
        ),

        "era_distribution": distribution(
            audit, "era"
        ),

        "purpose_distribution": distribution(
            audit, "purpose"
        ),

        "validation": validation
    }

    summary_path = (
        args.result_dir
        / "worldcup_candidate_summary_500.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    # 콘솔 출력

    print("=" * 65)
    print("유물살롱 V2 월드컵 참가 후보 사전 적합성 검증")
    print("=" * 65)

    for status in STATUSES:

        print(
            f"{status}: "
            f"자동={auto_counts[status]}, "
            f"최종={final_counts[status]}"
        )

    print("\n[규칙별 판정]")

    for rule, count in sorted(
        summary["rule_counts"].items()
    ):

        print(f"{rule}: {count}")

    print(
        f"수동 판정 적용: {len(overrides)}건"
    )

    print(
        f"참가 가능 고유 유물명: {unique_names}개"
    )

    print(
        f"미검토 유물: {len(review)}건"
    )

    print("최종 후보 구조 검증: PASS")
    print("이미지 검증: PENDING")

    print("=" * 65)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())