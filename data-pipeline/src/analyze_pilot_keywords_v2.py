import csv
import hashlib
import json
import re

from collections import Counter
from pathlib import Path


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "results/v2/keywords"

TARGET = 500

NGRAM_SIZES = (2, 3, 4)

TOKEN_PATTERN = re.compile(
    r"[^\W_]+",
    re.UNICODE
)


# 2. 공통 함수

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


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


# 3. 분석 데이터 불러오기

def load_data():

    preprocessing = read_json(
        BASE_DIR
        / "results/v2/preprocessing"
        / "preprocessing_summary_500.json"
    )

    candidates = read_json(
        BASE_DIR
        / "results/v2/candidates"
        / "worldcup_candidate_summary_500.json"
    )

    run_id = preprocessing["run_id"]

    # 이전 단계 검증 결과 확인

    if (
        not run_id.isalnum()
        or run_id != candidates["run_id"]
        or not preprocessing["validation"]["passed"]
        or not candidates["validation"]["passed"]
        or candidates["source_data_sha256"]
        != preprocessing["output_sha256"]
    ):

        raise ValueError(
            "전처리 및 참가 후보 검증 결과 불일치"
        )

    run_dir = (
        BASE_DIR
        / "data/processed/v2"
        / run_id
    )

    source_path = (
        run_dir
        / "artifacts_500_processed.jsonl"
    )

    audit_path = (
        run_dir
        / "worldcup_candidates"
        / "candidate_audit.csv"
    )

    source_hash = sha256(source_path)

    if source_hash != preprocessing["output_sha256"]:

        raise ValueError(
            "전처리 데이터 해시 불일치"
        )

    rows = [
        json.loads(line)
        for line in source_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    audit = read_csv(audit_path)

    ids = [
        row["id"]
        for row in rows
    ]

    # 데이터 무결성 검증

    if (
        len(rows) != TARGET
        or len(audit) != TARGET
        or len(set(ids)) != TARGET
        or not all(ids)

        or ids != [
            row["artifact_id"]
            for row in audit
        ]

        or any(
            not row["analysis_eligible"]
            for row in rows
        )

        or any(
            row["_sampling"]["run_id"] != run_id
            for row in rows
        )

        or any(
            row["run_id"] != run_id
            for row in audit
        )

        or any(
            row["normalized_name"] != item["normalized_name"]
            or str(i) != item["row_index"]
            for i, (row, item)
            in enumerate(zip(rows, audit))
        )
    ):

        raise ValueError(
            "원본과 후보 판정의 ID, 순서 또는 명칭 불일치"
        )

    # 참가 적합성 판정 건수 검증

    counts = Counter(
        row["final_status"]
        for row in audit
    )

    statuses = (
        "ELIGIBLE",
        "REVIEW",
        "EXCLUDED"
    )

    if (
        set(counts) - set(statuses)

        or {
            status: counts[status]
            for status in statuses
        } != candidates["final_counts"]

        or any(
            row["candidate_eligible"]
            != str(row["final_status"] == "ELIGIBLE")
            for row in audit
        )
    ):

        raise ValueError(
            "후보 판정 상태 또는 건수 불일치"
        )

    # 참가 가능 유물 분리

    eligible = [
        row
        for row, item in zip(rows, audit)
        if item["final_status"] == "ELIGIBLE"
    ]

    if (
        len({
            row["normalized_name"]
            for row in eligible
        }) != candidates["eligible_unique_name_count"]

        or not rows
        or not eligible

        or any(
            not row["normalized_name"].strip()
            for row in rows
        )
    ):

        raise ValueError(
            "유물명 또는 참가 후보 수 불일치"
        )

    return (
        run_id,
        rows,
        eligible,
        source_hash,
        sha256(audit_path)
    )


# 4. 유물명 토큰화

def tokenize(name):

    return TOKEN_PATTERN.findall(
        name.casefold()
    )


# 5. 문자 N-gram 생성

def features(tokens, n):

    # n=1이면 문자 단위가 아닌 토큰 단위 분석

    if n == 1:

        return tokens

    return [
        token[i:i+n]

        for token in tokens

        for i in range(
            len(token) - n + 1
        )
    ]


# 6. 빈도 분석

def frequency(scope, names, n):

    tf = Counter()

    df = Counter()

    unique_df = Counter()

    tokenized = [
        (name, tokenize(name))
        for name in names
    ]

    # 전체 유물 레코드 기준 TF, DF

    for _, tokens in tokenized:

        terms = features(tokens, n)

        tf.update(terms)

        df.update(set(terms))

    # 고유 유물명 기준 DF

    for name in set(names):

        unique_df.update(
            set(
                features(
                    tokenize(name),
                    n
                )
            )
        )

    document_count = len(names)

    unique_count = len(set(names))

    records = [
        {
            "scope": scope,

            "ngram_size": n,

            "term": term,

            "tf": tf[term],

            "df": df[term],

            "unique_name_df": unique_df[term],

            "df_ratio": round(
                df[term]
                / document_count
                * 100,
                4
            ),

            "unique_name_df_ratio": round(
                unique_df[term]
                / unique_count
                * 100,
                4
            )
        }

        for term in sorted(
            tf,
            key=lambda t: (
                -df[t],
                -tf[t],
                t
            )
        )
    ]

    total_occurrences = sum(
        len(features(tokens, n))
        for _, tokens in tokenized
    )

    # 빈도 계산 검증

    passed = (
        set(tf) == set(df) == set(unique_df)

        and sum(tf.values()) == total_occurrences

        and all(

            0 < unique_df[t] <= df[t] <= tf[t]

            and df[t] <= document_count

            and unique_df[t] <= unique_count

            for t in tf
        )
    )

    return records, {
        "total_occurrences": total_occurrences,

        "unique_term_count": len(tf),

        "documents_with_features": sum(
            bool(features(tokens, n))
            for _, tokens in tokenized
        ),

        "passed": passed
    }


# 7. 전체 분석 실행

def main():

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    token_records = []

    ngram_records = []

    summary = {
        "run_id": run_id,

        "source_data_sha256": source_hash,

        "candidate_audit_sha256": audit_hash,

        "ngram_sizes": list(NGRAM_SIZES),

        "tokenization": (
            "Unicode alphanumeric tokens; "
            "casefold; within-token character ngrams"
        ),

        "scopes": {}
    }

    print("=" * 65)
    print("유물살롱 V2 유물명 키워드 및 N-gram 분석")
    print("=" * 65)

    # 전체 분석 대상과 참가 후보 각각 분석

    for scope, data in (
        ("ALL", rows),
        ("ELIGIBLE", eligible)
    ):

        names = [
            row["normalized_name"]
            for row in data
        ]

        tokenized = [
            tokenize(name)
            for name in names
        ]

        tokens, token_stats = frequency(
            scope,
            names,
            1
        )

        token_records.extend(tokens)

        stats = {
            "document_count": len(names),

            "unique_name_count": len(set(names)),

            "duplicate_name_excess_count": (
                len(names)
                - len(set(names))
            ),

            "empty_token_count": sum(
                not tokens
                for tokens in tokenized
            ),

            "single_character_name_count": sum(
                len("".join(tokens)) == 1
                for tokens in tokenized
            ),

            "numeric_only_token_occurrences": sum(
                token.isdecimal()

                for tokens in tokenized

                for token in tokens
            ),

            "token_stats": token_stats,

            "ngram_stats": {}
        }

        # 문자 2, 3, 4-gram 분석

        for n in NGRAM_SIZES:

            records, ngram_stats = frequency(
                scope,
                names,
                n
            )

            ngram_records.extend(records)

            stats["ngram_stats"][str(n)] = ngram_stats

        stats["passed"] = (
            token_stats["passed"]

            and all(
                item["passed"]
                for item in stats["ngram_stats"].values()
            )
        )

        summary["scopes"][scope] = stats

        # 콘솔 출력

        print(
            f"\n[{scope}] "
            f"{len(names)}건 / "
            f"고유 유물명 {len(set(names))}개"
        )

        print(
            f"토큰 없음: "
            f"{stats['empty_token_count']}건"
        )

        print("\n[상위 15개 토큰]")

        for record in tokens[:15]:

            print(
                f"{record['term']:20s} "
                f"TF={record['tf']:3d} "
                f"DF={record['df']:3d} "
                f"UNIQUE_DF={record['unique_name_df']:3d}"
            )

        print("\n[N-gram 분석 결과]")

        for n in NGRAM_SIZES:

            print(
                f"{n}-gram: "
                f"{stats['ngram_stats'][str(n)]}"
            )

        print(
            "검증:",
            "PASS" if stats["passed"] else "FAIL"
        )

    # 전체 검증

    summary["overall_passed"] = all(
        stats["passed"]
        for stats in summary["scopes"].values()
    )

    if not summary["overall_passed"]:

        raise ValueError(
            "키워드 빈도 검증 실패"
        )

    # 8. 결과 저장

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "scope",
        "ngram_size",
        "term",
        "tf",
        "df",
        "unique_name_df",
        "df_ratio",
        "unique_name_df_ratio"
    ]

    token_path = (
        RESULT_DIR
        / "name_token_frequency_500.csv"
    )

    ngram_path = (
        RESULT_DIR
        / "name_ngram_frequency_500.csv"
    )

    save_csv(
        token_path,
        token_records,
        fields
    )

    save_csv(
        ngram_path,
        ngram_records,
        fields
    )

    summary["output_sha256"] = {
        token_path.name: sha256(token_path),

        ngram_path.name: sha256(ngram_path)
    }

    summary_path = (
        RESULT_DIR
        / "keyword_analysis_summary_500.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("\n" + "=" * 65)

    print("파일 저장 완료")

    print(token_path.name)
    print(ngram_path.name)
    print(summary_path.name)

    print("\n최종 키워드 분석 검증: PASS")

    print("=" * 65)


if __name__ == "__main__":

    main()