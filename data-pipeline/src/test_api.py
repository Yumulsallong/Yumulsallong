from emuseum_client import (
    get_codes,
    get_artifacts,
    get_artifact_detail
)


# PY-TEST01. 분류 코드 조회
def test_get_codes():

    codes = get_codes("PS08")

    assert len(codes) > 0, "분류 코드 조회 실패"

    print("\n[PY-TEST01] 재질 분류 코드 조회")
    print("조회 건수:", len(codes))

    for code in codes:
        print(code.get("code"), code.get("nameKr"))

    print("PASS")


# PY-TEST02. 한국 유물 목록 조회
def test_get_artifacts():

    result = get_artifacts(
        page_no=1,
        num_of_rows=10,
        nationalityCode="PS06001"
    )

    items = result["items"]

    assert len(items) == 10, "반환 건수 불일치"

    for item in items:
        assert item.get("id"), "유물 ID 누락"
        assert item.get("nationalityCode", "").startswith("PS06001")

    print("\n[PY-TEST02] 한국 유물 목록 조회")
    print("전체 건수:", result["total_count"])
    print("반환 건수:", len(items))

    for item in items:
        print(item.get("id"), item.get("nameKr"))

    print("PASS")


# PY-TEST03. 유물 상세 조회
def test_get_artifact_detail():

    artifact_id = "PS0100100100100000900000"

    details = get_artifact_detail(artifact_id)

    assert len(details) == 1, "상세 조회 실패"

    item = details[0]

    assert item.get("id") == artifact_id
    assert item.get("nameKr") == "대완구"
    assert item.get("desc"), "상세 설명 누락"

    print("\n[PY-TEST03] 유물 상세 조회")
    print("유물명:", item.get("nameKr"))
    print("소장기관:", item.get("museumName2"))
    print("시대:", item.get("nationalityName2"))
    print("재질:", item.get("materialName1"))
    print("세부 재질:", item.get("materialName2"))
    print("상세 설명:", item.get("desc", "")[:100])

    print("PASS")


# PY-TEST04. 복합 필터 조회
def test_combined_filters():

    result = get_artifacts(
        page_no=1,
        num_of_rows=10,
        nationalityCode="PS06001016",
        materialCode="PS08003"
    )

    items = result["items"]

    assert len(items) == 10

    for item in items:
        assert item.get("nationalityCode", "").startswith("PS06001016")
        assert item.get("materialCode", "").startswith("PS08003")

    print("\n[PY-TEST04] 고려 시대 도자기 조회")
    print("전체 건수:", result["total_count"])
    print("반환 건수:", len(items))

    for item in items:
        print(item.get("nameKr"), item.get("materialCode"))

    print("PASS")


# PY-TEST05. 페이지네이션 및 중복 검증
def test_pagination():

    filters = {
        "nationalityCode": "PS06001018",
        "purposeCode": "PS09009"
    }

    page1 = get_artifacts(
        page_no=1,
        num_of_rows=10,
        **filters
    )

    page2 = get_artifacts(
        page_no=2,
        num_of_rows=10,
        **filters
    )

    page2000 = get_artifacts(
        page_no=2000,
        num_of_rows=10,
        **filters
    )

    pages = [page1, page2, page2000]

    assert [p["page_no"] for p in pages] == [1, 2, 2000]
    assert all(len(p["items"]) == 10 for p in pages)

    all_items = []

    for page in pages:
        all_items.extend(page["items"])

    ids = [item["id"] for item in all_items]

    duplicate_count = len(ids) - len(set(ids))

    assert duplicate_count == 0, "중복 유물 발생"

    print("\n[PY-TEST05] 페이지네이션 검증")
    print("전체 수집 건수:", len(ids))
    print("고유 ID 수:", len(set(ids)))
    print("중복 건수:", duplicate_count)

    print("PASS")


# PY-TEST06. 이미지 필드 제외 확인
def test_exclude_images():

    result = get_artifacts(
        page_no=1,
        num_of_rows=10,
        nationalityCode="PS06001"
    )

    items = result["items"]

    assert len(items) > 0

    for item in items:
        for key in item.keys():
            assert not key.startswith("img"), "이미지 필드 발견"

    details = get_artifact_detail(
        "PS0100100100100000900000"
    )

    assert len(details) == 1

    for key in details[0]:
        assert not key.startswith("img"), "상세 이미지 필드 발견"

    print("\n[PY-TEST06] 이미지 필드 제외 검증")
    print("이미지 필드 제외 확인")
    print("PASS")


# 전체 테스트 실행
if __name__ == "__main__":

    tests = [
        test_get_codes,
        test_get_artifacts,
        test_get_artifact_detail,
        test_combined_filters,
        test_pagination,
        test_exclude_images
    ]

    passed = 0
    failed = 0

    for test in tests:

        try:
            test()
            passed += 1

        except Exception as e:
            failed += 1
            print(f"\nFAIL: {test.__name__}")
            print(f"오류: {e}")

    print("\n" + "=" * 40)
    print("API 연동 테스트 결과")
    print("=" * 40)
    print("전체 테스트:", len(tests))
    print("성공:", passed)
    print("실패:", failed)
    print("=" * 40)

    raise SystemExit(1 if failed else 0)