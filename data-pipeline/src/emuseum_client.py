import os
import requests
import xml.etree.ElementTree as ET

from pathlib import Path
from dotenv import load_dotenv


# 1. 환경변수 설정
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("EMUSEUM_API_KEY")
BASE_URL = os.getenv("EMUSEUM_BASE_URL")


# 2. 공통 API 호출
def call_api(endpoint, params=None):

    if not API_KEY or not BASE_URL:
        raise ValueError("API 환경변수를 확인하세요.")

    request_params = {
        **(params or {}),
        "serviceKey": API_KEY
    }

    try:
        response = requests.get(
            f"{BASE_URL.rstrip('/')}/{endpoint}",
            params=request_params,
            timeout=30
        )

        response.raise_for_status()

    except requests.Timeout:
        raise RuntimeError("API 요청 시간 초과") from None

    except requests.RequestException:
        raise RuntimeError("API HTTP 요청 실패") from None

    # XML 응답 파싱
    try:
        root = ET.fromstring(response.content)

    except ET.ParseError:
        raise RuntimeError("XML 응답 파싱 실패") from None

    # API 응답 코드 검증
    result_code = root.findtext("resultCode")

    if result_code != "0000":
        raise RuntimeError(
            f"API 호출 실패: {result_code}"
        )

    return root


# 3. XML 데이터 변환
def parse_data(root):

    records = []

    for data in root.findall("./list/data"):

        record = {
            item.attrib["key"]: item.attrib.get("value", "")
            for item in data.findall("item")
            if not item.attrib.get("key", "").startswith("img")
        }

        records.append(record)

    return records


# 4. 분류 코드 조회
def get_codes(parent_code, page_no=1, num_of_rows=100):

    root = call_api("code", {
        "parentCode": parent_code,
        "numOfRows": num_of_rows,
        "pageNo": page_no
    })

    return parse_data(root)


# 5. 유물 목록 조회
def get_artifacts(page_no=1, num_of_rows=10, **filters):

    root = call_api("list", {
        **filters,
        "pageNo": page_no,
        "numOfRows": num_of_rows
    })

    return {
        "total_count": int(root.findtext("totalCount", "0")),
        "page_no": int(root.findtext("pageNo", "0")),
        "items": parse_data(root)
    }


# 6. 유물 상세 조회
def get_artifact_detail(artifact_id):

    root = call_api("detail", {
        "id": artifact_id
    })

    return parse_data(root)