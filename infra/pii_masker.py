import re


PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{3,4}-\d{4}\b"),  # 전화번호
]


def mask(text: str) -> str:
    """
    매우 단순한 정규식 기반 PII 마스킹.
    필요 시 주민등록번호, 주소 등 추가 패턴을 확장할 수 있다.
    """
    masked = text
    for pattern in PII_PATTERNS:
        masked = pattern.sub("***", masked)
    return masked

