"""Prepare tokens for dashboard text statistics and Word Cloud."""

import re
import unicodedata

from pyvi import ViTokenizer


STOPWORDS = frozenset("""
    à ạ ấy ào ơi ừ ừm uh um ờ ơ hả hử ha nghe nhé nha nhá nè nhỉ
    và hoặc nhưng mà thì là của cho các những một với này kia nọ đó đây
    rất cũng để về đã đang sẽ từng vẫn lại nữa thôi rồi ra vào tới đến
    chỉ mới còn bởi vì nên hay hơn theo từ tại bằng trên dưới giữa trong
    tôi mình bạn tụi chúng họ nó ta tớ em anh chị cô chú bác mày tao
    của_mình của_tôi mình_nghĩ tôi_nghĩ mình_thấy tôi_thấy theo_mình theo_tôi
    chúng_tôi chúng_ta các_bạn bọn_mình tụi_mình mọi_người một_số
    có có_thể có_lẽ được phải luôn vậy như như_vậy thế như_thế tức_là
    nếu nếu_mà bởi_vì tại_vì vì_vậy cho_nên cho_nên_là dù tuy_nhiên mặc_dù
    rằng nghĩ theo_mình_nghĩ thực_sự thật_ra thật_sự nói_chung kiểu như_là ví_dụ chẳng_hạn vân_vân
    the a an to of and in is are it for
""".split())
NOISE = re.compile(r"https?://\S+|www\.\S+|(?<!\w)@[\w.\-]+", re.IGNORECASE)
TOKEN = re.compile(r"[^\W\d_]+(?:_[^\W\d_]+)*", re.UNICODE)


def dashboard_tokens(text: str) -> list[str]:
    normalized = NOISE.sub(" ", unicodedata.normalize("NFC", text)).strip()
    if not normalized:
        return []
    segmented = ViTokenizer.tokenize(normalized).casefold()
    return [token for token in TOKEN.findall(segmented) if token not in STOPWORDS]
