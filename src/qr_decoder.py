"""
Giải mã QR mặt sau thẻ căn cước (CC, mẫu từ 01/07/2024) để lấy số CCCD.

Chạy hoàn toàn offline: giải mã ảnh tại chỗ, không gọi mạng. Model WeChatQRCode (4 file ~1MB)
nằm trong thư mục model đã mount.

QR có mã sửa lỗi Reed-Solomon nên giải mã được thì nội dung đúng; ảnh xấu thì không ra gì chứ không
ra chuỗi sai. Vì vậy thử nhiều cách tiền xử lý không làm tăng rủi ro sai, chỉ tốn thời gian: các bước
xếp từ rẻ đến đắt và dừng khi hết ngân sách thời gian.

Nội dung QR thẻ CC (đã kiểm tra trên ảnh thật), 11 trường ngăn bởi '|':
    số CCCD (12) | số CMND cũ (9 hoặc rỗng) | họ tên | ngày sinh ddmmyyyy | giới tính | nơi cư trú |
    ngày cấp ddmmyyyy | 4 trường rỗng
"""
import os
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import zxingcpp
except ImportError:  # zxing-cpp là tuỳ chọn; thiếu thì chỉ dùng WeChatQRCode.
    zxingcpp = None

from src.logger import logger

# Ngân sách thời gian cho một ảnh. Bước đã bắt đầu thì chạy hết; bước chỉ được bắt đầu khi còn ngân sách.
QR_DECODE_BUDGET_S = 0.12
# Nới bbox YOLO mỗi phía theo tỉ lệ cạnh: YOLO hay cắt sát làm mất finder pattern ở mép.
QR_CROP_MARGIN = 0.1
# Viền trắng (quiet zone) thêm vào quanh crop, theo tỉ lệ cạnh lớn của crop.
QR_QUIET_ZONE = 0.15
# Crop nhỏ hơn ngưỡng này (px, cạnh ngắn) thì phóng to 2 lần trước khi đọc bằng zxing.
QR_UPSCALE_BELOW = 400
# Ảnh thẻ nhỏ hơn ngưỡng này (px, cạnh ngắn) thì thử thêm zxing trên ảnh phóng 2 lần.
QR_CARD_UPSCALE_BELOW = 1000

_QR_ID_RE = re.compile(r'\d{12}')
_WECHAT_FILES = ('detect.prototxt', 'detect.caffemodel', 'sr.prototxt', 'sr.caffemodel')


def expand_box(x_min: int, y_min: int, x_max: int, y_max: int, w: int, h: int,
               margin: float = QR_CROP_MARGIN) -> Tuple[int, int, int, int]:
    """Nới bbox mỗi phía `margin` lần cạnh tương ứng, kẹp trong ảnh w x h."""
    dx, dy = int((x_max - x_min) * margin), int((y_max - y_min) * margin)
    return max(0, x_min - dx), max(0, y_min - dy), min(w, x_max + dx), min(h, y_max + dy)


# Tên các trường trong chuỗi QR thẻ CC, theo thứ tự; trường thừa ghi là extra_<vị trí>.
CC_QR_FIELDS = ('id', 'old_id', 'name', 'dob', 'sex', 'address', 'issue_date')


def parse_cc_qr_fields(text: Optional[str]) -> Dict[str, str]:
    """Tách chuỗi QR thẻ CC thành dict theo CC_QR_FIELDS; bỏ trường rỗng ở cuối."""
    if not text:
        return {}
    parts = [p.strip() for p in text.split('|')]
    return {(CC_QR_FIELDS[i] if i < len(CC_QR_FIELDS) else f'extra_{i}'): v
            for i, v in enumerate(parts) if v or i < len(CC_QR_FIELDS)}


def parse_cc_qr_id(text: Optional[str], province_codes) -> Optional[str]:
    """Số CCCD là trường đầu của chuỗi QR; chỉ nhận khi đúng 12 số và mã tỉnh hợp lệ."""
    if not text or '|' not in text:
        return None
    qr_id = text.split('|', 1)[0].strip()
    if not _QR_ID_RE.fullmatch(qr_id) or qr_id[:3] not in province_codes:
        return None
    return qr_id


def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _pad(gray: np.ndarray) -> np.ndarray:
    p = max(8, int(max(gray.shape[:2]) * QR_QUIET_ZONE))
    return cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_CONSTANT, value=255)


def _up2(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def _sharpen(gray: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(gray, 1.5, cv2.GaussianBlur(gray, (0, 0), 2), -0.5, 0)


def _clahe(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


class QRDecoder:
    """
    Thứ tự bước (đo trên 67 ảnh mặt sau thật: zxing ~1-2ms/lần, WeChat ~20-40ms/lần):
      1-3. zxing trên crop: gốc, phóng 2x (crop nhỏ), phóng 2x + làm nét.
      4-6. WeChat (CNN detect + super-resolution) trên crop: gốc, làm nét, phóng 2x + CLAHE (lóa, tương phản thấp).
      7-9. Trên cả ảnh thẻ (YOLO không thấy QR hoặc cắt hụt): zxing, zxing phóng 2x (thẻ nhỏ), WeChat.
    """

    def __init__(self, model_dir: Optional[str] = None, budget_s: float = QR_DECODE_BUDGET_S):
        self.budget_s = budget_s
        paths = [os.path.join(model_dir, f) for f in _WECHAT_FILES] if model_dir else []
        if paths and all(os.path.isfile(p) for p in paths):
            self._wechat_args = tuple(paths)
        else:
            # Vẫn chạy được nhưng không có CNN detect / super-resolution: đọc QR nhỏ, mờ kém hơn.
            logger.warning(f"WeChatQRCode model not found in {model_dir!r}, falling back to the non-CNN detector")
            self._wechat_args = ()
        if zxingcpp is None:
            logger.warning("zxing-cpp not installed, QR decoding uses WeChatQRCode only")
        # Đối tượng OpenCV không bảo đảm thread-safe, mỗi thread giữ một bản (~1MB).
        self._local = threading.local()
        self._wechat()  # load sớm để lỗi model lộ ra lúc khởi động

    def _wechat(self):
        detector = getattr(self._local, 'detector', None)
        if detector is None:
            detector = cv2.wechat_qrcode_WeChatQRCode(*self._wechat_args)
            self._local.detector = detector
        return detector

    def _read_wechat(self, gray: np.ndarray) -> List[str]:
        texts, _ = self._wechat().detectAndDecode(gray)
        return list(texts)

    @staticmethod
    def _read_zxing(gray: np.ndarray) -> List[str]:
        return [r.text for r in zxingcpp.read_barcodes(gray, formats=zxingcpp.BarcodeFormat.QRCode)]

    def _steps(self, crop: Optional[np.ndarray], card: Optional[np.ndarray]):
        """Sinh (tên bước, hàm không tham số) theo thứ tự rẻ -> đắt; ảnh chỉ tiền xử lý khi bước được chạy."""
        if crop is not None and crop.size:
            gray = _pad(_to_gray(crop))
            small = min(gray.shape[:2]) < QR_UPSCALE_BELOW
            if zxingcpp is not None:
                yield 'zxing', lambda: self._read_zxing(gray)
                if small:
                    yield 'zxing_up2', lambda: self._read_zxing(_up2(gray))
                    yield 'zxing_up2_sharpen', lambda: self._read_zxing(_sharpen(_up2(gray)))
            yield 'wechat', lambda: self._read_wechat(gray)
            yield 'wechat_sharpen', lambda: self._read_wechat(_sharpen(gray))
            yield 'wechat_up2_clahe' if small else 'wechat_clahe', \
                lambda: self._read_wechat(_clahe(_up2(gray) if small else gray))
        if card is not None and card.size:
            card_gray = _to_gray(card)
            if zxingcpp is not None:
                yield 'zxing_card', lambda: self._read_zxing(card_gray)
                if min(card_gray.shape[:2]) < QR_CARD_UPSCALE_BELOW:
                    yield 'zxing_card_up2', lambda: self._read_zxing(_up2(card_gray))
            yield 'wechat_card', lambda: self._read_wechat(card_gray)

    def decode(self, crop: Optional[np.ndarray], card: Optional[np.ndarray] = None,
               accept: Callable[[str], bool] = bool) -> Optional[str]:
        """
        Trả chuỗi QR đầu tiên được `accept` nhận, hoặc None. Không bao giờ ném lỗi.
        crop: vùng QR YOLO cắt ra (đã nới mép); card: ảnh cả thẻ đã warp, dùng khi đọc crop thất bại.
        """
        start = time.perf_counter()
        tried = 0
        try:
            for name, read in self._steps(crop, card):
                if tried and time.perf_counter() - start > self.budget_s:
                    break
                tried += 1
                text = next((t for t in read() if t and accept(t)), None)
                if text:
                    logger.info(f"QR decoded by step '{name}' ({tried} tries, {time.perf_counter() - start:.3f}s)")
                    return text
        except Exception as e:
            logger.warning(f"QR decoding error: {e}")
            return None
        logger.info(f"QR not decoded ({tried} tries, {time.perf_counter() - start:.3f}s)")
        return None
