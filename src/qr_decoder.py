"""
Giải mã QR trên thẻ:
- Mặt sau thẻ căn cước (CC, mẫu từ 01/07/2024): lấy số CCCD, họ tên, nơi cư trú và ngày cấp.
- Mặt trước thẻ CCCD gắn chip: lấy số CCCD, họ tên và nơi thường trú.

Chạy hoàn toàn offline: giải mã ảnh tại chỗ, không gọi mạng. Model WeChatQRCode (4 file ~1MB)
nằm trong thư mục model đã mount.

QR có mã sửa lỗi Reed-Solomon nên giải mã được thì nội dung đúng; ảnh xấu thì không ra gì chứ không
ra chuỗi sai. Vì vậy thử nhiều cách tiền xử lý không làm tăng rủi ro sai, chỉ tốn thời gian: các bước
xếp từ rẻ đến đắt và dừng khi hết ngân sách thời gian.

Nội dung QR thẻ CC (đã kiểm tra trên ảnh thật), 11 trường ngăn bởi '|':
    số CCCD (12) | số CMND cũ (9 hoặc rỗng) | họ tên | ngày sinh ddmmyyyy | giới tính | nơi cư trú |
    ngày cấp ddmmyyyy | 4 trường rỗng
Nội dung QR mặt trước thẻ CCCD gắn chip (đã kiểm tra trên ảnh thật), 7 trường đầu y như trên, không có
trường rỗng ở cuối. Họ tên trong QR viết hoa chữ cái đầu, còn trên thẻ in hoa toàn bộ.
"""
import datetime
import os
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
# Vùng chứa QR trên ảnh thẻ đã warp, chung cho CC mặt sau và CCCD gắn chip mặt trước (x1, y1, x2, y2 theo tỉ lệ thẻ), có dư lề. QR in ở vị
# trí cố định góc trên bên phải; dùng khi YOLO không thấy QR hoặc cắt hụt.
QR_CARD_REGION = (0.66, 0.0, 1.0, 0.46)
# Vùng cố định rộng hơn khung YOLO nên cắt ra ảnh to hơn chừng này lần để module QR vẫn cùng cỡ.
QR_REGION_SCALE = 1.35
# Số trường (ngăn bởi '|') của QR thẻ CC; QR mặt trước thẻ CCCD gắn chip có ít trường hơn.
CC_QR_FIELDS = 11
CCCD_QR_FIELDS = 7

_QR_ID_RE = re.compile(r'\d{12}')
_WECHAT_FILES = ('detect.prototxt', 'detect.caffemodel', 'sr.prototxt', 'sr.caffemodel')


def expand_box(x_min: int, y_min: int, x_max: int, y_max: int, w: int, h: int,
               margin: float = QR_CROP_MARGIN) -> Tuple[int, int, int, int]:
    """Nới bbox mỗi phía `margin` lần cạnh tương ứng, kẹp trong ảnh w x h."""
    dx, dy = int((x_max - x_min) * margin), int((y_max - y_min) * margin)
    return max(0, x_min - dx), max(0, y_min - dy), min(w, x_max + dx), min(h, y_max + dy)


def parse_cc_qr_id(text: Optional[str], province_codes) -> Optional[str]:
    """Số CCCD là trường đầu của chuỗi QR; chỉ nhận khi đúng 12 số và mã tỉnh hợp lệ."""
    if not text or '|' not in text:
        return None
    qr_id = text.split('|', 1)[0].strip()
    if not _QR_ID_RE.fullmatch(qr_id) or qr_id[:3] not in province_codes:
        return None
    return qr_id


def is_cc_qr(text: Optional[str], province_codes) -> bool:
    """Chuỗi QR chắc chắn của thẻ CC mẫu mới: số CCCD hợp lệ và đủ số trường."""
    return parse_cc_qr_id(text, province_codes) is not None and text.count('|') == CC_QR_FIELDS - 1


def is_cccd_qr(text: Optional[str], province_codes) -> bool:
    """Chuỗi QR mặt trước thẻ CCCD gắn chip: số CCCD hợp lệ và đủ số trường."""
    return parse_cc_qr_id(text, province_codes) is not None and text.count('|') == CCCD_QR_FIELDS - 1


def _clean_qr_text(raw: str) -> str:
    """Chuẩn hoá khoảng trắng; trả '' nếu có ký tự thay thế / điều khiển (giải mã sai bảng mã)."""
    value = ' '.join(raw.split())
    return value if value.isprintable() and '\ufffd' not in value else ''


def parse_cccd_qr_details(text: Optional[str], province_codes) -> Dict[str, str]:
    """
    Số CCCD ('id'), họ tên ('name', in hoa như trên thẻ) và nơi thường trú ('address') từ chuỗi QR
    mặt trước thẻ CCCD gắn chip. Trường rỗng hoặc không hợp lệ thì không có trong kết quả, để bên
    gọi giữ giá trị OCR.
    """
    if not is_cccd_qr(text, province_codes):
        return {}
    fields = text.split('|')
    details = {
        'id': parse_cc_qr_id(text, province_codes),
        'name': _clean_qr_text(fields[2]).upper(),
        'address': _clean_qr_text(fields[5]),
    }
    return {key: value for key, value in details.items() if value}


def parse_cc_qr_details(text: Optional[str], province_codes) -> Dict[str, str]:
    """
    Họ tên ('name', in hoa như trên thẻ), nơi cư trú ('address') và ngày cấp ('issue_date', dd/mm/yyyy
    như in trên thẻ) từ chuỗi QR thẻ CC.
    Trường nào rỗng hoặc không hợp lệ thì không có trong kết quả, để bên gọi giữ giá trị OCR.
    """
    if not is_cc_qr(text, province_codes):
        return {}
    fields = text.split('|')
    details = {}
    name = _clean_qr_text(fields[2]).upper()
    if name:
        details['name'] = name
    address = _clean_qr_text(fields[5])
    if address:
        details['address'] = address
    raw_date = fields[6].strip()
    if re.fullmatch(r'[0-9]{8}', raw_date):
        try:
            issue_date = datetime.date(int(raw_date[4:]), int(raw_date[2:4]), int(raw_date[:2]))
        except ValueError:
            issue_date = None
        if issue_date and issue_date <= datetime.date.today():
            details['issue_date'] = f'{raw_date[:2]}/{raw_date[2:4]}/{raw_date[4:]}'
    return details


def warp_qr(image: np.ndarray, card_matrix: np.ndarray, box: Sequence[float], size: int) -> np.ndarray:
    """
    Cắt vùng `box` (toạ độ trên ảnh thẻ đã warp) thẳng từ ảnh gốc thành ảnh xám vuông size x size.
    Chỉ nội suy một lần nên QR nét hơn cắt từ ảnh thẻ (đã warp) rồi phóng to, và QR bị kéo giãn
    theo ảnh đầu vào cũng được đưa về hình vuông.
    card_matrix: ma trận 3x3 đưa ảnh gốc về ảnh thẻ.
    """
    x1, y1, x2, y2 = box
    to_square = np.array([[size / (x2 - x1), 0, -x1 * size / (x2 - x1)],
                          [0, size / (y2 - y1), -y1 * size / (y2 - y1)],
                          [0, 0, 1]], dtype=np.float64)
    return _to_gray(cv2.warpPerspective(image, to_square @ card_matrix, (size, size), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)))


def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _pad(gray: np.ndarray) -> np.ndarray:
    p = max(8, int(max(gray.shape[:2]) * QR_QUIET_ZONE))
    return cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_CONSTANT, value=255)


def _sharpen(gray: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(gray, 1.5, cv2.GaussianBlur(gray, (0, 0), 2), -0.5, 0)


def _binarize(gray: np.ndarray, bias: int = 0) -> np.ndarray:
    """Ngưỡng cục bộ (chịu bóng, lóa). bias > 0 làm mảnh nét đen, cho ảnh tương phản gắt bị dính module."""
    h, w = gray.shape[:2]
    # Nền là trung bình Gauss vùng rộng: tính trên ảnh thu nhỏ 4 lần cho nhanh, kết quả gần như không đổi.
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    local = cv2.resize(cv2.GaussianBlur(small, (0, 0), max(1.0, h / 200)), (w, h), interpolation=cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return cv2.compare(smooth, cv2.subtract(local, bias), cv2.CMP_GT)


class QRDecoder:
    """
    Thứ tự bước (chọn bằng đo trên 67 ảnh mặt sau thật; zxing ~1-5ms/lần, WeChat ~15-20ms/lần):
      1. zxing trên QR cắt thẳng từ ảnh gốc, 3 kiểu tiền xử lý.
      2. WeChat (CNN detect + super-resolution) trên QR làm nét, 2 cỡ.
      3. Có khung YOLO mà vẫn chưa đọc được (có thể cắt hụt): vùng QR cố định trên thẻ.
      4. WeChat trên cả ảnh thẻ (thẻ cắt lệch, QR nằm ngoài vùng cố định).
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

    def _zxing_steps(self, crop: Callable[[int], np.ndarray], suffix: str = ''):
        if zxingcpp is None:
            return
        yield 'zxing' + suffix, lambda: self._read_zxing(_pad(crop(500)))
        yield 'zxing_binarize' + suffix, lambda: self._read_zxing(_pad(_binarize(crop(400))))
        yield 'zxing_binarize_thin' + suffix, lambda: self._read_zxing(_pad(_binarize(crop(600), 10)))

    def _steps(self, image: np.ndarray, card: np.ndarray, card_matrix: np.ndarray, box: Optional[Sequence[int]]):
        """Sinh (tên bước, hàm không tham số) theo thứ tự rẻ -> đắt; ảnh chỉ được cắt khi bước được chạy."""
        region = self._region_crop(image, card.shape, card_matrix)
        crop, suffix = region, '_region'
        if box is not None:
            x1, y1, x2, y2 = expand_box(*map(int, box), card.shape[1], card.shape[0])
            if x2 > x1 and y2 > y1:
                crop, suffix = (lambda size: warp_qr(image, card_matrix, (x1, y1, x2, y2), size)), ''
        yield from self._zxing_steps(crop, suffix)
        yield 'wechat_sharpen' + suffix, lambda: self._read_wechat(_sharpen(crop(600)))
        yield 'wechat_sharpen_large' + suffix, lambda: self._read_wechat(_sharpen(crop(800)))
        if crop is not region:
            yield from self._zxing_steps(region, '_region')
            yield 'wechat_sharpen_region', lambda: self._read_wechat(_sharpen(region(600)))
        yield 'wechat_card', lambda: self._read_wechat(_to_gray(card))

    @staticmethod
    def _region_crop(image: np.ndarray, card_shape: Tuple[int, ...], card_matrix: np.ndarray):
        h, w = card_shape[:2]
        x1, y1, x2, y2 = QR_CARD_REGION
        box = (x1 * w, y1 * h, x2 * w, y2 * h)
        return lambda size: warp_qr(image, card_matrix, box, int(size * QR_REGION_SCALE))

    def decode(self, image: np.ndarray, card: np.ndarray, card_matrix: np.ndarray,
               box: Optional[Sequence[int]] = None, accept: Callable[[str], bool] = bool) -> Optional[str]:
        """
        Trả chuỗi QR đầu tiên được `accept` nhận, hoặc None. Không bao giờ ném lỗi.
        image: ảnh gốc; card: ảnh thẻ đã warp; card_matrix: ma trận image -> card;
        box: khung QR YOLO thấy trên card (x1, y1, x2, y2), None nếu không thấy.
        """
        return self._run(lambda: self._steps(image, card, card_matrix, box), accept, "QR not decoded")

    def decode_quick(self, image: np.ndarray, card_shape: Tuple[int, ...], card_matrix: np.ndarray,
                     accept: Callable[[str], bool] = bool) -> Optional[str]:
        """
        Như decode nhưng chỉ chạy các bước rẻ (zxing) trên vùng QR cố định, dành cho thẻ mà
        thường không có QR.
        """
        return self._run(lambda: self._zxing_steps(self._region_crop(image, card_shape, card_matrix), '_region'),
                         accept, "QR quick scan found nothing")

    def _run(self, steps: Callable, accept: Callable[[str], bool], not_found: str) -> Optional[str]:
        start = time.perf_counter()
        tried = 0
        try:
            for name, read in steps():
                if tried and time.perf_counter() - start > self.budget_s:
                    break
                tried += 1
                text = next((t for t in read() if t and accept(t)), None)
                if text:
                    # Không ghi nội dung QR vào log (dữ liệu cá nhân).
                    logger.info(f"QR decoded by step '{name}' ({tried} tries, {time.perf_counter() - start:.3f}s)")
                    return text
        except Exception as e:
            logger.warning(f"QR decoding error: {e}")
            return None
        logger.info(f"{not_found} ({tried} tries, {time.perf_counter() - start:.3f}s)")
        return None
