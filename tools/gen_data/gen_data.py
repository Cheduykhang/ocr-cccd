"""
Sinh ảnh từng dòng chữ kiểu CCCD/CC kèm nhãn để fine-tune VietOCR. Toàn bộ nội dung là ngẫu nhiên.

    python tools/gen_data/gen_data.py --num 20000 --val 1000 --out train_data

Kết quả: <out>/images/*.jpg, annotation_train.txt, annotation_val.txt (đường_dẫn<TAB>nhãn, đường dẫn
tính từ <out>) và preview.png (ảnh đã resize về đúng cỡ input 32 x W của VietOCR).
"""
import argparse
import datetime as dt
import math
import os
import random
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
BASE_YML = HERE.parents[1] / 'src/vietocrOnnxModule/config/base.yml'

# Tỉ lệ số ảnh mỗi loại.
FIELD_WEIGHTS = {'address': 34, 'name': 20, 'mrz1': 10, 'mrz2': 6, 'mrz3': 8, 'date': 10, 'id': 5,
                 'hard': 5, 'misc': 2}
# Trên thẻ: giá trị in Arial thường, số CCCD Arial đậm, MRZ OCR-B. Thêm ít font khác cho đỡ học vẹt.
TEXT_FONTS = ['arial.ttf'] * 17 + ['arialbd.ttf', 'tahoma.ttf', 'segoeui.ttf']
ID_FONT, LABEL_FONT = 'arialbd.ttf', 'arialbi.ttf'
# Màu nền thẻ (RGB): xanh ngọc, xanh nhạt, vàng kem, hồng nhạt.
CARD_COLORS = [(140, 205, 200), (165, 215, 205), (190, 222, 215), (225, 222, 190), (232, 212, 180), (225, 205, 195)]
LABELS = ['Nơi thường trú / Place of residence:', 'Quê quán / Place of origin:', 'Họ và tên / Full name:',
          'Ngày sinh / Date of birth:', 'Giới tính / Sex:', 'Quốc tịch / Nationality:', 'Có giá trị đến:']

SURNAMES = ('Nguyễn Trần Lê Phạm Hoàng Huỳnh Phan Vũ Võ Đặng Bùi Đỗ Hồ Ngô Dương Lý Đinh Trịnh Đoàn Mai Lương '
            'Tô Trương Hà Tạ Phùng Quách Thạch Kiều Lò Vàng Giàng Sùng Thào Hạng Lầu Tẩn Chảo Nông Hoàng Bế Ma '
            'Quàng Cà Lường Mùa Cứ Sơn Kim Danh Châu Khổng Nghiêm Ninh Viên Uông Tăng Từ Ứng Triệu Bàn Chu').split()
MIDDLES = ('Văn Thị Hữu Đức Minh Ngọc Thanh Quốc Xuân Thu Hồng Kim Gia Bảo Đình Công Quang Phương Thùy Mỹ Diệu '
           'Khánh Hoài Tuấn Trọng Nhật Như Tường Bích Ánh Mai Yến Thúy Duy Tấn Phước').split()
GIVENS = ('Anh Bình Châu Dũng Duyên Đạt Giang Hà Hải Hạnh Hiếu Hòa Hương Khoa Kiên Lan Linh Loan Long Ly Mẫn Nam '
          'Nga Ngân Nghĩa Nguyệt Nhi Nhung Oanh Phúc Phượng Quân Quỳnh Sơn Tâm Thảo Thắng Thịnh Thủy Tiến Toàn '
          'Trang Trinh Trúc Tú Tuyết Uyên Vân Việt Vinh Vy Yến Ý Hiển Khải Huyền Hưởng Quyền Quỹ Thưởng Nhẫn '
          'Hữu Hậu Luyến Kỳ Kỷ Thỏa Đãng Bưởi Sửu Tỵ Dậu').split()
# Nhóm tên chỉ khác nhau ở dấu (model hay nhầm, vd 'Nhã' thành 'Nhâ'/'Nhà'). Tên đầu nhóm được sinh nhiều hơn.
TONE_GROUPS = [g.split() for g in (
    'Nhã Nhà Nhả Nhá Nhạ Nhâm Nhân', 'Mẫn Mẩn Mận Mần Mân Mãn', 'Vĩ Vỉ Vì Vị Vi', 'Vũ Vủ Vù Vụ Vu',
    'Dũng Dủng Dùng Dụng Dung', 'Mỹ Mỷ Mỳ Mỵ My', 'Diễm Diểm Diềm Diệm Diêm', 'Viễn Viển Viền Viện Viên',
    'Hãn Hản Hàn Hạn Hân Hận', 'Lã Lả Là Lạ La', 'Nhẫn Nhẩn Nhần Nhận Nhân', 'Lữ Lử Lừ Lự Lư',
    'Hải Hãi Hài Hại Hai', 'Thảo Thão Thào Thạo Thao', 'Bảo Bão Bào Bạo Bao', 'Thủy Thũy Thùy Thụy Thúy')]
# Tên các dân tộc thiểu số: họ/tên lạ là chỗ model hay sai.
ETHNIC = ('H\' Y Ksor Rơ Châm Siu Kpă Nay Rmah Ayun Êban Niê Kđăm Mlô Buôn Yă Knul Hđơk Byă Kbuôr Ktla Adrơng '
          'Bkrông Kniên Mjao Krông Ka Să K\' Brếu Plong Jrang Cil Kră Jăn Liêng Hót Đinh Hrê Blong Phlong Drăng '
          'Bdap Kông Êñuôl Hwing Ayŭn Nhơm Kơ Pui Jing Hmok').split()

HAMLETS = ['Buôn', 'Thôn', 'Bản', 'Ấp', 'Xóm', 'Tổ', 'Khu Phố', 'Làng', 'Khóm', 'Đội', 'Tổ Dân Phố', 'Số Nhà']
HAMLET_NAMES = ('Ea Tiêu|Ea Kmar|Cư Êbur|Krông Ana|Ea Bông|Kniết|Tơng Jú|Akŏ Dhông|Êga|Jù|Mduk|Ea Sah|Pốk|Kõm|'
                'Plei Ốp|Nà Phặc|Pác Bó|Tả Phìn|Lũng Vài|Sín Chải|Huổi Só|Nậm Cắn|Phú Thượng|Đông Thành|Vĩnh Lộc|'
                'Hòa Bình|Tân Lập|Trung Tâm|Đoàn Kết|Quyết Thắng|Mỹ Hưng|Thạnh Phú|Bình Đẳng').split('|')
STREETS = ('Nguyễn Huệ|Lê Lợi|Trần Hưng Đạo|Phan Đình Phùng|Nguyễn Thị Minh Khai|Cách Mạng Tháng Tám|Lý Thường Kiệt|'
           'Hoàng Quốc Việt|Điện Biên Phủ|Nguyễn Hữu Thọ|Võ Văn Kiệt|Huỳnh Tấn Phát|Tôn Đức Thắng|Quốc Lộ 1A').split('|')
UNIT_PREFIXES = ('Thành phố ', 'Thị trấn ', 'Thị xã ', 'Phường ', 'Quận ', 'Huyện ', 'Tỉnh ', 'Xã ')


def nfc(text):
    return unicodedata.normalize('NFC', ' '.join(text.split()))


def load_lines(path):
    lines = [nfc(l) for l in path.read_text(encoding='utf-8').splitlines()]
    return [l for l in lines if l and not l.startswith('#')]


# ---------------------------------------------------------------- nội dung chữ

def short_unit(name):
    """'Huyện Cư Kuin' -> 'Cư Kuin', nhưng giữ 'Quận 3', 'Phường 12'."""
    for prefix in UNIT_PREFIXES:
        if name.startswith(prefix):
            rest = name[len(prefix):]
            return name if rest[:1].isdigit() else rest
    return name


def check_digit(text):
    """ICAO 9303, giống mrz_check_digit trong src/utils.py."""
    value = lambda c: 0 if c == '<' else int(c) if c.isdigit() else ord(c) - 55
    return str(sum(value(c) * (7, 3, 1)[i % 3] for i, c in enumerate(text)) % 10)


def strip_accents(text):
    text = text.replace('Đ', 'D').replace('đ', 'd')
    return ''.join(c for c in unicodedata.normalize('NFD', text) if not unicodedata.combining(c))


class TextSource:
    def __init__(self, rng, hard_words):
        self.rng = rng
        self.hard_words = hard_words
        rows = [l.split('\t') for l in (HERE / 'places.tsv').read_text(encoding='utf-8').splitlines()]
        self.places = {kind: [r for r in rows if r[0] == kind] for kind in ('old', 'new')}
        self.province_codes = sorted({r[1] for r in self.places['old']})
        # Chọn đều theo tỉnh, để tỉnh ít xã không bị lấn át.
        self.by_province = {}
        for kind, items in self.places.items():
            for r in items:
                self.by_province.setdefault((kind, r[1]), []).append(r)

    def person(self):
        r = self.rng
        if r.random() < 0.25:
            words = r.sample(ETHNIC, r.randint(2, 4))
        else:
            given = r.choice(GIVENS)
            if r.random() < 0.35:
                group = r.choice(TONE_GROUPS)
                given = group[0] if r.random() < 0.5 else r.choice(group[1:])
            words = [r.choice(SURNAMES)] + r.sample(MIDDLES, r.choice([0, 1, 1, 1, 2])) + [given]
        return nfc(' '.join(words))

    def name(self):
        return self.person().upper()

    def address(self):
        r = self.rng
        kind = 'old' if r.random() < 0.65 else 'new'
        key = r.choice([k for k in self.by_province if k[0] == kind])
        _, _, ward, district, province = r.choice(self.by_province[key])
        units = [short_unit(u) if r.random() < 0.85 else u for u in (ward, district, province) if u]
        if units[-1] == 'Hồ Chí Minh' and r.random() < 0.5:
            units[-1] = r.choice(['TP.Hồ Chí Minh', 'Tp Hồ Chí Minh', 'TP. Hồ Chí Minh'])

        prefix = r.choice(HAMLETS)
        if prefix in ('Tổ', 'Đội', 'Tổ Dân Phố', 'Số Nhà'):
            detail = f'{prefix} {r.randint(1, 250)}'
        else:
            detail = f'{prefix} {r.choice(HAMLET_NAMES) if r.random() < 0.7 else r.randint(1, 20)}'
        if r.random() < 0.3:
            detail = f"{r.randint(1, 999)}{r.choice(['', '', 'A', 'B', f'/{r.randint(1, 99)}'])} {r.choice(STREETS)}"

        if r.random() < 0.06:
            block = f"{r.choice('ABCDEH')}{r.randint(1, 25)}.{r.randint(1, 30):02d}"
            detail = f'{block} C/C {r.choice(HAMLET_NAMES)}'

        # Địa chỉ in trên thẻ bị ngắt dòng, mỗi dòng là một box riêng.
        style = r.random()
        if style < 0.55:
            return ', '.join(units)
        if style < 0.75:
            return detail + r.choice(['', ','])
        if style < 0.9:
            return ', '.join([detail, units[0]]) + r.choice(['', ','])
        return ', '.join(units[-2:])

    def _day(self, first, last):
        start, end = dt.date(first, 1, 1), dt.date(last, 12, 31)
        return start + dt.timedelta(days=self.rng.randint(0, (end - start).days))

    def date(self):
        return self._day(1940, 2065).strftime('%d/%m/%Y')

    def id(self):
        r = self.rng
        year = r.randint(1940, 2024)
        gender = r.randint(0, 1) + (2 if year >= 2000 else 0)
        # Một phần số có nhiều chữ số lặp, dạng hay bị rơi ký tự.
        pool = r.sample('0123456789', 2) if r.random() < 0.3 else '0123456789'
        return f"{r.choice(self.province_codes)}{gender}{year % 100:02d}" + ''.join(r.choices(pool, k=6))

    def mrz1(self):
        number = self.id()
        doc = number[3:]
        return f'IDVNM{doc}{check_digit(doc)}{number}<<{check_digit(number)}'

    def mrz2(self):
        r = self.rng
        number = self.id()
        upper = f'{number[3:]}{check_digit(number[3:])}{number}<<{check_digit(number)}'
        dob = self._day(1940, 2024).strftime('%y%m%d')
        doe = '991231' if r.random() < 0.12 else self._day(2024, 2065).strftime('%y%m%d')
        dob, doe = dob + check_digit(dob), doe + check_digit(doe)
        return f"{dob}{r.choice('MF')}{doe}VNM{'<' * 11}{check_digit(upper + dob + doe + '<' * 11)}"

    def mrz3(self):
        words = [''.join(c for c in w if 'A' <= c <= 'Z') for w in strip_accents(self.person()).upper().split()]
        words = [w for w in words if w]
        return (words[0] + '<<' + '<'.join(words[1:]))[:30].ljust(30, '<')

    def hard(self):
        return self.rng.choice(self.hard_words)

    def misc(self):
        return self.rng.choice(['Nam', 'Nữ', 'Việt Nam', 'Không thời hạn'])


# ---------------------------------------------------------------- dựng ảnh

class Renderer:
    def __init__(self, rng, font_dir):
        self.reseed(rng)
        self.font_dir = font_dir
        self.text_fonts = [font_dir / f for f in TEXT_FONTS if (font_dir / f).exists()]
        if not self.text_fonts:
            sys.exit(f'Không thấy font nào trong {font_dir}; dùng --font-dir để chỉ thư mục có arial.ttf.')
        self.mrz_font = HERE / 'fonts/ocrb10.otf'
        self.cache = {}

    def reseed(self, rng):
        self.rng = rng
        self.nprng = np.random.default_rng(rng.getrandbits(32))

    def font(self, path, size):
        if (path, size) not in self.cache:
            self.cache[path, size] = ImageFont.truetype(str(path), size)
        return self.cache[path, size]

    def background(self, w, h):
        """Nền sáng chuyển màu kèm hoa văn lượn sóng như nền thẻ."""
        r = self.rng
        colors = [np.array(c, np.float32) + r.uniform(-15, 20) for c in r.choices(CARD_COLORS, k=2)]
        t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        img = np.repeat(colors[0] * (1 - t) + colors[1] * t, h, axis=0)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(r.randint(0, 3)):
            period = r.uniform(0.12, 0.5) * h
            wave = r.uniform(0.1, 0.6) * h * np.sin(xx / (r.uniform(0.5, 3) * h) + r.uniform(0, 6))
            lines = np.sin((yy * r.uniform(0.3, 1) + xx * r.uniform(-0.4, 0.4) + wave) * 2 * math.pi / period)
            tint = np.array([r.uniform(-1, 0.3) for _ in range(3)], np.float32)
            img += (np.clip(lines, 0.5, 1)[..., None] - 0.5) * 2 * tint * r.uniform(8, 40)
        return np.clip(img, 0, 255)

    def render(self, text, field):
        """Vẽ chữ cỡ lớn, biến dạng, rồi thu về chiều cao giống crop từ ảnh chụp."""
        r = self.rng
        size = 64
        is_mrz = field.startswith('mrz')
        if is_mrz:
            path = self.mrz_font
        elif field == 'id' and (self.font_dir / ID_FONT).exists():
            path = self.font_dir / ID_FONT
        else:
            path = r.choice(self.text_fonts)
        font = self.font(path, size)
        left, top, right, bottom = font.getbbox(text)
        tw, th = right - left, bottom - top
        pad = size  # viền dư để xoay không lộ mép
        w, h = tw + 2 * pad, th + 2 * pad

        mask = Image.new('L', (w, h), 0)
        ImageDraw.Draw(mask).text((pad - left, pad - top), text, font=font, fill=255)
        mask = np.asarray(mask, np.float32)[..., None] / 255
        ink = np.array([r.randint(0, 75)] * 3, np.float32) + [r.uniform(-10, 10) for _ in range(3)]
        alpha = mask * r.uniform(0.75, 1)
        img = self.background(w, h)
        if not is_mrz and r.random() < 0.35:
            img = self.add_label(img, pad, th)
        img = img * (1 - alpha) + ink * alpha

        # Lề quanh chữ: service cắt đúng box YOLO, không nới thêm, nên lề nhỏ và đôi khi lẹm nhẹ.
        m = lambda lo, hi: r.uniform(lo, hi) * th
        x1, x2 = pad - m(0.0, 0.2), pad + tw + m(0.0, 0.2)
        y1, y2 = pad - m(-0.02, 0.12), pad + th + m(-0.02, 0.12)

        # Dòng chữ hơi nghiêng: lệch dọc tối đa ~12% chiều cao chữ giữa hai đầu dòng.
        tilt = 0.06 if is_mrz else 0.12  # MRZ dài và thẻ đã được nắn thẳng
        slope, skew = r.uniform(-tilt, tilt) * th, r.uniform(-0.05, 0.05) * th
        src = np.float32([[x1, y1], [x2, y1 + slope], [x2, y2 + slope + skew], [x1, y2]])
        # Chữ không được bị cắt mất khi nghiêng: nới box theo độ nghiêng.
        extra = max(abs(slope), abs(slope + skew)) * 0.8
        src[:2, 1] -= extra
        src[2:, 1] += extra

        # Chiều cao crop trên ảnh chụp: từ ảnh nhỏ/mờ tới ảnh điện thoại nét.
        out_h = int(round(math.exp(r.uniform(math.log(16), math.log(110)))))
        out_w = max(8, int(round(out_h * (x2 - x1) / (y2 - y1 + 2 * extra) * r.uniform(0.93, 1.07))))
        big = 2
        dst = np.float32([[0, 0], [out_w * big, 0], [out_w * big, out_h * big], [0, out_h * big]])
        img = cv2.warpPerspective(np.clip(img, 0, 255).astype(np.uint8), cv2.getPerspectiveTransform(src, dst),
                                  (out_w * big, out_h * big), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return self.degrade(img)

    def add_label(self, img, pad, th):
        """Nhãn song ngữ màu xanh ngay trên/dưới dòng chữ, lọt một phần vào mép crop như trên thẻ."""
        path = self.font_dir / LABEL_FONT
        if not path.exists():
            return img
        r = self.rng
        h, w = img.shape[:2]
        text, font = r.choice(LABELS), self.font(path, 46)
        _, top, _, bottom = font.getbbox(text)
        gap = r.uniform(0.02, 0.2) * th
        y = pad - gap - bottom if r.random() < 0.5 else pad + th + gap - top
        mask = Image.new('L', (w, h), 0)
        ImageDraw.Draw(mask).text((pad - r.uniform(0, 1) * pad, y), text, font=font, fill=255)
        alpha = np.asarray(mask, np.float32)[..., None] / 255 * r.uniform(0.6, 0.95)
        return img * (1 - alpha) + np.array([35, 85, 130], np.float32) * alpha

    def degrade(self, img):
        r = self.rng
        h, w = img.shape[:2]
        if r.random() < 0.35:
            img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 0.022 * h + 0.3))
        if r.random() < 0.12:
            k = max(3, int(h * 0.07) | 1)
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2] = 1 / k
            rot = cv2.getRotationMatrix2D((k // 2, k // 2), r.uniform(0, 180), 1)
            kernel = cv2.warpAffine(kernel, rot, (k, k))
            img = cv2.filter2D(img, -1, kernel / kernel.sum())
        out = img.astype(np.float32)
        if r.random() < 0.15:  # vệt lóa
            xx = np.arange(w, dtype=np.float32)
            glare = np.exp(-((xx - r.uniform(0, w)) / (r.uniform(0.5, 3) * h)) ** 2)[None, :, None]
            out += (255 - out) * glare * r.uniform(0.2, 0.6)
        out = (out - 128) * r.uniform(0.55, 1.15) + 128 + r.uniform(-50, 20)
        if r.random() < 0.2:  # làm nét quá tay của camera
            out += (out - cv2.GaussianBlur(out, (0, 0), 1.0)) * r.uniform(0.4, 1.2)
        if r.random() < 0.5:
            out += self.nprng.normal(0, r.uniform(1, 9), out.shape)
        return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- ghi file

def model_input(img):
    """Resize như VietOCR gốc: cao 32, rộng tròn bội 10, trong khoảng 32-512."""
    h, w = img.shape[:2]
    new_w = min(512, max(32, math.ceil(int(32 * w / h) / 10) * 10))
    return np.asarray(Image.fromarray(img).resize((new_w, 32), Image.Resampling.LANCZOS))


def save_preview(samples, path):
    font = ImageFont.truetype(str(HERE / 'fonts/ocrb10.otf'), 14)
    sheet = Image.new('RGB', (680, 40 * len(samples) + 8), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (field, image_path) in enumerate(samples):
        img = np.asarray(Image.open(image_path).convert('RGB'))
        draw.text((8, 40 * i + 16), field, font=font, fill='black')
        sheet.paste(Image.fromarray(model_input(img)), (100, 40 * i + 8))
    sheet.save(path)


_renderer = None


def init_worker(font_dir):
    global _renderer
    cv2.setNumThreads(1)  # đã song song theo tiến trình
    _renderer = Renderer(random.Random(0), font_dir)


def render_job(job):
    """Vẽ và ghi một ảnh. Seed riêng từng ảnh nên kết quả không phụ thuộc số tiến trình."""
    path, text, field, seed = job
    rng = random.Random(seed)
    _renderer.reseed(rng)
    img = _renderer.render(text, field)
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 97)])
    if not ok:
        raise RuntimeError(f'Không nén được ảnh cho "{text}"')
    path.write_bytes(buf.tobytes())


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')  # console Windows mặc định không in được tiếng Việt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--num', type=int, default=20000, help='số ảnh train')
    ap.add_argument('--val', type=int, default=1000, help='số ảnh val (chữ không trùng tập train)')
    ap.add_argument('--out', type=Path, default=Path('train_data'))
    ap.add_argument('--font-dir', type=Path, default=Path('C:/Windows/Fonts'))
    ap.add_argument('--hard-words', type=Path, default=HERE / 'hard_words.txt')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    args = ap.parse_args()

    if (args.out / 'images').exists() and any((args.out / 'images').iterdir()):
        sys.exit(f'{args.out} đã có ảnh; chọn --out khác hoặc tự xóa trước.')
    (args.out / 'images').mkdir(parents=True, exist_ok=True)

    vocab = set(yaml.safe_load(BASE_YML.read_text(encoding='utf-8'))['vocab'])
    hard_words = load_lines(args.hard_words) if args.hard_words.exists() else []
    for word in hard_words:
        if set(word) - vocab:
            print(f'Bỏ qua "{word}": ký tự ngoài vocab {sorted(set(word) - vocab)}')
    hard_words = [w for w in hard_words if not set(w) - vocab]

    rng = random.Random(args.seed)
    source = TextSource(rng, hard_words)
    Renderer(random.Random(0), args.font_dir)  # báo lỗi thiếu font ngay từ đầu
    weights = {f: w for f, w in FIELD_WEIGHTS.items() if f != 'hard' or hard_words}

    val_texts, preview, jobs, skipped = set(), {}, [], 0
    for split, total in (('val', args.val), ('train', args.num)):
        # 'hard' và 'misc' chỉ có vài chuỗi nên để hết cho train, tránh lộ nhãn sang val.
        fields = [f for f in weights if split == 'train' or f not in ('hard', 'misc')]
        lines = []
        while len(lines) < total:
            field = rng.choices(fields, [weights[f] for f in fields])[0]
            text = nfc(getattr(source, field)())
            if set(text) - vocab:
                skipped += 1
                continue
            if split == 'val':
                if text in hard_words:
                    continue
                val_texts.add(text)
            elif text in val_texts:
                continue
            name = f'images/{split}_{len(lines):07d}_{field}.jpg'
            jobs.append((args.out / name, text, field, rng.getrandbits(64)))
            lines.append(f'{name}\t{text}\n')
            if split == 'train' and len(preview.setdefault(field, [])) < 4:
                preview[field].append((field, args.out / name))
        with open(args.out / f'annotation_{split}.txt', 'w', encoding='utf-8', newline='\n') as f:
            f.writelines(lines)
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.font_dir,)) as pool:
        for done, _ in enumerate(pool.map(render_job, jobs, chunksize=32), 1):
            if done % 5000 == 0:
                print(f'{done}/{len(jobs)} ảnh', flush=True)
    if preview:
        save_preview([s for f in weights for s in preview.get(f, [])], args.out / 'preview.png')
    print(f'Xong: {args.num} train, {args.val} val tại {args.out}. Bỏ {skipped} chuỗi có ký tự ngoài vocab.')


if __name__ == '__main__':
    main()
