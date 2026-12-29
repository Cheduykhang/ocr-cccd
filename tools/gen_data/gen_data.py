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
import re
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
                 'hard': 5, 'misc': 2, 'iden': 6, 'ethnic': 6, 'highland': 3}
# Trên thẻ: giá trị in Arial thường, số CCCD Arial đậm, MRZ OCR-B. Thêm ít font khác cho đỡ học vẹt.
TEXT_FONTS = ['arial.ttf'] * 17 + ['arialbd.ttf', 'tahoma.ttf', 'segoeui.ttf']
ID_FONT, LABEL_FONT = 'arialbd.ttf', 'arialbi.ttf'
# Màu nền thẻ (RGB): xanh ngọc, xanh nhạt, vàng kem, hồng nhạt.
CARD_COLORS = [(140, 205, 200), (165, 215, 205), (190, 222, 215), (225, 222, 190), (232, 212, 180), (225, 205, 195)]
LABELS = ['Nơi thường trú / Place of residence:', 'Quê quán / Place of origin:', 'Họ và tên / Full name:',
          'Ngày sinh / Date of birth:', 'Giới tính / Sex:', 'Quốc tịch / Nationality:', 'Có giá trị đến:',
          'Đặc điểm nhận dạng / Personal identification:']
# Đặc điểm nhận dạng ở mặt sau CCCD, vd 'Sẹo chấm C:1cm trên sau cánh mũi phải'.
MARKS = ['Nốt ruồi'] * 5 + ['Sẹo chấm'] * 5 + ['Sẹo', 'Sẹo thẳng', 'Sẹo lồi', 'Sẹo lõm', 'Sẹo mổ', 'Bớt', 'Tàn nhang']
MARK_WAYS = ['trên sau', 'trên trước', 'dưới sau', 'dưới trước', 'trên', 'dưới', 'sau', 'trước']
MARK_SPOTS = ['cánh mũi', 'mép', 'đuôi mắt', 'đầu mắt', 'khóe mắt', 'mắt', 'đuôi lông mày', 'đầu lông mày', 'lông mày',
              'đầu mày', 'đuôi mày', 'gò má', 'má', 'dái tai', 'tai', 'thái dương', 'cằm', 'mí mắt', 'khóe miệng', 'cổ']

SURNAMES = ('Nguyễn Trần Lê Phạm Hoàng Huỳnh Phan Vũ Võ Đặng Bùi Đỗ Hồ Ngô Dương Lý Đinh Trịnh Đoàn Mai Lương '
            'Tô Trương Hà Tạ Phùng Quách Thạch Kiều Lò Vàng Giàng Sùng Thào Hạng Lầu Tẩn Chảo Nông Hoàng Bế Ma '
            'Quàng Cà Lường Mùa Cứ Sơn Kim Danh Châu Khổng Nghiêm Ninh Viên Uông Tăng Từ Ứng Triệu Bàn Chu').split()
# Tỉ lệ (%) gần với thực tế; các họ còn lại chia đều phần còn dư để vẫn có mặt nhưng không lấn át.
COMMON_SURNAMES = {'Nguyễn': 31, 'Trần': 11, 'Lê': 9, 'Phạm': 7, 'Hoàng': 4, 'Huỳnh': 4, 'Phan': 4, 'Vũ': 3, 'Võ': 3,
                   'Đặng': 2, 'Bùi': 2, 'Đỗ': 2, 'Hồ': 1.5, 'Ngô': 1.5, 'Dương': 1}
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
    'Thức Thúc Thực Thục Thư', 'Khôi Khởi Khới Khội Khoi', 'Vĩnh Vinh Vính Vịnh Vình', 'Mạnh Manh Mành Mảnh Mãnh',
    'Trượng Trương Trường Trưởng Trướng', 'Lợi Lơi Lới Lời Lội Lôi', 'Lệ Lê Lễ Lề Lế', 'Hợp Hớp Hộp Họp Hóp',
    'Hải Hãi Hài Hại Hai', 'Thảo Thão Thào Thạo Thao', 'Bảo Bão Bào Bạo Bao', 'Thủy Thũy Thùy Thụy Thúy')]
# Tên người dân tộc thiểu số theo cấu trúc từng nhóm: (các họ, các chữ đệm, các tên). '' là không có chữ đệm.
_split = lambda text: [w.strip() for w in text.split('|')]
ETHNIC_GROUPS = [
    # H'Mông
    (_split('Giàng|Thào|Vàng|Sùng|Hạng|Lầu|Mùa|Cứ|Ma|Chang|Hờ|Lừ|Tráng|Sính|Cư|Vừ|Lò|Hầu|Ly|Và|Xồng|Mã|Thò|Cháng'),
     _split('A|A|A|Thị|Thị|Seo|Mí|Bá|Chứ|Nhè|Y|Láo|Văn'),
     _split('Páo|Mỷ|Chứ|Dợ|Sình|Pháng|Dí|Sáu|Của|Tủa|Chống|Lềnh|Dế|Súa|Pàng|Vư|Nhà|Sử|Cở|Lử|Lềnh|Giống|Say|Phử|Chú|Thắng|'
            'Dính|Mẩy|Dúa|Mỵ|Sài|Chá|Ký|Tính|Sầu|Khua|Mảy|Pó|Lỳ|Xá|Vảng|Cáng|Hử|Máy|Dở|Xuấn')),
    # Dao, Hà Nhì, Giáy
    (_split('Tẩn|Chảo|Phàn|Lý|Bàn|Triệu|Đặng|Lò|Phùng|Chu|Sừng|Vù|Pờ|Khoàng|Lù|Vùi|Hoàng|Tẩn'),
     _split('Láo|Mùi|Duần|Sành|Dào|Phù|Mẩy|Tả|Chòi|Lở|Xe|Gì|Go|Seo|Phủ|Vần|Chìn|Sài|Kiềm|Ông'),
     _split('Tả|Pham|Khé|Kinh|Lở|San|Mẩy|Sếnh|Phấu|Chẳn|Nhàn|Vạng|Ú|Chiêu|Quẩy|Khoàn|Tịnh|Pú|Xá|Xó|Hừ|Chừ|Giá|Díu|Cáo|Pao|Liều|Chài')),
    # Thái, Tày, Nùng, Mường
    (_split('Lò|Quàng|Cà|Lường|Tòng|Vì|Hà|Cầm|Bạc|Điêu|Lù|Nông|Bế|Hoàng|Lộc|Vi|Lục|Ma|Triệu|Đàm|Nguyễn|Bùi|Quách|Lèo|Hoàng|Mè|Ngần|Lô|Lữ|Kha'),
     _split('Văn|Văn|Văn|Thị|Thị|Thị|Đình|Thanh|Minh|Thế'),
     _split('Pâng|Hặc|Dèn|Ín|Pọm|Ún|Xôm|Panh|Inh|Phanh|Tướng|Hặc|Biên|Pánh|Chựa|Ơn|Hịa|Pản|Pỏm|Lả|Ỏm|Yêu|Dọn|Thiên|Nọi|Chiêm|Slì|Dìn|'
            'Coóng|Phẩy|Nhình|Sẩm|Khằm|Dỉn|Thim|Bủn|Ngoan|Tẩu|Viển|Sơi|Xuyến|Liểm|Diện|Hoản|Tiện')),
    # Ê Đê, M'Nông: Y (nam), H' (nữ) đứng trước, họ đứng cuối (đảo vị trí ở ethnic_person)
    (_split("Y|Y|H'|H'|H'|H"),
     _split('Blim|Thuyên|Len|Nguyệt|Bhiông|Djuê|Krai|Wing|Bliu|Khăm|Nuel|Hoan|Kuốp|Dhăm|Suê|Jŭn|Mrang|Yer|Phiên|Đim|Bung|Jút|Tlam|'
            'Wer|Lui|Blơn|Ruê|Kiều|Trinh|Ngân|Diêm|Quyên|Thương|Bia|Mai|Rơi|Nhiên|Đoan|Luyn|Ngoan|Sen|Hạnh|Loan'.replace('Jŭn|', '')),
     _split('Niê|Êban|Mlô|Kbuôr|Byă|Ksơr|Ayun|Kđăm|Knul|Hđơk|Adrơng|Buôn Yă|Buôn Krông|Niê Kđăm|Hmok|Bkrông|Mjâo|Hwing|Ktla|Êñuôl|'
            'Kpơr|Arul|Bdap|Rlưk|Bing|Bya|Kriêng|Ndu|Rchăm|Liêng Hót'.replace('Êñuôl|', 'Ênuôl|'))),
    # Gia Rai, Ba Na, Xơ Đăng
    (_split('Rơ Châm|Rơ Mah|Siu|Ksor|Kpă|Rmah|Nay|Kpuih|Rah Lan|Hiao|Ksor|Puih|Rơ Lan|Đinh|Rcom|Ayun|A|A|Y|Y'),
     _split("|||H'|H'|Thị|Văn|"),
     _split('Hlui|Bia|Phước|Tâm|Hyưh|Blưnh|Lan|Thưk|Chơn|Hmrik|Djoan|Alê|Jú|Blôi|Thoan|Nhiên|Khưh|Glơh|Pơi|Byin|Huệ|Bích|Khiêm|Thiu|'
            'Phiơi|Nghĩa|Thảo|Blông|Hrit|Mơ|Khải|Đen|Phyưn|Klơng|Ngơi|Thik|Lưr|Bơm|Djrang|Tơn|Hnun')),
    # Cơ Ho, Chu Ru, Mạ
    (_split("K'|K'|Ka|Ka|Kơ Să|Cil|Lơ Mu|Kra Jăn|Liêng Hót|Bon Tô|Đa Gout|Rơ Ông|Pang Ting|Bon Niêng|Lơ Mu|Cil Múp|Liêng Jrang|Ndu|Ma|Ya|Tou Prong|Da Cat"),
     _split("||||Ha|Ha|K'|Sa|Ka"),
     _split('Brôi|Brèo|Să|Thuyên|Giang|Liêng|Nga|Kar|Brếu|Dệp|Nhọi|Duyên|Hẹn|Phượng|Póh|Mbrẹ|Win|Tham|Krang|Đoan|Loan|Brẽ|Tuấn|Nhẹp|Hoàng|Dương|Bốt|Lộc|Ẻo|Glẽ|Vẻ|Srai')),
    # Cơ Tu, Bru, Tà Ôi, Giẻ Triêng, Co, Hrê, Raglai
    (_split('Alăng|Zơrâm|Blúp|Bríu|Coor|Arất|Pơloong|Bhling|Bnướch|Tơ Ngôl|Hôih|Riah|Hồ|Kăn|Pinăng|Chamaléa|Katơr|Đinh|Phạm|Zơ Râm|'
            'Bhnướch|Hiên|Kring|Lê|Ta Dur|Mang|Cao|Pi Năng|Cha Ma Léa|Ka Tơr|Tà Yên|Hồ Văn'),
     _split('Thị|Thị|Thị|Văn|Văn||||A'),
     _split('Nhuân|Buôn|Liếc|Nghệ|Blúi|Rể|Nhấp|Đhớ|Bhuốch|Xưng|Crói|Nghêl|Avô|Tréo|Lơi|Khuyên|Sính|Thủy|Xôn|Kiếu|Mới|Đêl|Ngói|Tiên|'
            'Dếch|Bhríu|Hon|Bảy|Vẽ|Trố|Pưn|Cươi|Rối|Chiến|Tín|Ớ|Ngước|Lữu|Rẻo|Thiết')),
    # Khmer, Chăm
    (_split('Thạch|Sơn|Kim|Danh|Chau|Néang|Lâm|Trà|Lý|Châu|Neáng|Tiên|Trượng|Bá|Quảng|Đàng|Thập|Lưu|Hứa|Kiều|Báo|Đạo|Từ|Huỳnh|Thành|Dụng|Lộ'),
     _split('Thị|Thị|Sóc|Sà|Sô|Ngọc|Thành|Sa|Na|Chanh|Văn||Minh|Trung|Xuân'),
     _split('Rây|Phia|Kha|Phơn|Sang|Rinh|Khêl|Rươne|Thia|Sết|Phol|Thươne|Som Nang|Đa Ra|Sô Phal|Khuôl|Chênh|Si Phone|Hên|Oanh Na|Khâu|'
            'Oanh|Phi Rum|Ry Na|Ươl|Hiên|Thiệu|Hạnh|Dậm|Thuận|Mỗ|Hiển|Nhuận|Sử|Đại|Ngụy|Khoan|Tẩn|Lãm|Ni|Rết|Vonl')),
]
# Tỉnh có nhiều địa danh dân tộc và dấu hiệu nhận ra các địa danh đó.
HIGHLAND_CODES = {'002', '004', '006', '010', '011', '012', '014', '015', '020', '046', '049', '051', '058', '062', '064',
                  '066', '067', '068'}
HIGHLAND_RE = re.compile(r"\b(Ea|Cư|Ia|Chư|Đắk|Đăk|Đắc|Krông|Dliê|Kon|Đạ|Đưng|Lát|Tà|Nậm|Pa|Tả|Sín|Lùng|Huổi|Mường|Pú|Phìn|Lũng|"
                         r"Xín|Hua|Mù|Púng|Chế|Bản|A|Sán|Pờ|Nà|Khâu|Sà|Mo|Ngọk|Rờ|Pô|Ya|Lơ|Hồ Thầu|Tủa|Sủng|Thài)\b|'|[wWjJzfF]")
HIGHLAND_HAMLETS = ('Buôn Kuốp|Buôn Dhăm|Buôn Kô Tam|Buôn Hra Ea Tlă|Buôn Ea Mtă|Buôn Trấp|Buôn Cuôr Đăng|Buôn Akô Dhông|'
                    "Buôn Drai Si|Buôn Tơng Jú|Buôn Mhăng|Buôn Alê A|Buôn Ko Siêr|Bon Bu Boong|Bon Đắk R'Moan|Bon Pi Nao|"
                    "Bon Bu Prâng|Bon Jang Plei|Plei Mơ Nú|Plei Rbai|Plei Ku Roh|Làng Pleiku Bai|Làng Kte Kơn|Làng Bok Rei|"
                    'Làng Mook Đen|Làng Ngol Tả|Làng Dăng|Làng Kép Ram|Thôn Kon Rờ Bàng|Thôn Đăk Rô Gia|Thôn Kon Hra Chót|'
                    "Thôn Đạ Nghịt|Thôn Măng Lin|Thôn K' Rèn|Thôn Đạ Ra Hoa|Bản Huổi Só|Bản Nậm Pồ|Bản Hua Ngài|Bản Pá Vạt|"
                    'Bản Tả Phìn|Bản Sín Chải|Bản Lùng Thàng|Bản Nà Tấu|Bản Phiêng Lơi|Bản Pú Nhung|Bản Tìa Dình|Bản Háng Lìa|'
                    'Thôn Lũng Cẩm|Thôn Sủng Là|Thôn Khâu Vai|Thôn Séo Lủng|Thôn Thèn Pả|Thôn Mã Pì Lèng|Thôn Nà Phặc|Xóm Pác Bó|'
                    'Xóm Lũng Vài|Xóm Khuổi Ky|Xóm Phja Đén|Thôn Tà Chải|Thôn Sâu Chua|Thôn Cát Cát|Thôn Lao Chải|Thôn Ý Linh Hồ|'
                    "Thôn A Roàng|Thôn A Ka|Thôn Pa Hy|Thôn A Đeeng Par Lieng|Thôn Bhơ Hôồng|Thôn Pơ Ning|Thôn Tr'Hy|Thôn Ch'Nốc|"
                    'Ấp Sóc Chùa|Ấp Phnôm Pi|Ấp Sóc Ruộng|Ấp Trà Kháo|Ấp Bưng Cốc|Ấp Tắc Gồng|Ấp Ô Tà Sóc|Ấp Bãi Xào Chót').split('|')

HAMLETS = ['Buôn', 'Thôn', 'Bản', 'Ấp', 'Xóm', 'Tổ', 'Khu Phố', 'Làng', 'Khóm', 'Đội', 'Tổ Dân Phố', 'Số Nhà']
HAMLET_NAMES = ('Ea Tiêu|Ea Kmar|Cư Êbur|Krông Ana|Ea Bông|Kniết|Tơng Jú|Akŏ Dhông|Êga|Jù|Mduk|Ea Sah|Pốk|Kõm|'
                'Plei Ốp|Nà Phặc|Pác Bó|Tả Phìn|Lũng Vài|Sín Chải|Huổi Só|Nậm Cắn|Phú Thượng|Đông Thành|Vĩnh Lộc|'
                'Hòa Bình|Tân Lập|Trung Tâm|Đoàn Kết|Quyết Thắng|Mỹ Hưng|Thạnh Phú|Bình Đẳng').split('|')
STREETS = ('Nguyễn Huệ|Lê Lợi|Trần Hưng Đạo|Phan Đình Phùng|Nguyễn Thị Minh Khai|Cách Mạng Tháng Tám|Lý Thường Kiệt|'
           'Hoàng Quốc Việt|Điện Biên Phủ|Nguyễn Hữu Thọ|Võ Văn Kiệt|Huỳnh Tấn Phát|Tôn Đức Thắng|Quốc Lộ 1A').split('|')
UNIT_PREFIXES = ('Thành phố ', 'Thị trấn ', 'Thị xã ', 'Phường ', 'Quận ', 'Huyện ', 'Tỉnh ', 'Xã ')


ABBREVIATIONS = {'Thị trấn ': ['TT. ', 'TT ', 'TT.'], 'Thành phố ': ['TP. ', 'TP ', 'TP.'], 'Thị xã ': ['TX. ', 'TX '],
                 'Phường ': ['P. ', 'P.'], 'Quận ': ['Q. ', 'Q.']}


# 'Hoà' -> 'Hòa', 'Thuỷ' -> 'Thủy': kiểu đặt dấu thường gặp trên thẻ. Bỏ qua 'Quý', 'Quỳ'.
_NEW_TONE = {a + b: c + d for a, bs, cs, d in (('o', 'àáảãạ', 'òóỏõọ', 'a'), ('o', 'èéẻẽẹ', 'òóỏõọ', 'e'),
                                               ('u', 'ỳýỷỹỵ', 'ùúủũụ', 'y')) for b, c in zip(bs, cs)}
_NEW_TONE_RE = re.compile(r'(?<![qQ])(' + '|'.join(_NEW_TONE) + r')(?!\w)')


def old_tone_style(text):
    return _NEW_TONE_RE.sub(lambda m: _NEW_TONE[m.group()], text)


def to_label(text):
    """Nhãn luôn có dấu cách sau phẩy, kể cả khi chữ in trên ảnh dính liền ('Đô Thành,Phường 4')."""
    return re.sub(r',(?=[^\s\d])|(?<!\d),(?=\d)', ', ', text)  # giữ nguyên số thập phân '1,5cm'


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

    def surname(self):
        roll = self.rng.random() * 100
        for name, share in COMMON_SURNAMES.items():
            roll -= share
            if roll < 0:
                return name
        return self.rng.choice(SURNAMES)

    def person(self):
        r = self.rng
        if r.random() < 0.1:
            return self.ethnic_person()
        else:
            given = r.choice(GIVENS)
            if r.random() < 0.35:
                group = r.choice(TONE_GROUPS)
                given = group[0] if r.random() < 0.5 else r.choice(group[1:])
            words = [self.surname()] + r.sample(MIDDLES, r.choice([0, 1, 1, 1, 2])) + [given]
        return nfc(' '.join(words))

    def ethnic_person(self):
        r = self.rng
        surnames, middles, givens = r.choice(ETHNIC_GROUPS)
        first, middle, last = r.choice(surnames), r.choice(middles), r.choice(givens)
        # Khoảng một phần năm mang tên phổ thông, như trên thẻ thật.
        if r.random() < 0.2 and not first.startswith(('Y', 'H')):
            last = r.choice(GIVENS)
        return nfc(f'{first} {middle} {last}')

    def ethnic(self):
        return self.ethnic_person().upper()

    def highland(self):
        """Địa danh vùng dân tộc: thôn/buôn/bản, hoặc xã, huyện, tỉnh."""
        r = self.rng
        if r.random() < 0.35:
            return r.choice(HIGHLAND_HAMLETS) + r.choice(['', '', '', f' {r.randint(1, 9)}'])
        rows = [p for p in self.places['old'] if p[1] in HIGHLAND_CODES and HIGHLAND_RE.search(p[2])]
        _, _, ward, district, province = r.choice(rows)
        text = ', '.join(old_tone_style(self.unit(u)) for u in (ward, district, province))
        return self.wrap(text, 41, 41)[0].rstrip(',')

    def name(self):
        return self.person().upper()

    def unit(self, name):
        """Tên đơn vị như in trên thẻ: thường bỏ cấp, có khi viết tắt (TT., TP) hoặc viết đủ."""
        r = self.rng
        for prefix, shorts in ABBREVIATIONS.items():
            if name.startswith(prefix):
                roll = r.random()
                if roll < 0.25:
                    return r.choice(shorts) + name[len(prefix):]
                if roll < 0.5:
                    return name
        return short_unit(name) if r.random() < 0.9 else name

    def house_number(self):
        r = self.rng
        n = lambda hi: r.randint(1, hi)
        return r.choice([
            lambda: str(n(999)), lambda: f"{n(400)}{r.choice('ABCD')}", lambda: f'{n(400)}/{n(99)}',
            lambda: f"{n(400)}/{n(60)}/{n(30)}{r.choice(['', '', 'A', 'B'])}", lambda: f'{n(900)}/{n(60)}/{n(30)}/{n(20)}',
            lambda: f"{r.choice('ABCDEFG')}{n(20)}/{n(60)}{r.choice(['', 'A', 'D'])}", lambda: f'Số {n(400)}',
            lambda: f'Số Nhà {n(400)}', lambda: f'Số {n(90)} Ngõ {n(400)}', lambda: f'Số {n(50)} Ngách {n(60)} Ngõ {n(400)}',
            lambda: f'{n(50)} Ngách {n(400)}/{n(30)}', lambda: f'{n(200)} Hẻm {n(90)}'])()

    def detail(self):
        """Phần thôn/ấp/số nhà/chung cư, gồm cả các kiểu viết tắt gặp trên thẻ thật."""
        r = self.rng
        roll = r.random()
        if roll < 0.3:
            street = r.choice(STREETS)
            if r.random() < 0.12:  # 'Huỳnh Tấn Phát' -> 'H.Tấn Phát'
                first, _, rest = street.partition(' ')
                street = f'{first[0]}.{rest}'
            text = f"{self.house_number()}{r.choice([' ', ' ', ' ', ', ', ''])}{street}"
        elif roll < 0.38:
            flat = r.choice([f"{r.choice('ABCDEH')}{r.randint(1, 25)}.{r.randint(1, 30):02d}",
                             f"{r.choice('ABC')}-{r.randint(1, 30)}-{r.randint(1, 20):02d}",
                             f"{r.randint(101, 3520)} Ct{r.randint(1, 9)}{r.choice(['', 'A', 'b', 'c'])}",
                             f"{r.randint(1, 400)} Lô {r.choice('ABCD')}"])
            text = f"{flat} {r.choice(['C/C', 'C/c', 'c/c', 'CC', 'Chung Cư', 'C/Xá', 'Cư Xá'])} {r.choice(HAMLET_NAMES)}"
        else:
            prefix = 'Ấp' if r.random() < 0.2 else r.choice(HAMLETS)
            if prefix in ('Tổ', 'Đội', 'Tổ Dân Phố', 'Số Nhà') or r.random() < 0.3:
                number = r.randint(1, 120)
                text = f"{prefix} {f'{number:02d}' if r.random() < 0.15 else number}{r.choice([''] * 8 + ['A', 'B'])}"
            else:
                text = f"{prefix} {r.choice(HAMLET_NAMES)}{r.choice([''] * 4 + [f' {r.randint(1, 12)}'])}"
        if r.random() < 0.22:
            k = r.randint(1, 15)
            text += r.choice([', ', ', ', ' ', ' - ']) + r.choice(
                [f'KP{k}', f'KP {k}', f'Khu Phố {k}', f'Khu phố {k}', f'Khu {k}', f'K{k}', f'Tổ {k}', f'Ấp {k}', f'Thôn {k}',
                 f'Khối {k}', f'TDP {k}'])
        text = text.replace('Tổ Dân Phố', r.choice(['Tổ Dân Phố', 'Tổ Dân Phố', 'Tổ dân phố', 'TDP', 'Tdp']))
        if r.random() < 0.03:
            text = text.upper()
        return text

    def units(self):
        """Xã, huyện, tỉnh."""
        r = self.rng
        kind = 'old' if r.random() < 0.65 else 'new'
        key = r.choice([k for k in self.by_province if k[0] == kind])
        _, _, ward, district, province = r.choice(self.by_province[key])
        units = [self.unit(u) for u in (ward, district, province) if u]
        if r.random() < 0.88:
            units = [old_tone_style(u) for u in units]
        for i, u in enumerate(units):
            m = re.fullmatch(r'(Phường|Quận) (\d+)', u)
            if m:
                number = int(m[2])
                units[i] = r.choice([u, u, f'{m[1]} {number:02d}', f'{m[1][0]}{number}', f'{m[1][0]}. {number}',
                                     f'{m[1][0]}.{number}'])
        if units[-1] == 'Hồ Chí Minh' and r.random() < 0.7:
            units[-1] = r.choice(['TP.Hồ Chí Minh', 'Tp Hồ Chí Minh', 'TP. Hồ Chí Minh', 'TP. Hồ Chí Minh', 'TP. HCM', 'TP.HCM'])
        return units

    def address(self):
        """
        Một dòng của địa chỉ. Trên thẻ, dòng đầu ngắn (nằm sau nhãn), phần còn lại xuống dòng dưới;
        địa chỉ dài thì ngắt giữa cụm từ nên một dòng có thể bắt đầu hoặc kết thúc dở dang.
        """
        r = self.rng
        units = self.units()
        roll = r.random()
        if roll < 0.4:  # quê quán, nơi sinh, hoặc dòng 2 của nơi thường trú
            text = ', '.join(units)
        elif roll < 0.48:
            text = ', '.join(units[-2:])
        elif roll < 0.68:
            text = self.detail()
            if len(text) > 24:
                text = self.wrap(text, 24)[0]
        else:
            text = r.choice(self.wrap(', '.join([self.detail()] + units), r.randint(11, 24)))
        if len(text) > 41:
            text = self.wrap(text, 41, 41)[0]
        # Hiếm (khoảng 2% dòng trên thẻ thật) và chỉ ở địa chỉ dài có số nhà/chung cư: phẩy in dính liền chữ sau.
        if roll >= 0.68 and r.random() < 0.08:
            text = text.replace(', ', ',') if r.random() < 0.35 else text.replace(', ', ',', 1)
        # Dấu phẩy cuối dòng có khi được in, có khi không.
        return text if r.random() < 0.35 or not text.endswith(',') else text.rstrip(',')

    @staticmethod
    def wrap(text, first, other=41):
        lines, line = [], ''
        for word in text.split(' '):
            limit = first if not lines else other
            if line and len(line) + 1 + len(word) > limit:
                lines.append(line)
                line = word
            else:
                line = f'{line} {word}'.strip()
        return lines + [line]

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


    def iden(self):
        r = self.rng
        size = r.choice(['1', '2', '3', '4', '5', '0,5', '1,5', '2,5']) + 'cm'
        gap = r.choice([':', ':', ':', ': '])
        side = r.choice(['trái', 'phải'])
        if r.random() < 0.35:  # không ghi khoảng cách: 'Nốt ruồi ngay đầu lông mày trái'
            way = r.choice(['ngay', 'ngay', 'ngay', 'ngay dưới', 'ngay trên', 'ở', 'giữa', 'dưới', 'trên', 'sau', 'trước'])
            text = f'{r.choice(MARKS)} {way} {r.choice(MARK_SPOTS)} {side}'
            return r.choice(self.wrap(text, 34, 34))
        text = f"{r.choice(MARKS)} C{gap}{size} {r.choice(MARK_WAYS)} {r.choice(MARK_SPOTS)} {side}"
        # Trên thẻ, câu dài xuống dòng sau khoảng 30 ký tự và service đọc từng dòng.
        return r.choice(self.wrap(text, 30, 30))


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
        top_margin = 0.25 if is_mrz else 0.12
        x1, x2 = pad - m(0.0, 0.2), pad + tw + m(0.0, 0.2)
        y1, y2 = pad - m(-0.02, top_margin), pad + th + m(-0.02, top_margin)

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
        if r.random() < 0.45:
            img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 0.028 * h + 0.3))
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
    ap.add_argument('--fields', nargs='+', choices=list(FIELD_WEIGHTS), help='chỉ sinh các loại chữ này, vd --fields iden')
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
    weights = {f: w for f, w in FIELD_WEIGHTS.items()
               if (f != 'hard' or hard_words) and (not args.fields or f in args.fields)}
    if args.val and not set(weights) - {'hard', 'misc'}:
        sys.exit("'hard' và 'misc' chỉ dùng cho train; thêm --val 0.")

    val_texts, preview, jobs, skipped = set(), {}, [], 0
    for split, total in (('val', args.val), ('train', args.num)):
        # 'hard' và 'misc' chỉ có vài chuỗi nên để hết cho train, tránh lộ nhãn sang val.
        fields = [f for f in weights if split == 'train' or f not in ('hard', 'misc')]
        lines = []
        while len(lines) < total:
            field = rng.choices(fields, [weights[f] for f in fields])[0]
            text = nfc(getattr(source, field)())
            label = to_label(text)
            if set(text) - vocab:
                skipped += 1
                continue
            if split == 'val':
                if text in hard_words:
                    continue
                val_texts.add(label)
            elif label in val_texts:
                continue
            name = f'images/{split}_{len(lines):07d}_{field}.jpg'
            jobs.append((args.out / name, text, field, rng.getrandbits(64)))
            lines.append(f'{name}\t{label}\n')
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
