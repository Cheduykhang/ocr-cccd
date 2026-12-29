import numpy as np
from typing import Tuple, List, Optional, Dict, Any, Union
from PIL import Image
import cv2
import time
import concurrent.futures
from contextvars import copy_context
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))
from yoloOnnxModule.prediction import YOLOv11OnnxRuntime
from vietocrOnnxModule.tool.translate import translate_onnx, process_input
from configs import settings
from utils import (
    validate_image_quality,
    validate_and_crop_card,
    map_text2card,
    correct_image_orientation,
    ensure_valid_id,
    is_valid_mrz_line1,
    looks_like_mrz_line1,
    merge_mrz_line1_halves,
    CCCD_PROVINCE_CODES
)
from qr_decoder import (
    QRDecoder,
    is_cc_qr,
    is_cccd_qr,
    parse_cc_qr_details,
    parse_cc_qr_id,
    parse_cccd_qr_details
)
from src.logger import logger
from exceptions import CardDetectionError, BadCaptureError, TextRegionDetectError, TextExtractError, BadBoxError

class IdCardOCRService:
    """Service for processing ID card images using YOLOv11 OBB, PaddleOCR and VietOCR."""
    
    # Card class definitions
    CLASS_CARD_NAMES = settings.CLASS_NAMES
    CLASS_FIELD_NAME = settings.FIELD_CLASS
    
    def __init__(
        self,
        yolo_4cornercarddet_model: YOLOv11OnnxRuntime,
        yolo_textregiondet_model: Dict[str, YOLOv11OnnxRuntime],
        vietocr_rec_model: Tuple,
        qr_decoder: Optional[QRDecoder] = None
    ):
        """Initialize the ID card OCR service.

        Args:
            yolo_4cornercarddet_model: YOLOv11 for detection corner and card.
            yolo_textregiondet_model: Dictionary of YOLO models for text region detection.
            paddle_imgrec_model: PaddleOCR model for text recognition.
            vietocr_rec_model: VietOCR model for text recognition.
            qr_decoder: Bộ giải mã QR (CC mặt sau, CCCD gắn chip mặt trước); None thì chỉ dùng OCR và MRZ.
        """
        self.cornercarddet_model = yolo_4cornercarddet_model
        self.textregiondet_model = yolo_textregiondet_model
        self.rec_model = vietocr_rec_model[0]
        self.vocab = vietocr_rec_model[1]
        self.vietocr_cf = vietocr_rec_model[2]
        self.qr_decoder = qr_decoder

        # Initialize thread pool for parallel processing
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    def _predict_card(self, image: Image.Image) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Detect and crop the card in the image using YOLOv11 OBB.

        Args:
            image: Input image in PIL format.

        Returns:
            Tuple containing the cropped image (if any) and prediction information.
        """
        try:
            # Convert PIL image to numpy array once
            image_np = np.array(image) # PIL read image under format RGB yet, not need convert to RGB
            # image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
            # print(image_np[:5,:5,:])
            
            # Use batched inference with optimized settings
            inference_config = settings.yolo_4cornercarddet_configs["inference"]
            
            # Run YOLOv11 inference
            results = self.cornercarddet_model.predict(image_np, inference_config)
            # Access results
            boxes_xyxy = results['boxes_xyxy_original']  # [x1, y1, x2, y2] format
            boxes_xywh = results['boxes_xywh_original']  # [x, y, w, h] format
            scores = results['scores']
            class_ids = results['class_ids']
            # Pass in the original image and boxes corresponding it to crop the card on the original image.
            cropped_image, card_type_name, card_type_conf, card_matrix = validate_and_crop_card(boxes_xywh, scores, class_ids, image_np)
            # Clean up tensors and variables immediately
            del boxes_xywh, scores, class_ids, boxes_xyxy
            return cropped_image, {
                "class": card_type_name,
                "confidence": float(card_type_conf),
                # Để cắt QR thẳng từ ảnh gốc (nét hơn cắt từ ảnh thẻ đã warp).
                "image": image_np,
                "card_matrix": card_matrix
            }

        except Exception as e:
            logger.error(f"Error predicting card: {str(e)}")
            raise CardDetectionError(f"Error predicting card: {str(e)}")
            # return None, {"error": f"Card prediction failed: {str(e)}"}

    def _detect_textregion(self, cropped_image: np.ndarray, required_type: str) -> List[Dict[str, Any]]:
        """Detect and classify text regions in the cropped image.

        Args:
            cropped_image: Cropped image as a numpy array.
            required_type: Type of card ("cccd" or "cc").

        Returns:
            List of dictionaries containing field, text region, score, and y_min.
        """
        # Use optimized inference settings
        inference_config = settings.yolo_textregiondet_configs[required_type]['inference']
        
        fieldname_textregion_score = []
        
        try:
            # Run YOLOv11 inference
            results = self.textregiondet_model[required_type].predict(cropped_image, inference_config)

            boxes_xyxy = results['boxes_xyxy_original']
            boxes_xywh = results['boxes_xywh_original']
            scores = results['scores']
            classes = results['class_ids']

            detected_fields = [self.CLASS_FIELD_NAME[required_type][int(cls)] for cls in classes]
            logger.info(f"Detected fields: {detected_fields}")

            # Process all detected regions at once
            for j, box in enumerate(boxes_xyxy):
                x_min, y_min, x_max, y_max = map(int, box)
                # Ensure coordinates are within bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(cropped_image.shape[1], x_max)
                y_max = min(cropped_image.shape[0], y_max)
                
                # Skip invalid regions
                if x_min >= x_max or y_min >= y_max:
                    logger.warning(f"Skipping invalid text region: {x_min},{y_min},{x_max},{y_max}")
                    continue
                    
                str_cls = self.CLASS_FIELD_NAME[required_type][classes[j]]
                textregion_img = cropped_image[y_min:y_max, x_min:x_max]
                
                region = {
                    'field': str_cls,
                    'text_region': textregion_img, # np.array
                    'score': scores[j],
                    'y_min': y_min,
                    'box': (x_min, y_min, x_max, y_max)
                }
                if str_cls == 'mrz':
                    # Bản nới rộng 2 bên để đọc lại khi cần (xem _reread_mrz_line1).
                    region['text_region_padded'] = self._pad_mrz_region(cropped_image, x_min, y_min, x_max, y_max)
                fieldname_textregion_score.append(region)
            
            # Clean up tensors for this result
            del boxes_xyxy, boxes_xywh, scores, classes, cropped_image

        except Exception as e:
            logger.error(f"Error in text region detection: {str(e)}")
            raise TextRegionDetectError(f"Error in text region detection: {str(e)}")

        return fieldname_textregion_score

    def _recognize(self, region_bgr: np.ndarray) -> str:
        """OCR một vùng chữ (ảnh BGR) bằng VietOCR."""
        cropped_img = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
        img = process_input(cropped_img, self.vietocr_cf['dataset']['image_height'],
                            self.vietocr_cf['dataset']['image_min_width'], self.vietocr_cf['dataset']['image_max_width'])
        return self.vocab.decode(translate_onnx(img, self.rec_model)[0].tolist())

    # Vị trí cắt (tỉ lệ theo chiều rộng vùng MRZ) cho nửa trái / nửa phải khi đọc lại dòng 1.
    # Dòng 1 có 30 ký tự: nửa trái ~ 'IDVNM' + D + c1 + 2 số mã tỉnh, nửa phải ~ c1 + P + D + '<<' + c2;
    # chồng lấn ~4-6 ký tự để ghép. Thử lần lượt, dừng ở cặp đầu tiên ghép được.
    MRZ_LINE1_SPLITS = ((0.58, 0.42), (0.62, 0.38))
    # Nới mỗi bên vùng MRZ theo tỉ lệ chiều rộng (~1.5 ký tự / 30) khi đọc lại: box YOLO sát chữ
    # làm ký tự cuối dòng (check digit) nằm ngay mép ảnh và hay bị đọc sai ('<<2' thành '<<4').
    MRZ_REREAD_PAD_RATIO = 0.05

    def _pad_mrz_region(self, card: np.ndarray, x_min: int, y_min: int, x_max: int, y_max: int) -> np.ndarray:
        """Cắt lại vùng MRZ nới rộng 2 bên; phần vượt ra ngoài ảnh thẻ thì lặp lại pixel mép."""
        pad = max(1, int(round((x_max - x_min) * self.MRZ_REREAD_PAD_RATIO)))
        left, right = max(0, x_min - pad), min(card.shape[1], x_max + pad)
        region = card[y_min:y_max, left:right]
        missing_left, missing_right = pad - (x_min - left), pad - (right - x_max)
        if missing_left > 0 or missing_right > 0:
            region = cv2.copyMakeBorder(region, 0, 0, max(0, missing_left), max(0, missing_right),
                                        cv2.BORDER_REPLICATE)
        return region

    def _reread_mrz_line1(self, region_bgr: np.ndarray, padded_bgr: Optional[np.ndarray], text: str) -> str:
        """
        Đọc lại vùng MRZ dòng 1 khi bản đọc cả dòng không tự nhất quán (rơi ký tự, sai check digit).
        Thử lần lượt: cả dòng trên bản nới rộng 2 bên, rồi 2 nửa chồng lấn trên bản gốc và bản nới
        rộng. Chỉ thay khi kết quả qua is_valid_mrz_line1; ngược lại giữ nguyên bản cũ để
        validate_mrz_id xử lý như trước.
        """
        if not looks_like_mrz_line1(text) or is_valid_mrz_line1(text):
            return text
        try:
            if padded_bgr is not None:
                full = self._recognize(padded_bgr)
                logger.debug(f"MRZ line 1 padded full-line read: {full}")
                if is_valid_mrz_line1(full):
                    logger.info("MRZ line 1 re-read from padded crop")
                    return full
            crops = [('tight', region_bgr)] + ([('padded', padded_bgr)] if padded_bgr is not None else [])
            for crop_name, crop in crops:
                width = crop.shape[1]
                for left_end, right_start in self.MRZ_LINE1_SPLITS:
                    left = self._recognize(crop[:, :int(width * left_end)])
                    right = self._recognize(crop[:, int(width * right_start):])
                    merged = merge_mrz_line1_halves(left, right)
                    logger.debug(f"MRZ line 1 {crop_name} halves at {left_end}/{right_start}: {left} | {right}")
                    if merged:
                        logger.info(f"MRZ line 1 re-read from {crop_name} split crop ({left_end}/{right_start})")
                        return merged
        except Exception as e:
            logger.warning(f"MRZ line 1 re-read failed: {e}")
            return text
        logger.info("MRZ line 1 re-read did not give a consistent line; keeping the full-line reading")
        return text

    def _extract_text_region(self, region_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract text from a single region using VietOCR.
        
        Args:
            region_data: Dictionary containing field data and image region.
            required_type: Type of card ("cccd" or "cc").
            
        Returns:
            Dictionary with field name, extracted text and metadata.
        """
        str_cls = region_data['field']
        y_min = region_data['y_min']
        score = region_data['score']
        
        try:
            vietocr_text = self._recognize(region_data['text_region'])
            logger.info(f"Extracted text for field {str_cls}: {vietocr_text}")
            if str_cls == 'mrz':
                vietocr_text = self._reread_mrz_line1(
                    region_data['text_region'], region_data.get('text_region_padded'), vietocr_text)
            return {
                'field_name': str_cls,
                'text': vietocr_text,
                'y_min': y_min,
                'score': score
            }
        except Exception as e:
            logger.error(f"Error extracting text for field {str_cls}: {e}")
            return {
                'field_name': str_cls,
                'text': '',
                'y_min': y_min,
                'score': 0.0,
                'error': str(e)
            }
    def _extract_text(self, fieldname_textregion_score: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Extract text from detected regions using VietOCR with parallel processing.
 
        Args:
            fieldname_textregion_score: List of detected text regions with metadata.
            required_type: Type of card ("cccd" or "cc").
 
        Returns:
            Dictionary mapping field names to extracted text and metadata.
        """
        try:
            if not fieldname_textregion_score:
                logger.warning("No text regions to extract")
                return {}
           
            face_qr_img = {}
            # Use parallel processing for text extraction
            futures = []
            for region_data in fieldname_textregion_score:
                if region_data['field'] not in ['face', 'qr']:
                    futures.append(
                        self.executor.submit(
                            copy_context().run,
                            self._extract_text_region,
                            region_data
                        )
                    )
                else:
                    face_qr_img[region_data['field']] = region_data['text_region']
            # Collect results
            field_text = {}
            mrzs = []
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if 'error' in result:
                    logger.warning(f"Text extraction issue: {result.get('error', 'Unknown error')}")
                    continue
                   
                str_cls = result['field_name']
                text = result['text']
                y_min = result['y_min']
                score = result['score']

                if str_cls == 'mrz':
                    mrzs.append(result)
                else:
                    if str_cls in field_text:
                        if y_min > field_text[str_cls]['y_min']: # thêm vào đuôi, only 2 element therefore this enough
                            field_text[str_cls]['text'] += ' ' + text
                        else: # thêm vào đầu
                            field_text[str_cls]['text'] = text + ' ' + field_text[str_cls]['text']
                        field_text[str_cls]['score'] = (field_text[str_cls]['score'] + score) / 2
                    else:
                        field_text[str_cls] = {'text': text, 'y_min': y_min, 'score': score}

            mrzs = sorted(mrzs, key = lambda ele: ele['y_min'])
            # print(mrzs)
            for mrz in mrzs:
                str_cls = mrz['field_name']
                text = mrz['text']
                y_min = mrz['y_min']
                score = mrz['score']

                if str_cls in field_text:
                    field_text['mrz']['text'].append(text)
                    field_text['mrz']['score'] = (field_text['mrz']['score'] + score) / 2
                else:
                    field_text['mrz'] = {'text': [text], 'y_min': y_min, 'score': score}
            # print(field_text)
            return field_text, face_qr_img
        except Exception as e:
            logger.error(f"Error extracting text: {str(e)}")
            raise TextExtractError(f"Error extracting text: {str(e)}")
            # return {"error": f"Text extraction failed: {str(e)}"}
 
    def _decode_qr(self, detection_info: Dict[str, Any], card: np.ndarray,
                   box: Optional[Tuple[int, int, int, int]], card_type: str) -> Optional[str]:
        """Chuỗi QR của thẻ (CC mặt sau hoặc CCCD gắn chip mặt trước, số CCCD hợp lệ), hoặc None nếu không giải mã được. Không ném lỗi."""
        def accept(text: str) -> bool:
            if card_type == 'cccd':
                return is_cccd_qr(text, CCCD_PROVINCE_CODES)
            return parse_cc_qr_id(text, CCCD_PROVINCE_CODES) is not None

        return self.qr_decoder.decode(
            detection_info["image"], card, detection_info["card_matrix"], box, accept=accept)

    def _quick_cc_qr(self, detection_info: Dict[str, Any], card: np.ndarray) -> Optional[str]:
        """Chuỗi QR nếu thẻ bị nhận là cccd_back thực ra có QR của thẻ CC, ngược lại None. Không ném lỗi."""
        return self.qr_decoder.decode_quick(
            detection_info["image"], card.shape, detection_info["card_matrix"],
            accept=lambda t: is_cc_qr(t, CCCD_PROVINCE_CODES))

    @staticmethod
    def _apply_qr_details(field_text: Dict[str, Dict[str, Any]], qr_text: Optional[str], card_side: str) -> None:
        """
        Ghi đè kết quả OCR bằng giá trị trong QR (sửa field_text tại chỗ).
        - CC mặt sau: họ tên (mặt này không in, chỉ có trong QR), nơi cư trú, ngày cấp (id xử lý riêng ở ensure_valid_id).
        - CCCD gắn chip mặt trước: số CCCD, họ tên, nơi thường trú.
        Trường không có trong QR, hoặc không đọc được QR, thì giữ nguyên kết quả OCR.
        """
        parse = parse_cccd_qr_details if card_side == 'front' else parse_cc_qr_details
        details = parse(qr_text, CCCD_PROVINCE_CODES)
        for field, key in (('id', 'id'), ('name', 'name'),
                           ('place_of_residence', 'address'), ('date_of_issue', 'issue_date')):
            if key in details:
                field_text[field] = {**field_text.get(field, {'y_min': 0}), 'text': details[key], 'score': 1.0}
        if qr_text:
            # Không ghi nội dung QR vào log (dữ liệu cá nhân).
            logger.info(f"{card_side} side: fields taken from QR: {sorted(details) or 'none'}")

    def process_id_card(self, image: Image.Image) -> Dict[str, Any]:
        """Process an ID card image and extract information.

        Args:
            image: Input image in PIL format.
        Returns:
            Dictionary containing card information and extracted text or error message.
        """

        # Validate and preprocess image
        start_time = time.time()
        validate_image_quality(image)
        image = correct_image_orientation(image)
        logger.info(f'Time for verify image: {time.time() - start_time:.3f}s')

        # Detect and crop card
        start_time = time.time()
        cropped_image, detection_info = self._predict_card(image)
        # cv2.imwrite('analysis_error/img_cropped.jpg', cropped_image)
        logger.info(f'Time for crop card: {time.time() - start_time:.3f}s')        

        detected_class = detection_info["class"]
        card_type, card_side = detected_class.split('_')

        # Mặt sau thẻ CCCD gắn chip không có QR: đọc được QR thẻ CC nghĩa là model nhận nhầm loại thẻ.
        # Quét trước khi detect trường để chỉ detect một lần, bằng đúng model.
        qr_text = None
        if self.qr_decoder is not None and detected_class == 'cccd_back':
            qr_text = self._quick_cc_qr(detection_info, cropped_image)
            if qr_text:
                card_type = 'cc'
                logger.info('Card type corrected cccd_back -> cc_back by QR')

        # Detect text regions
        start_time = time.time()
        regions = self._detect_textregion(
            cropped_image=cropped_image,
            required_type=card_type
        )
        logger.info(f'Time for text region detection: {time.time() - start_time:.3f}s')

        # Mặt sau thẻ CC, mặt trước thẻ CCCD gắn chip: giải mã QR song song với OCR (chạy trên executor, không chặn bước OCR).
        qr_future = None
        if self.qr_decoder is not None and qr_text is None and (card_type, card_side) in (('cc', 'back'), ('cccd', 'front')):
            qr_box = next((r['box'] for r in regions if r['field'] == 'qr'), None)
            qr_future = self.executor.submit(
                copy_context().run, self._decode_qr, detection_info, cropped_image, qr_box, card_type)

        # Extract text from regions (uses parallel processing internally)
        start_time = time.time()
        field_text, face_qr = self._extract_text(
            fieldname_textregion_score = regions
        )
        logger.info(f'Time for text extraction: {time.time() - start_time:.3f}s')

        # Lấy kết quả QR trước khi map: custAddress được tách từ address và ngày cấp.
        if qr_future is not None:
            start_time = time.time()
            qr_text = qr_future.result()
            logger.info(f'Time waiting for QR decode: {time.time() - start_time:.3f}s')
        self._apply_qr_details(field_text, qr_text, card_side)

        # Map extracted text to card fields
        start_time = time.time()
        mapped_text = map_text2card(fieldname_text=field_text, require_type=card_type, require_side=card_side)
        logger.info(f'Time for map field: {time.time() - start_time:.3f}s')

        # id được BE lưu vào DB: không có id hợp lệ thì báo lỗi để người dùng chụp lại,
        # không trả về id rỗng hoặc id nghi ngờ.
        ensure_valid_id(mapped_text, require_side=card_side,
                        qr_id=parse_cc_qr_id(qr_text, CCCD_PROVINCE_CODES))

        return [mapped_text]
 
