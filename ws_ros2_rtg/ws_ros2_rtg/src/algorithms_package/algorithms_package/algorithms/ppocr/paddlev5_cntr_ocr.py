import numpy as np
from paddleocr import TextDetection, TextRecognition
import re
import cv2
import time

X_MIN = 500
X_MAX = 3000
Y_MIN = 150
Y_MAX = 3000

# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'


class OCR_Process():
    def __init__(self, text_detection_model_dir, text_recognition_model_dir):
        # 如果还有识别不出的，box_thresh可能也需要降低
        self.orc_det_model = TextDetection(model_dir=text_detection_model_dir,
                                           thresh = 0.02,
                                           box_thresh=0.2)
        self.ocr_rec_model = TextRecognition(model_dir = text_recognition_model_dir)

        self.res_check = OCR_Check()

        self.cntr_04 = []
        self.cntr_411 = []
        self.cntr_011 = []
        self.cntr_11 = []
        self.concated_cntr_res = []
        self.concated_iso_res = []

        self.result = {
            'cntr_num':{
                'det_box':[],
                'rec_str':'',
                'rec_score':0.0
            },
            'iso':{
                'det_box':[],
                'rec_str':'',
                'rec_score':0.0
            }
        }

        self.count = 0

    def refresh_result(self,):
        self.result = {
            'cntr_num':{
                'det_box':[],
                'rec_str':'',
                'rec_score':0.0
            },
            'iso':{
                'det_box':[],
                'rec_str':'',
                'rec_score':0.0
            }
        }

    def refresh_select(self,):
        self.cntr_04 = []
        self.cntr_411 = []
        self.cntr_011 = []
        self.cntr_11 = []

    # 判断检测框是长条/横条
    def is_horizontal(self, box):
        pts = np.array(box, dtype=np.float32)
        if pts.shape != (4,2):
            raise ValueError("box 非4点")
        
        edges = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        
        long_side_length = np.max(edges)
        short_side_length = np.min(edges)
        
        long_idx = np.argmax(edges)
        pt1 = pts[long_idx]
        pt2 = pts[(long_idx+1)%4]

        dx = abs(pt2[0] - pt1[0])
        dy = abs(pt2[1] - pt1[1])
        is_horizontal = dx >= dy

        return long_side_length, short_side_length, is_horizontal

    # 拉直
    def rectify_crop(self, img, poly):
        h, w = img.shape[:2]
        long, short, is_horizontal = self.is_horizontal(poly)

        if not is_horizontal:
            sorted_by_y = sorted(poly, key=lambda x: x[1], reverse=True)
            sorted_lst_down = sorted(sorted_by_y[:2], key=lambda m: m[0])
            sorted_lst_top = sorted(sorted_by_y[2:], key=lambda m: m[0])

            left_down = sorted_lst_down[0]
            right_down = sorted_lst_down[1]
            left_top = sorted_lst_top[0]
            right_top = sorted_lst_top[1]

        else:
            sorted_by_x = sorted(poly, key=lambda x: x[0])
            sorted_lst_left = sorted(sorted_by_x[:2], key=lambda m: m[1])
            sorted_lst_right = sorted(sorted_by_x[2:], key=lambda m: m[1])

            left_down = sorted_lst_left[1]
            right_down = sorted_lst_right[1]
            left_top = sorted_lst_left[0]
            right_top = sorted_lst_right[0]


        if is_horizontal:
            crop_h = round(short)
            crop_w = round(long)
        else:
            crop_h = round(long)
            crop_w = round(short)

        new_ld = left_down
        new_lt = [new_ld[0], new_ld[1] - crop_h]
        new_rt = [new_ld[0] + crop_w, new_ld[1] - crop_h]
        new_rd = [new_ld[0] + crop_w, new_ld[1]]

        pts1 = np.array([left_top, right_top, right_down, left_down], dtype=np.float32)
        pts2 = np.array([new_lt, new_rt, new_rd, new_ld], dtype=np.float32)
        M = cv2.getPerspectiveTransform(pts1, pts2)
        dst = cv2.warpPerspective(img, M, (w, h))

        if is_horizontal:
            new_crop = dst[max(new_lt[1] - 15, 0):min(new_ld[1] + 15, h), max(new_lt[0] - 15, 0):min(new_rt[0] + 15, w)]
        else:
            new_crop = dst[max(new_lt[1] - 15, 0):min(new_ld[1] + 15, h), max(new_lt[0] - 15, 0):min(new_rt[0] + 15, w)]
            new_crop = cv2.rotate(new_crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        self.crop_lst.append(new_crop)
        new_crop = cv2.resize(new_crop, (320, 48))
        self.crop_lst.append(new_crop)


    def get_crop_imgs(self, polys, img):
        if len(polys) > 0:
            for i in range(len(polys)):
                self.rectify_crop(img, polys[i])


    # crop识别推理
    def get_rec_res(self, crop_lst):
        rec_res = []
        rec_score = []
        res = self.ocr_rec_model.predict(crop_lst)
        for r in res:
            rec_res.append(r['rec_text'])
            rec_score.append(r['rec_score'])

        return rec_res, rec_score

    # 多张图像处理
    def process_imgs(self, imgs:list):
        self.refresh_result()
        self.refresh_select()
        self.crop_lst = []
        results = self.orc_det_model.predict(imgs)
        for det_model_res, img in zip(results, imgs):
            # 一个循环是一张图像的结果
            det_res = det_model_res['dt_polys']
            det_score = det_model_res['dt_scores']
            self.get_crop_imgs(det_res, img)
            rec_res, rec_score = self.get_rec_res(self.crop_lst)
            det_res = [x for x in det_res for _ in range(2)]
            filtered = []
            # box：四个点坐标，左上，右上，右下，左下
            for poly, text, rec_score in zip(det_res, rec_res, rec_score):
                poly = np.array(poly)
                cy = (poly[:,1].min() + poly[:,1].max()) / 2
                cx = (poly[:,0].min() + poly[:,0].max()) / 2
                # TODO 配置传入
                if X_MIN < cx < X_MAX and Y_MIN < cy< Y_MAX:
                    filtered.append([poly, text, rec_score])
            # 从区域内识别的结果里进行筛选
            self.select_res(filtered)
        return self.result

    def process_img(self, img):
        self.refresh_result()
        self.refresh_select()
        results = self.orc_det_model.predict(img)
        return results

    # 从筛出的箱号部分中，组合箱号
    def concat_res(self, ):
        # 拼接 10位 + 校验位 / 11位
        for code_long, box_long, score_long in self.cntr_011:
            if len(code_long) < 11: 
                if len(self.cntr_11) > 0:
                    for code_check, box_check, score_check in self.cntr_11:
                        full_code = code_long + code_check
                        check_full_code = self.res_check._check(full_code)
                        if check_full_code == full_code:
                            self.concated_cntr_res.append((check_full_code, [box_long, box_check], [score_long, score_check]))
                        else:
                            self.concated_cntr_res.append((check_full_code, [box_long], [score_long]))
                else:
                    full_code = self.res_check._check(code_long)
                    self.concated_cntr_res.append((full_code, [box_long], [score_long]))
            else:
                full_code = self.res_check._check(code_long)
                self.concated_cntr_res.append((full_code, [box_long], [score_long]))

        # 拼接 4位字母 + 数字 / 拼接 4位字母 + 数字 + 校验位
        
        for code_pre, box_pre, score_pre in self.cntr_04:
            for code_mid, box_mid, score_mid in self.cntr_411:
                if len(code_mid) == 7:
                    full_code = code_pre + code_mid
                    full_code = self.res_check._check(full_code)
                    self.concated_cntr_res.append((full_code, [box_pre, box_mid], [score_pre, score_mid]))
                elif len(code_mid) == 6:
                    if len(self.cntr_11) > 0:
                        for code_check, box_check, score_check in self.cntr_11:
                            full_code = code_pre + code_mid + code_check
                            full_code = self.res_check._check(full_code)
                            self.concated_cntr_res.append((full_code, [box_pre, box_mid, box_check], [score_pre, score_mid, score_check]))
                    else:
                        full_code = code_pre + code_mid
                        full_code = self.res_check._check(full_code)
                        self.concated_cntr_res.append((full_code, [box_pre, box_mid], [score_pre, score_mid]))
        # 刷新筛选变量
        self.refresh_select()
        self.get_res()

    # 从结果中筛选出可能是箱号的部分
    def select_res(self, lst):
        for poly, item, score in lst:
            if len(item) == 4:
                item_rectified = self.res_check.rectify_cntr(item)
                # 如果长度为4且全是英文：箱号开头四位英文部分, 且第四位是UJZ
                if item_rectified.isalpha() and re.match(r'^[A-Z]{3}[UJZ]$', item_rectified):
                    self.cntr_04.append((item_rectified.upper(), poly, score))
                # ISO校验
                elif self.res_check.check_iso_code(item):
                    self.concated_iso_res.append((item.upper(), poly, score))
            # 如果长度是5，切片判断下是否是ISO多识别了
            elif len(item) == 5:
                f_item = item[:-1]
                r_item = item[1:]
                if self.res_check.check_iso_code(f_item):
                    self.concated_iso_res.append((f_item.upper(), poly, score))
                if self.res_check.check_iso_code(r_item):
                    self.concated_iso_res.append((r_item.upper(), poly, score))
            # 如果长度为6或7且全是数字：箱号4——11位数字部分
            elif (len(item) == 6 or len(item) == 7) and item.isdigit():
                self.cntr_411.append((item, poly, score))
            # 如果长度大于等于10，箱号完整部分, 去除空字符串干扰，如：'KMTU 933253'
            elif len(item) >= 10:
                item = re.sub(r'[^a-zA-Z0-9]', '', item)
                # 尝试修正前四位
                candidate = item if item[:4].isalpha() and item[4:].isdigit() else self.res_check.rectify_cntr(item)
                if candidate[:4].isalpha() and candidate[4:].isdigit():
                    self.cntr_011.append((candidate.upper(), poly, score))
            elif len(item) >= 10 and item[:4].isalpha() and item[4:].isdigit():
                item = re.sub(r'[^a-zA-Z0-9]', '', item)
                self.cntr_011.append((item.upper(), poly, score))
            # 可能是校验位的部分
            elif len(item) == 1 and item.isdigit():
                self.cntr_11.append((item, poly, score))
        # 筛选结果合并结果去校验
        self.concat_res()

    def _get_cntr(self):
        if not self.concated_cntr_res:
            return None  # 没有结果
        else:
            # 拆分出箱号和分数
            cntr_nums = [num for num, _, _ in self.concated_cntr_res]
            cntr_boxes = [box for _, box, _ in self.concated_cntr_res]
            cntr_scores = [scores for _, _, scores in self.concated_cntr_res]

            if len(set(cntr_nums)) == 1:
                # 所有箱号相同 -> 比较全分数平均值
                avg_scores = [sum(scores) / len(scores) for scores in cntr_scores]
            else:
                # 箱号不同 -> 去掉最后一个分数求平均
                avg_scores = [
                    sum(scores[:-1]) / len(scores[:-1]) if len(scores) > 1 else scores[0]
                    for scores in cntr_scores
                ]

            # 找到最高分对应的箱号
            cntr_best_idx = max(range(len(avg_scores)), key=lambda i: avg_scores[i])
            
            self.result['cntr_num'] = {
                'det_box':cntr_boxes[cntr_best_idx],
                'rec_str':cntr_nums[cntr_best_idx],
                'rec_score':cntr_scores[cntr_best_idx] 
            }
            self.concated_cntr_res = []

    def _get_iso(self):
        if not self.concated_iso_res:
            return None  # 没有结果
        else:
            iso_nums = [num for num, _, _ in self.concated_iso_res]
            iso_boxes = [box for _, box, _ in self.concated_iso_res]
            iso_scores = [scores for _, _, scores in self.concated_iso_res]

            iso_best_idx = max(range(len(iso_scores)), key=lambda i: iso_scores[i])

            self.result['iso'] = {
                'det_box':iso_boxes[iso_best_idx],
                'rec_str':iso_nums[iso_best_idx],
                'rec_score':iso_scores[iso_best_idx]
            }

            self.concated_iso_res = []

    def get_res(self):
        # TODO 多张图传入结果合并
        self._get_cntr()
        self._get_iso()
        

class OCR_Check():
    def __init__(self):
        self.symbol_dic = {
            'A': 10, 'B': 12, 'C': 13, 'D': 14, 'E': 15, 'F': 16,
            'G': 17, 'H': 18, 'I': 19, 'J': 20, 'K': 21, 'L': 23,
            'M': 24, 'N': 25, 'O': 26, 'P': 27, 'Q': 28, 'R': 29,
            'S': 30, 'T': 31, 'U': 32, 'V': 34, 'W': 35, 'X': 36,
            'Y': 37, 'Z': 38
        }
        # 包含了95和ISO6346
        self.iso_code_all = {
            '0': ['2', '4', '5', 'L', 'M'],
            '1': ['2', '5', 'C', 'F'],
            '2': ['G', 'R', 'U', 'P', 'T', 'V', 'K', '1', 'B'],
            '3': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'X', 'B']
        }
    
    # 误识别修正
    def rectify_cntr(self, container_code: str) -> str:
        rectify_part = list(container_code)
        
        for i, ch in enumerate(rectify_part):
            if i < 4:
                if ch == '1':
                    rectify_part[i] = 'I'
                elif ch == '4':
                    rectify_part[i] = 'A'
                elif ch == '0':
                    rectify_part[i] = 'O'
                elif ch == '8':
                    rectify_part[i] = 'B'
                elif ch == '2':
                    rectify_part[i] = 'Z'
            else:
                if ch == 'B':
                    rectify_part[i] = '8'
                elif ch == 'O':
                    rectify_part[i] = '0'
                elif ch == 'D':
                    rectify_part[i] = '0'
                elif ch == 'A':
                    rectify_part[i] = '4'
                elif ch == 'I':
                    rectify_part[i] = '1'
        
        return ''.join(rectify_part)

    # 通过十位箱号计算校验位
    def check_container_code(self, container_code: str) -> str:
        if len(container_code) > 10:
            container_code = container_code[:10]
        total = 0
        for i, char in enumerate(container_code):
            if char.isalpha():
                value = self.symbol_dic.get(char.upper())
                if value is None:
                    return str(-1)
            elif char.isdigit():
                value = int(char)
            else:
                return str(-1)

            weight = 2 ** i
            total += value * weight

        remainder = total % 11
        return '0' if remainder == 10 else str(remainder)

    # 判断ISO四位码是否符合规则
    def check_iso_code(self, code):
        if len(code) != 4:
            return False
        return all(
            code[i] in self.iso_code_all[str(i)]
            for i in range(4)
        )

    def _check(self, container_str):
        '''
        如果箱号是10位/11位, 自动补齐/校准校验位的号码
        否则将输入的值直接返回
        '''
        container_result = ''

        # container code
        if len(container_str) >= 10:
            check_digit = self.check_container_code(container_str[:10])
            if check_digit != '-1':
                container_result = container_str if container_str[10:] == check_digit else container_str[:10] + check_digit
                return container_result
            else:
                return container_str
        else:
            return container_str