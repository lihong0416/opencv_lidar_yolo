from dataclasses import dataclass
import cv2
import numpy as np
import time
from rtg_algorithm_interfaces.msg import ActionFeedbackResult, FixedFrameId


@dataclass(slots=True, frozen=True)
class OnnxDetectionResult:
    stamp_ns: int
    frame_id: FixedFrameId
    device_id: int
    track_ids: list[int]
    class_ids: list[int]
    class_names: list[str]
    scores: list[float]
    bboxes: list[tuple[int, int, int, int]]  # (x1, y1, x2, y2)
    keypoints: list[list[tuple[int, int, float]]]
    masks: list[np.ndarray]  # 掩码集合，单个掩码仅包含(N, 2)的轮廓点集合

    def get_frame_id_str(self) -> str:
        return ActionUtil.extract_frame_id(self.frame_id)


class ActionUtil:
    @staticmethod
    def convert_to_bbox_list(
        bboxes_data: list[float], bboxes_rows: int, bboxes_cols: int
    ) -> list[tuple[int, int, int, int]]:
        # 列数必须为 4（对应 x/y/w/h）
        if bboxes_cols != 4:
            raise ValueError(f"bboxes_cols 必须为 4（对应 x/y/w/h），当前值为 {bboxes_cols}")
        
        if bboxes_rows == 0:
            return []
        
        bbox_list = []
        # 原始返回的是float，这里转换为int
        bbox_array = np.array(bboxes_data, dtype=np.int32)
        try:
            bbox_array = bbox_array.reshape(bboxes_rows, bboxes_cols)
        except ValueError as e:
            raise ValueError(f"bboxes_data 数据形状不匹配：{e}") from e

        bbox_list = [(x1, y1, x1 + w, y1 + h) for x1, y1, w, h in bbox_array]
        return bbox_list

    @staticmethod
    def convert_to_keypoint_list(
        keypoints_data: list[float], keypoints_rows: int, keypoints_cols: int, keypoints_channels: int
    ) -> list[list[tuple[int, int, float]]]:
        keypoint_list = []

        keypoint_array = np.array(keypoints_data, dtype=np.float32)
        try:
            keypoint_array = keypoint_array.reshape(keypoints_rows, keypoints_cols, keypoints_channels)
        except ValueError as e:
            raise ValueError(f"keypoints_data 数据形状不匹配：{e}") from e

        keypoint_list = [
            [(int(row[0]), int(row[1]), round(float(row[2]), 4)) for row in layer]
            for layer in keypoint_array
        ]
        return keypoint_list

    @staticmethod
    def conver_contour_to_full_mask(contour_offset: list, width: int,  height: int) -> np.ndarray:
        """
        将服务端返回的掩码偏移量转为完整的全图二值掩码
        偏移量列表 → 二值掩码（offset ↔ (x,y) = (offset%width, offset//width)）
        
        :param contour_offset: 掩码偏移量集合
        :type contour_offset: list
        :param width: 图片宽度
        :type width: int
        :param height: 图片高度
        :type height: int
        :return: ndarray 掩码点数组，形状为(N, 2)
        :rtype: ndarray[Any, Any]
        """
        if width <= 0 or height <= 0:
            return np.zeros((max(height, 1), max(width, 1)), dtype=np.uint8)

        mask = np.zeros((height, width), dtype=np.uint8)
        contour = ActionUtil.conver_contour_to_mask_points(contour_offset, width, height)
        cv2.fillPoly(mask, [contour], color=(255,))
        return mask
    
    @staticmethod
    def conver_contour_to_mask_points(contour_offset: list, width: int,  height: int) -> np.ndarray:
        """
        将服务端返回的掩码偏移量转为（N, 2）的轮廓点掩码
        偏移量列表 → 二值掩码（offset ↔ (x,y) = (offset%width, offset//width)）
        
        :param contour_offset: 掩码偏移量集合
        :type contour_offset: list
        :param width: 图片宽度
        :type width: int
        :param height: 图片高度
        :type height: int
        :return: ndarray 掩码点数组，形状为(N, 2)
        :rtype: ndarray[Any, Any]
        """
        if width <= 0 or height <= 0:
            return np.zeros((max(height, 1), max(width, 1)), dtype=np.uint8)
        
        offsets = np.asarray(contour_offset, dtype=np.int64).ravel()
        total_pixels = height * width
        valid = offsets[(offsets >= 0) & (offsets < total_pixels)]

        xs = (valid % width).astype(np.int32, copy=False)
        ys = (valid // width).astype(np.int32, copy=False)
        contour = np.stack((xs, ys), axis=1)
        return contour

    @staticmethod
    def conver_contour_to_mask_list(mask_data: list[int], mask_rows: int, mask_cols_size: list[int], mask_cols_wh: list[int]) -> list[np.ndarray]:
        """
        将基于左上角(0,0)的「单值总偏移量」轮廓点转换为指定尺寸的二值掩码列表
        核心规则：单个偏移量int对应1个点，offset ↔ (x,y) = (offset%width, offset//width)
        :param mask_data: 轮廓点总偏移量列表，[offset1, offset2, ..., offsetn]，每个int对应一个点
        :param mask_rows: 掩码的数量（行数量）
        :param mask_cols_size: 每个掩码的点数量列表
        :param mask_cols_wh: 每个掩码的宽高列表，格式为 [w1, h1, w2, h2, ..., wn, hn]
        :return: list[np.ndarray]，uint8类型二值掩码列表，0=背景，255=前景轮廓区域
        """
        masks = []
        index = 0

        if len(mask_data) == 0:
            return masks

        for i in range(mask_rows):
            if i >= len(mask_cols_size) or i * 2 + 1 >= len(mask_cols_wh):
                break

            num_points = mask_cols_size[i]
            width = mask_cols_wh[i * 2]
            height = mask_cols_wh[i * 2 + 1]

            contour_offset = mask_data[index : index + num_points]
            index += num_points

            mask = ActionUtil.conver_contour_to_mask_points(contour_offset, width, height)
            masks.append(mask)

        return masks


    @staticmethod
    def convert_detect_result(result: ActionFeedbackResult) -> OnnxDetectionResult:
        send_time_ns = result.stamp.sec * 1_000_000_000 + result.stamp.nanosec
        rev_time_ns = time.time_ns()

        bbox_list = ActionUtil.convert_to_bbox_list(list(result.bboxes_data), result.bboxes_rows, result.bboxes_cols)

        keypoints_list = ActionUtil.convert_to_keypoint_list(
            list(result.keypoints_data), result.keypoints_rows, result.keypoints_cols, result.keypoints_channels
        )

        mask_list = ActionUtil.conver_contour_to_mask_list(
            list(result.mask_data), result.mask_rows, list(result.mask_cols_size), list(result.mask_cols_wh)
        )

        decode_time_ns = time.time_ns()
        # 打印从服务端发送到客户端解码完成的延迟时间
        # print(f"[Debug] action feedback send time: {send_time_ns}, rev time: {rev_time_ns}, decode time: {decode_time_ns}, Delay: {(rev_time_ns - send_time_ns) / 1_000_000:.3f} ms, decode time: {(decode_time_ns - rev_time_ns) / 1_000_000:.3f} ms") 

        return OnnxDetectionResult(
            stamp_ns=result.stamp.sec * 1_000_000_000 + result.stamp.nanosec,
            frame_id=result.frame_id,
            device_id=result.device_id,
            track_ids=list(result.track_ids),
            class_ids=list(result.class_ids),
            class_names=list(result.class_names),
            scores=[round(float(score), 4) for score in result.scores],
            bboxes=bbox_list,
            keypoints=keypoints_list,
            masks=mask_list
        )

    @staticmethod
    def extract_frame_id(frame_id: FixedFrameId) -> str:
        return bytes(frame_id.bytes[: frame_id.len]).decode("utf-8", errors="ignore")
