import cv2
from ultralytics import YOLO
import os
import threading


class VideoProcessor:
    def __init__(self):
        self.model = None
        self.load_model()
        self._stop_event = threading.Event()
        self._processing = False
        self._current_progress = 0
        self._lock = threading.Lock()

    def load_model(self):
        try:
            self.model = YOLO('yolov8n.pt')
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            raise

    def stop_processing(self):
        """Полная остановка всех процессов"""
        with self._lock:
            self._stop_event.set()
            self._processing = False
            self._current_progress = 0

        print("Обработка полностью остановлена")

    def reset_processor(self):
        """Полный сброс процессора для нового запуска"""
        self.stop_processing()
        self._stop_event.clear()
        with self._lock:
            self._processing = False
            self._current_progress = 0
        print("Процессор полностью сброшен")

    def _check_stop_requested(self):
        """Проверить запрос на остановку"""
        return self._stop_event.is_set()

    def _update_progress(self, progress, callback=None):
        """Обновить прогресс с проверкой остановки"""
        if self._check_stop_requested():
            return False

        with self._lock:
            self._current_progress = progress

        if callback:
            callback(progress)

        return True

    def get_progress(self):
        """Получить текущий прогресс"""
        with self._lock:
            return self._current_progress

    def is_processing(self):
        """Проверить, выполняется ли обработка"""
        with self._lock:
            return self._processing

    def detect_human_segments(self, video_path, min_confidence=0.5, min_size=0.05, max_size=0.95,
                              buffer_before=15, buffer_after=25, merge_gap=50, progress_callback=None):
        """Обнаружение сегментов с людьми с поддержкой остановки"""

        # Сброс состояния
        self._stop_event.clear()
        with self._lock:
            self._processing = True
            self._current_progress = 0

        try:
            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                raise ValueError("Не удалось открыть видеофайл")

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            segments = []
            current_segment_start = None
            frame_count = 0
            detection_streak = 0
            last_human_frame = -1

            while True:
                # Проверка остановки
                if self._check_stop_requested():
                    print("Обнаружение сегментов прервано")
                    cap.release()
                    return [], fps, total_frames, (width, height)

                ret, frame = cap.read()
                if not ret:
                    break

                has_human = self.detect_human_in_frame(frame, min_confidence, min_size, max_size)

                if has_human:
                    detection_streak += 1
                    last_human_frame = frame_count

                    if current_segment_start is None and detection_streak >= 2:
                        current_segment_start = max(0, frame_count - buffer_before)
                else:
                    detection_streak = 0
                    if current_segment_start is not None and detection_streak == 0:
                        end_frame = min(frame_count + buffer_after, total_frames)

                        if last_human_frame != -1:
                            end_frame = max(end_frame, last_human_frame + buffer_after)

                        segments.append((current_segment_start, end_frame))
                        current_segment_start = None
                        last_human_frame = -1

                frame_count += 1

                # Обновление прогресса с проверкой остановки
                if frame_count % 5 == 0:
                    progress = int((frame_count / total_frames) * 100)
                    if not self._update_progress(progress, progress_callback):
                        cap.release()
                        return [], fps, total_frames, (width, height)

            if current_segment_start is not None:
                end_frame = min(frame_count + buffer_after + 5, total_frames)
                if last_human_frame != -1:
                    end_frame = max(end_frame, last_human_frame + buffer_after + 5)
                segments.append((current_segment_start, end_frame))

            cap.release()

            if segments:
                segments = self.merge_close_segments(segments, max_gap=merge_gap)

            # Финальное обновление прогресса
            if not self._check_stop_requested():
                self._update_progress(100, progress_callback)

            return segments, fps, total_frames, (width, height)

        except Exception as e:
            print(f"Ошибка при обнаружении сегментов: {e}")
            with self._lock:
                self._processing = False
            raise

    def merge_close_segments(self, segments, max_gap=50):
        if not segments:
            return []

        segments.sort()
        merged = []
        current_start, current_end = segments[0]

        for start, end in segments[1:]:
            if start - current_end <= max_gap:
                current_end = max(current_end, end)
            else:
                merged.append((current_start, current_end))
                current_start, current_end = start, end

        merged.append((current_start, current_end))
        return merged

    def detect_human_in_frame(self, frame, min_confidence, min_size, max_size):
        try:
            # Проверка остановки перед детекцией
            if self._check_stop_requested():
                return False

            results = self.model(frame, conf=min_confidence, verbose=False)

            for result in results:
                for box in result.boxes:
                    # Проверка остановки во время обработки боксов
                    if self._check_stop_requested():
                        return False

                    confidence = box.conf.item()
                    class_id = int(box.cls.item())

                    if class_id == 0:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        bbox_width = x2 - x1
                        bbox_height = y2 - y1

                        rel_width = bbox_width / frame.shape[1]
                        rel_height = bbox_height / frame.shape[0]
                        bbox_area = rel_width * rel_height

                        min_area = min_size * min_size
                        if min_area <= bbox_area <= max_size:
                            return True
            return False
        except Exception as e:
            print(f"Ошибка детекции: {e}")
            return False

    def remove_human_segments(self, video_path, segments, output_path, fps, resolution, progress_callback=None):
        """Удаление сегментов с людьми с поддержкой остановки"""

        # Сброс состояния
        self._stop_event.clear()
        with self._lock:
            self._processing = True
            self._current_progress = 0

        try:
            cap = cv2.VideoCapture(video_path)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, resolution)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_count = 0

            frames_to_remove = set()
            for start, end in segments:
                # Проверка остановки при создании множества кадров для удаления
                if self._check_stop_requested():
                    cap.release()
                    out.release()
                    # Удаляем частично созданный файл
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    return
                frames_to_remove.update(range(start, min(end, total_frames)))

            while True:
                # Проверка остановки
                if self._check_stop_requested():
                    print("Удаление сегментов прервано")
                    cap.release()
                    out.release()
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    return

                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count not in frames_to_remove:
                    out.write(frame)

                frame_count += 1

                # Обновление прогресса с проверкой остановки
                if frame_count % 10 == 0:
                    progress = int((frame_count / total_frames) * 100)
                    if not self._update_progress(progress, progress_callback):
                        cap.release()
                        out.release()
                        if os.path.exists(output_path):
                            os.remove(output_path)
                        return

            cap.release()
            out.release()

            # Финальное обновление прогресса
            if not self._check_stop_requested():
                self._update_progress(100, progress_callback)

        except Exception as e:
            print(f"Ошибка при удалении сегментов: {e}")
            with self._lock:
                self._processing = False
            raise

    def create_preview_video(self, video_path, segments, output_path, fps, resolution, progress_callback=None):
        """Создание превью с поддержкой остановки"""

        # Сброс состояния
        self._stop_event.clear()
        with self._lock:
            self._processing = True
            self._current_progress = 0

        try:
            cap = cv2.VideoCapture(video_path)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, resolution)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_count = 0

            frames_to_remove = set()
            for start, end in segments:
                # Проверка остановки при создании множества кадров
                if self._check_stop_requested():
                    cap.release()
                    out.release()
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    return
                frames_to_remove.update(range(start, min(end, total_frames)))

            while True:
                # Проверка остановки
                if self._check_stop_requested():
                    print("Создание превью прервано")
                    cap.release()
                    out.release()
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    return

                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count in frames_to_remove:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 15)
                    cv2.putText(frame, "REMOVED", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)

                out.write(frame)
                frame_count += 1

                # Обновление прогресса с проверкой остановки
                if frame_count % 10 == 0:
                    progress = int((frame_count / total_frames) * 100)
                    if not self._update_progress(progress, progress_callback):
                        cap.release()
                        out.release()
                        if os.path.exists(output_path):
                            os.remove(output_path)
                        return

            cap.release()
            out.release()

            # Финальное обновление прогресса
            if not self._check_stop_requested():
                self._update_progress(100, progress_callback)

        except Exception as e:
            print(f"Ошибка при создании превью: {e}")
            with self._lock:
                self._processing = False
            raise