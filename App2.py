import json
import threading
from queue import Queue
import requests
from utlis import *
from styles import style, table_style, camera_style, side_style, modal_style, text_color, font
from db import DataBase
import faulthandler
import av

faulthandler.enable()

db: DataBase = DataBase()


class LoginThread(QThread):
    login_signal: pyqtSignal = pyqtSignal(bool, dict)

    def __init__(self, data: dict[str, str]):
        super().__init__()
        self.data: dict[str, str] = data
        if not data:
            self.data["login"] = get_username()
            self.data["password"] = get_password()

    def run(self):
        try:
            if not check_internet_connection():
                self.login_signal.emit(False, {"response": "Internet Connection Failed"})
                return
            ans, data = login(data=self.data)
            self.login_signal.emit(ans, data)
        except (Exception, requests.ConnectionError) as err:
            print("ERROR: ", err)
            self.login_signal.emit(False, {"response": f"error: {err}"})
        self.finished.emit()


class UploadThread(QThread):
    message_signal: pyqtSignal = pyqtSignal(str, str)
    success_signal: pyqtSignal = pyqtSignal(str, bool)

    def __init__(self, name: str, data: dict):
        super().__init__()
        self.data: dict = data
        self.name: str = name

    def run(self):
        try:
            headers: dict = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {get_token()}"
            }
            response = requests.post(
                url=upload_url,
                json=self.data,
                headers=headers,
                timeout=60000
            )
            if response.status_code == 201:
                self.success_signal.emit(self.name, True)
            else:
                try:
                    error_msg = f"Yuborilmadi. \n Status Code: {response.json()}"
                except (Exception, ValueError) as err:
                    error_msg = f"Yuborilmadi. \n Status Code: {response.status_code} {response.text} \n{err}"
                log(f"[UploadThread.run] {error_msg}", level=INFO)
                self.message_signal.emit(self.name, error_msg)
                self.success_signal.emit(self.name, False)
        except requests.Timeout as err:
            log(message=f"[UploadThread.run] {err}")
            self.message_signal.emit(self.name, "Server juda uzoq javob bermoqda (Timeout).")
            self.success_signal.emit(self.name, False)
        except requests.RequestException as err:
            log(message=f"[UploadThread.run] {err}")
            self.message_signal.emit(self.name, f"Xatolik yuz berdi: {err}")
            self.success_signal.emit(self.name, False)
        except Exception as err:
            log(message=f"[UploadThread.run] {err}")
            self.message_signal.emit(self.name, f"Noma'lum xatolik: {err}")
            self.success_signal.emit(self.name, False)
        finally:
            self.finished.emit()


class Tracker:

    def __init__(self, hf: bool, r_conf: float, d_conf: float, balloon_offset: int = default_balloon_offset):
        self.sent_wagon_ids: list[str] = []
        self.half: bool = hf
        self.device: str = "cuda" if cuda_available else "cpu"
        self.balloon_offset: int = balloon_offset
        self.det_model: YOLO = YOLO(model="models/wagon_id_v8.pt").to(self.device)
        self.rec_model: YOLO = YOLO(model="models/wagon_id_number_v5.pt").to(self.device)

        if self.half:
            self.det_model = self.det_model.half()
            self.rec_model = self.rec_model.half()

        self.r_conf: float = r_conf
        self.d_conf: float = d_conf

    def detect_and_recognize(self, frame: np.ndarray) -> tuple[dict, np.ndarray]:
        try:
            results: list[Results] = self.det_model(
                source=frame,
                conf=self.d_conf,
                half=self.half,
                device=self.device,
                verbose=verbose,
            )
            img_hh, img_ww, cc = frame.shape
            wagons: list[dict] = []
            for result in results:
                for box in result.boxes:
                    bbox: list[int] = box.xyxy[0].cpu().numpy().astype(int)
                    cls: int = int(box.cls[0].item())
                    conf: float = float(box.conf[0].item())
                    x_min, y_min, x_max, y_max = bbox
                    if cls == 1:
                        continue
                    if x_min < 5:
                        continue
                    if x_max > img_ww - 5:
                        continue
                    if y_min < 5:
                        continue
                    if y_max > img_hh - 5:
                        continue
                    crop = np.ascontiguousarray(frame[max(0, y_min - offset - 4): min(img_hh, y_max + offset + 4),
                           max(0, x_min - offset - 4): min(img_ww, x_max + offset + 4)])
                    crop = resize_img(crop, w=800)
                    crop = apply_clahe_bgr(crop)
                    result = self.recognize_numbers(frame=crop)
                    nm = result.get(wagon_number, num_count * identifier)
                    if nm not in self.sent_wagon_ids:
                        self.sent_wagon_ids.append(nm)
                        wagons.append({
                            wagon_number: nm,
                            wagon_id_np_image: result.get(wagon_id_np_image),
                            "bbox": [x_min, y_min, x_max, y_max],
                            "conf": conf,
                        })
            frame=results[0].plot()
            if wagons:

                wagons.sort(key=lambda x: (-x["conf"], x["bbox"][0], x["bbox"][1]))
                return wagons[0], frame
            return {}, frame
        except (Exception, ValueError) as err:
            log(message=f"[Tracker.detect_and_recognize] {err}")
            return {}, frame

    def recognize_numbers(self, frame: np.ndarray) -> dict:
        coords: list = []
        results = self.rec_model(
            source=frame,
            conf=0.60,
            half=self.half,
            verbose=verbose,
            device=self.device,
        )
        for result in results:
            for detection in result.boxes:
                bbox = detection.xyxy[0].cpu().numpy().astype(int)
                x_min, y_min, x_max, y_max = bbox
                cls = int(detection.cls[0].item())
                conf = float(detection.conf[0].item())
                if (x_min > offset and x_max < frame.shape[1] - offset and y_min > offset and
                        y_max < frame.shape[0] - offset):
                    coords.append([cls, [x_min, y_min, x_max, y_max], conf])
        if coords:
            coords.sort(key=lambda x: -x[2])
            if len(coords) > 8:
                coords = coords[:8]
            coords.sort(key=lambda x: (x[1][0], x[1][1]))
            text: str = ""
            for cls, bbox, cnf in coords:
                text += str(cls) if cnf >= 0.75 else identifier
            frame = self.draw_nums(frame=frame, data=coords)
            if len(text) == 8:
                return {
                    wagon_number: text,
                    wagon_id_np_image: frame,
                }
        return {
            wagon_number: identifier * num_count,
            wagon_id_np_image: frame,
        }

    def draw_nums(self, frame: np.ndarray, data: list) -> np.ndarray:
        for c in data:
            x_min, y_min, x_max, y_max = c[1]
            conf: float = c[2]
            cls: int = c[0]
            if conf >= self.r_conf:
                color = (255, 0, 0)
            else:
                color = (0, 0, 255)
            frame = cv2.rectangle(
                img=frame,
                pt1=(x_min, y_min),
                pt2=(x_max, y_max),
                color=color,
                thickness=1
            )
            frame = cv2.putText(
                img=frame,
                text=f"{cls}: {conf:.2f}",
                org=(x_min, y_min - 10),
                color=color,
                fontScale=0.6,
                thickness=1,
                fontFace=cv2.FONT_HERSHEY_TRIPLEX,
            )

        return frame


class GetDataThread(QThread):
    wagon_id_signal: pyqtSignal = pyqtSignal(str, dict)
    update1_signal: pyqtSignal = pyqtSignal(dict)
    update2_signal: pyqtSignal = pyqtSignal(dict)

    def __init__(self, name: str, data: dict, img_save_path: str = "temp_images",
                 d_conf: float = default_det_conf, r_conf: float = default_rec_conf):
        super().__init__()
        self.name: str = name
        self.running: bool = False
        self.path: str = img_save_path
        os.makedirs(self.path, exist_ok=True)
        self.r_conf: float = r_conf
        self.d_conf: float = d_conf
        self.balloon_offset: int = data.get(B_OFFSET, default_balloon_offset)
        self.half: bool = bool(data.get(HALF, False))
        self.img_names: list[str] = []
        self.stream: bool = data.get(STREAM, False)
        self.tracker: Tracker = Tracker(
            hf=self.half,
            r_conf=self.r_conf,
            d_conf=self.d_conf,
            balloon_offset=self.balloon_offset,
        )

    def run(self):
        self.running = True
        self.msleep(2000)
        while self.running or len(self.img_names) > 0:
            try:
                nms: list[str] = os.listdir(self.path)
                self.img_names: list[str] = [e for e in nms if e.endswith(".jpg")]
                if len(self.img_names) == 0:
                    self.msleep(20)
                    continue
                img_name = f"{self.path}/{self.img_names[0]}"
                frame = cv2.imread(img_name)
                if os.path.exists(img_name):
                    os.remove(img_name)

                wagons, frame = self.tracker.detect_and_recognize(frame=frame)
                self.wagon_id_signal.emit(self.name,
                  {
                      wagon_number: wagons.get(wagon_number, identifier * num_count),
                      id_pixmap: self.to_pixmap(wagons.get(wagon_id_np_image)),
                      wagon_np_image: frame,
                      wagon_id_np_image: wagons.get(wagon_id_np_image),
                    }
                )
                self.msleep(10)
            except (Exception, ValueError) as err:
                log(message=f"[GetDataThread.run] {err}")
                self.msleep(10)

    def is_empty(self):
        return len(self.img_names) == 0

    def stop(self):
        self.running = False

    @pyqtSlot(dict)
    def update1_parameter(self, data: dict):
        if D_CONF in data.keys():
            self.d_conf: float = data.get(D_CONF, default_det_conf)
            self.tracker.d_conf = self.d_conf
        if R_CONF in data.keys():
            self.r_conf: float = data.get(R_CONF, default_rec_conf)
            self.tracker.r_conf = self.r_conf

    @pyqtSlot(dict)
    def update2_parameter(self, data: dict):
        if STREAM in data.keys():
            self.stream: bool = data.get(STREAM, False)
        if HALF in data.keys():
            self.half: bool = data.get(HALF, False)
            self.tracker.half = self.half
        if B_OFFSET in data.keys():
            self.balloon_offset: int = data.get(B_OFFSET, default_balloon_offset)
            self.tracker.balloon_offset = self.balloon_offset

    @staticmethod
    def to_pixmap(img: np.ndarray | None) -> QPixmap | None:
        if img is None:
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)


class VideoThread(QThread):
    fps_signal: pyqtSignal = pyqtSignal(str, str)
    image_signal: pyqtSignal = pyqtSignal(str, QPixmap)
    direction_signal: pyqtSignal = pyqtSignal(str, int)
    disconnected_signal: pyqtSignal = pyqtSignal(str)

    conf_signal: pyqtSignal = pyqtSignal(float)
    update_signal: pyqtSignal = pyqtSignal(dict)

    def __init__(self, name: str, img_save_path: str, conf: float, data: dict):
        super().__init__()
        self.name: str = name
        self.balloon_offset: int = data.get(B_OFFSET, default_balloon_offset)
        self.batch_size: int = data.get(BATCH, default_batch)
        self.wagon_count: int = 0
        self.balloon_count: int = 0
        self.threshold: int = 5
        self.half: bool = bool(data.get(HALF, False))
        self.skip: int = data.get(SKIP, default_skip)
        self.count: int = 0
        self.stream: bool = data.get(STREAM, False)
        self.image_id: int = 0
        self.wagon_id: int = 1
        self.buffer_size: int = data.get(BUFFER, default_buffer)
        self.get_frame_thread: threading.Thread | None = None
        self.track_thread: threading.Thread | None = None
        self.saving_thread: threading.Thread | None = None
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.det_model: YOLO = YOLO(model="models/wagon_id_v8.pt", verbose=False)

        self.cam_url: str = data.get(CAM_URL, default_cam_url)

        self.path: str = img_save_path
        self.d_conf: float = conf

        self.history_path: str = f"{self.name}_history_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        self.sort_path: str = "settings/botsort.yaml"
        os.makedirs(self.path, exist_ok=True)
        os.makedirs(self.history_path, exist_ok=True)
        self.top: int = data.get(B_TOP, top_offset)
        self.left: int = data.get(B_LEFT, left_offset)
        self.right: int = data.get(B_RIGHT, right_offset)
        self.bottom: int = data.get(B_BOTTOM, bottom_offset)
        self.running: bool = False
        self.fps_view: bool = data.get(FPS, False)
        self.attempt: int = 0
        self.frames: Queue[np.ndarray] = Queue(maxsize=self.buffer_size)
        self.buffer: Queue[np.ndarray] = Queue(maxsize=self.buffer_size)
        self.saving_q: Queue[tuple[str, np.ndarray]] = Queue(maxsize=10)
        self.dirs: str | None = None
        self.direction: bool = True
        self.balloon_track_ids: dict = {}

    def run(self):
        self.running = True
        self.get_frame_thread: threading.Thread = threading.Thread(target=self.get_last_frame, daemon=True)
        self.get_frame_thread.start()
        self.track_thread: threading.Thread = threading.Thread(target=self.track_wagons, daemon=True)
        self.track_thread.start()
        self.saving_thread: threading.Thread = threading.Thread(target=self.saving_frame, daemon=True)
        self.saving_thread.start()

        start_time = time.time()
        while self.running:
            try:
                if self.frames.qsize() == 0:
                    self.msleep(10)
                    continue
                frame = self.frames.get()
                if self.fps_view:
                    end_time = time.time()
                    fps: float = float(1 / max(0.0333333, end_time - start_time))
                    start_time = end_time
                    self.fps_signal.emit(self.name,
                                         f"FPS: {fps:.2f}  F[{self.frames.qsize()}]  B[{self.buffer.qsize()}/{self.buffer_size}]  CNT[{self.wagon_count}/{self.balloon_count}]")
                self.image_signal.emit(self.name, self.to_pixmap(frame))
            except (Exception, ValueError) as err:
                log(message=f"[VideoThread.run] {err}")

    def track_wagons(self) -> None:
        while self.running:
            try:
                frame_list: list[np.ndarray] = []
                for _ in range(min(self.batch_size, self.buffer.qsize())):
                    frame_list.append(self.buffer.get())
                if not frame_list:
                    time.sleep(0.005)
                    continue
                img_hh, img_ww, ch = frame_list[0].shape

                top: int = int(self.top * img_hh / 100)
                left: int = int(self.left * img_ww / 100)
                bottom: int = img_hh - int(self.bottom * img_hh / 100)
                right: int = img_ww - int(self.right * img_ww / 100)

                results: list[Results] = self.det_model.track(
                    source=[np.ascontiguousarray(fr[top: bottom, 0: img_ww]) for fr in frame_list],
                    conf=0.60,
                    half=self.half,
                    persist=True,
                    tracker=self.sort_path,
                    device=self.device,
                    verbose=verbose,
                    iou=0.3,
                    stream=self.stream,
                )

                for idx, result in enumerate(results):
                    frame = frame_list[idx]
                    current_ids: set = set()
                    for detection in result.boxes:
                        cls: int = int(detection.cls[0].item())
                        track_id: int | None = int(detection.id[0].item()) if detection.id is not None else None
                        if np.any(np.isnan(detection.xyxy[0].cpu().numpy())):
                            continue
                        bbox: list[int] = detection.xyxy[0].cpu().numpy().astype(int)
                        x_min, y_min, x_max, y_max = bbox
                        if cls == 0:
                            continue
                        if track_id is None:
                            continue
                        if x_min < left or x_max > right:
                            continue
                        current_ids.add(track_id)
                        if track_id not in self.balloon_track_ids.keys():
                            self.balloon_track_ids[track_id] = []
                        self.balloon_track_ids[track_id].append([x_min, x_max])
                        if len(self.balloon_track_ids[track_id]) > 5:
                            self.balloon_track_ids[track_id].pop(0)
                        cur_pairs: int = len(self.balloon_track_ids) // 2
                        ln: int = len(self.balloon_track_ids)
                        if ln % 2 == 0 and ln > 0 and cur_pairs != self.image_id:
                            last_id: int = sorted(list(self.balloon_track_ids.keys()))[-2]
                            if self.dirs == LEFT:
                                if last_id in current_ids:
                                    last_x: int = max(0, self.balloon_track_ids[last_id][-1][0] - self.balloon_offset)
                                else:
                                    last_x: int = 10
                                img_name = f"{self.path}/full_image_{self.wagon_id:05}.jpg"
                                if abs(last_x - min(img_ww, x_max + self.balloon_offset)) > int(img_ww * 0.35):
                                    im_ = np.ascontiguousarray(frame[0: bottom, last_x: min(img_ww, x_max + self.balloon_offset)])
                                else:
                                    im_ = np.ascontiguousarray(frame[0: bottom, 0: img_ww])
                                self.saving_q.put((img_name, im_))
                            else:
                                if last_id in current_ids:
                                    last_x: int = max(img_ww, self.balloon_track_ids[last_id][-1][1] + self.balloon_offset)
                                else:
                                    last_x: int = img_ww - 10
                                img_name = f"{self.path}/full_image_{self.wagon_id:05}.jpg"

                                if abs(max(0, x_min - self.balloon_offset) - last_x) > int(img_ww * 0.35):
                                    im_ = np.ascontiguousarray(frame[0: bottom, max(0, x_min - self.balloon_offset): last_x])
                                else:
                                    im_ = np.ascontiguousarray(frame[0: bottom, 0: img_ww])
                                self.saving_q.put((img_name, im_))

                            self.wagon_id += 1
                            self.image_id = cur_pairs

                        if self.direction:
                            self.check_direction(tr_id=track_id)

                self.wagon_count: int = len(self.balloon_track_ids) // 2
                self.balloon_count: int = len(self.balloon_track_ids)
            except (Exception, ValueError) as err:
                log(message=f"VideoThread.track_wagons] {err}")

    def saving_frame(self):
        while self.running:
            try:
                if not self.saving_q.empty():
                    os.makedirs(self.path, exist_ok=True)
                    os.makedirs(self.history_path, exist_ok=True)
                    img_name, frame = self.saving_q.get()
                    if frame is None or not hasattr(frame, "size") or frame.size == 0:
                        continue
                    frame = np.ascontiguousarray(frame)
                    cv2.imwrite(img_name, frame)
                    cv2.imwrite(f"{self.history_path}/{os.path.basename(img_name)}", frame)
                else:
                    time.sleep(0.05)
            except Exception as err:
                log(message=f"[VideoThread.saving_frame] {err}")
                time.sleep(0.05)

    def check_direction(self, tr_id: int) -> None:
        if tr_id in self.balloon_track_ids.keys() and len(self.balloon_track_ids[tr_id]) > 1:
            dist = self.balloon_track_ids[tr_id][0][0] - self.balloon_track_ids[tr_id][-1][0]
            if dist > 0:
                self.dirs = LEFT
                self.direction = False
            elif dist < 0:
                self.dirs = RIGHT
                self.direction = False
            else:
                self.direction = True
            if self.dirs == LEFT:
                self.direction_signal.emit(self.name, 10)
            elif self.dirs == RIGHT:
                self.direction_signal.emit(self.name, -10)

    def get_last_frame(self) -> None:
        while self.running:
            if self.attempt > 5:
                self.disconnected_signal.emit(self.name)
            try:
                container: av.container.InputContainer = av.open(
                    self.cam_url,
                    options={
                        'rtsp_transport': 'tcp',
                        'rtsp_flags': 'prefer_tcp',
                        'stimeout': '30000000',
                        'fflags': 'nobuffer+discardcorrupt',
                        'flags': 'low_delay',
                        'reorder_queue_size': '0',
                        'max_delay': '0',
                    }
                )

                for pkt in container.decode(video=0):
                    if not self.running:
                        break
                    self.attempt = 0
                    try:
                        frame = pkt.to_ndarray(format='bgr24')
                    except (Exception, ValueError):
                        continue
                    frame = np.ascontiguousarray(frame)
                    if self.frames.full():
                        self.frames.get()
                    self.frames.put(frame)

                    self.count += 1
                    if self.count % self.skip == 0:
                        if self.buffer.full():
                            self.buffer.get()
                        self.buffer.put(frame)

                    time.sleep(0.005)
                container.close()
            except (Exception, ValueError) as err:
                self.attempt += 1
                log(message=f"[VideoThread.get_last_frame] {err}")

    @staticmethod
    def to_pixmap(img: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def stop(self) -> None:
        self.running = False

    def clear_data(self):
        self.balloon_track_ids: dict = {}
        self.direction: bool = True
        self.dirs: str | None = None
        self.count: int = 0
        self.history_path: str = f"{self.name}_history_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        self.wagon_count: int = 0
        self.balloon_count: int = 0
        self.wagon_id: int = 1
        self.image_id: int = 0

    @pyqtSlot(float)
    def update_conf(self, cnf: float):
        self.d_conf: float = cnf

    @pyqtSlot(dict)
    def update_parameter(self, data: dict):
        if B_TOP in data.keys():
            self.top: int = data.get(B_TOP, top_offset)
        if B_BOTTOM in data.keys():
            self.bottom: int = data.get(B_BOTTOM, bottom_offset)
        if B_LEFT in data.keys():
            self.left: int = data.get(B_LEFT, left_offset)
        if B_RIGHT in data.keys():
            self.right: int = data.get(B_RIGHT, right_offset)
        if B_OFFSET in data.keys():
            self.balloon_offset: int = data.get(B_OFFSET, default_balloon_offset)
        if BUFFER in data.keys():
            self.buffer_size: int = data.get(BUFFER, default_buffer)
        if BATCH in data.keys():
            self.batch_size: int = data.get(BATCH, default_batch)
        if SKIP in data.keys():
            self.skip: int = data.get(SKIP, default_skip)

        self.half: bool = data.get(HALF, False)
        self.stream: bool = data.get(STREAM, False)


class SaveCamURLThread(QThread):
    save_signal: pyqtSignal = pyqtSignal(str, str, bool)
    error_signal: pyqtSignal = pyqtSignal(str, str)

    def __init__(self, name: str, url: str = default_cam_url):
        super().__init__()
        self.cam_url: str = url
        self.name: str = name
        self.ip, self.port = get_ip_and_port(url)

    def run(self):
        try:
            result: bool = check_rtsp_connection(ip=self.ip, port=self.port, timeout=1)
            self.save_signal.emit(self.name, self.cam_url, result)
        except (Exception, TimeoutError) as err:
            log(message=f"[SaveCamURLThread.run] {err}")
            self.save_signal.emit(self.name, self.cam_url, False)
            self.error_signal.emit(self.name, str(err))
        finally:
            self.finished.emit()


class Switch(QCheckBox):

    def __init__(self, parent=None, text: str = "", size: int = 40, t_offset: int = 10):
        super().__init__(parent)
        self._width = size
        self.setText(text)

        self._height = int(size * 0.55)
        self._margin = int(size * 0.07)
        self._circle_diameter = self._height - 2 * self._margin

        self._top_offset = int(t_offset)

        self._off_position = self._margin
        self._on_position = self._width - self._circle_diameter - self._margin

        self.setFixedHeight(self._height + self._top_offset)

        self._handle_position = self._off_position

        self._animation = QPropertyAnimation(self, b"handle_position", self)
        self._animation.setDuration(100)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)

        self.stateChanged.connect(self.start_transition)
        self.setMinimumWidth(300)

    def start_transition(self, value):
        if value == Qt.CheckState.Checked.value:
            self._animation.setEndValue(self._on_position)
        else:
            self._animation.setEndValue(self._off_position)
        self._animation.start()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        switch_rect = QRect(20, self._top_offset, self._width, self._height)

        if not self.isEnabled():
            bg_color = QColor("#aaa")
        elif self.isChecked():
            bg_color = QColor("#007CF0")
        else:
            bg_color = QColor("#ccc")

        painter.setBrush(bg_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(switch_rect, self._height / 2, self._height / 2)

        handle_x = switch_rect.left() + int(self._handle_position)
        painter.setBrush(QColor(text_color))
        painter.drawEllipse(handle_x, self._top_offset + self._margin,
                            self._circle_diameter, self._circle_diameter)

        text_rect = QRect(
            switch_rect.right() + 8,
            self._top_offset,  # matn ham offset bilan birga pastda
            self.width() - switch_rect.right() - 8,
            self._height
        )

        fontt = QFont(font, 12)
        fontt.setWeight(QFont.Weight.Medium)
        painter.setFont(fontt)
        painter.setPen(QColor(text_color))
        fm = QFontMetrics(fontt)
        elided = fm.elidedText(self.text(), Qt.TextElideMode.ElideRight, text_rect.width())

        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, elided)
        painter.end()

    def get_handle_position(self):
        return self._handle_position

    def set_handle_position(self, pos):
        self._handle_position = pos
        self.update()

    def mousePressEvent(self, event):
        super().mousePressEvent(event)

    handle_position = pyqtProperty(int, fget=get_handle_position, fset=set_handle_position)


class SideWidget(QWidget):

    def __init__(self):
        super().__init__()
        self.setObjectName("side_widget")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(side_style)

        content: QWidget = QWidget()
        content.setObjectName("content")
        content.setStyleSheet(side_style)
        self.lt: QVBoxLayout = QVBoxLayout()
        self.lt.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        content.setLayout(self.lt)
        scroll.setWidget(content)

        main_layout: QVBoxLayout = QVBoxLayout(self)
        main_layout.addWidget(scroll)

        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding))

        self.setStyleSheet(side_style)


class AspectRatioLabel(QLabel):
    main_signal: pyqtSignal = pyqtSignal()

    def __init__(self, w_ratio: int = 16, h_ratio: int = 9,
                 balloon_rect: tuple[int | None, int | None, int | None, int | None] = (None, None, None, None),
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._w_ratio: int = w_ratio
        self._h_ratio: int = h_ratio

        self.balloon_rect: tuple[int | None, int | None, int | None, int | None] = balloon_rect
        self.draw_text: str = ""
        self.text_color: QColor = QColor("#57b956")
        self.id_color: QColor = QColor("#0078d7")
        self.balloon_color: QColor = QColor("#42f7c0")
        self.line_width: int = 2

        self.start_btn: QPushButton = QPushButton()
        self.start_btn.setIcon(start_icon)
        self.start_btn.setIconSize(icon_size)
        self.start_btn.setObjectName("start")
        self.start_btn.setStyleSheet(camera_style)
        self.start_btn.setContentsMargins(0, 0, 0, 0)

        self.settings_btn: QPushButton = QPushButton()
        self.settings_btn.setIcon(settings_icon)
        self.settings_btn.setIconSize(icon_size)
        self.settings_btn.setObjectName("settings")
        self.settings_btn.setStyleSheet(camera_style)
        self.settings_btn.setContentsMargins(0, 0, 0, 0)

        self.menu: QMenu = QMenu(self)
        self.setObjectName("settings_menu")
        self.setStyleSheet(style)

        self.settings_action: QAction = QAction(QIcon("img/settings-icon.png"), "Kamera sozlamasi", self)
        self.add_action: QAction = QAction(QIcon("img/plus-icon.png"), "Kamerani qo'shish", self)
        self.delete_action: QAction = QAction(QIcon("img/block-icon.png"), "Kamerani o'chirish", self)
        self.update_action: QAction = QAction(QIcon("img/refresh.png"), "Qayta bog'lanish", self)

        self.menu.addAction(self.settings_action)
        self.menu.addAction(self.add_action)
        self.menu.addAction(self.delete_action)
        self.menu.addAction(self.update_action)

        self.settings_btn.clicked.connect(self.show_menu)

        self.setObjectName("aspect")
        self.setStyleSheet(camera_style)

        self.lt: QHBoxLayout = QHBoxLayout()
        self.lt.addWidget(self.start_btn, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.lt.addWidget(self.settings_btn, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.setLayout(self.lt)
        self.setScaledContents(True)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored))
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

    def show_menu(self):
        pos = self.settings_btn.mapToGlobal(QPoint(-self.menu.width(), self.settings_btn.height()))
        self.menu.exec(pos)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        self.main_signal.emit()
        super().mouseDoubleClickEvent(event)

    def setPixmap(self, a0: QPixmap):
        frame_lbl_width: int = self.width()
        pixmap_width: int = a0.width()
        radius: int = int(pixmap_width * 14 / frame_lbl_width)
        a0 = rounded_pixmap(a0, radius=radius)
        super().setPixmap(a0)

    def set_lines(self, balloon_rect: tuple[int | None, int | None, int | None, int | None] = (None, None, None, None)):
        self.balloon_rect = balloon_rect
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)

        balloon_top, balloon_left, balloon_bottom, balloon_right = self.balloon_rect

        painter: QPainter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w: int = self.width()
        h: int = self.height()

        if all([r is not None for r in self.balloon_rect]):
            balloon_left_px = int(w * balloon_left / 100)
            balloon_right_px = w - int(w * balloon_right / 100)
            balloon_top_px = int(h * balloon_top / 100)
            balloon_bottom_px = h - int(h * balloon_bottom / 100)

            balloon_pen = QPen(QColor(self.balloon_color))
            balloon_pen.setWidth(self.line_width)
            painter.setPen(balloon_pen)

            painter.drawRoundedRect(balloon_left_px, balloon_top_px, balloon_right_px - balloon_left_px,
                                    balloon_bottom_px - balloon_top_px, 10, 10)
        if self.draw_text:
            painter.setFont(QFont(font, 16, weight=QFont.Weight.Bold))
            painter.setPen(QPen(QColor("#0000FF")))

            metrics = painter.fontMetrics()
            text_width = metrics.horizontalAdvance(self.draw_text)
            text_height = metrics.height()
            ascent = metrics.ascent()

            padding = 4
            rect_x = 25 - padding
            rect_y = 40 - ascent - padding
            rect_w = text_width + padding * 2
            rect_h = text_height + padding * 2

            painter.setBrush(QColor("#FFFFFF"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect_x, rect_y, rect_w, rect_h, 6, 6)

            painter.setPen(QColor("#0000FF"))
            painter.drawText(25, 40, self.draw_text)

        painter.end()

    def resizeEvent(self, event):
        w = event.size().width()
        h = int(w * self._h_ratio / self._w_ratio)

        if h != self.height():
            self.setFixedHeight(h)

        super().resizeEvent(event)


class HoverIconButton(QPushButton):

    def __init__(self, icon: QIcon, size: int = 40, eye__icon: QIcon = eye_icon, parent=None):
        super().__init__(parent)
        self.setIcon(icon)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lt: QVBoxLayout = QVBoxLayout()
        lt.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.setLayout(lt)

        self.eye_label: QLabel = QLabel()
        lt.addWidget(self.eye_label)
        if eye__icon is None:
            self.eye_label.setPixmap(QPixmap("img/eye.png").scaled(
                size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))
        else:
            self.eye_label.setPixmap(eye__icon.pixmap(size, size))

        self.eye_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.eye_label.setStyleSheet(
            "background-color: rgba(255, 255, 255, 80); border-radius: 8px; padding: 0px; margin: 0px;")
        self.eye_label.setVisible(False)

    def enterEvent(self, event):
        self.eye_label.setVisible(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.eye_label.setVisible(False)
        super().leaveEvent(event)


class Table(QWidget):

    def __init__(self):
        super().__init__()
        self.main_lt: QVBoxLayout = QVBoxLayout()
        self.header_lt: QHBoxLayout = QHBoxLayout()
        self.main_lt.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.main_lt.addLayout(self.header_lt)
        self.setLayout(self.main_lt)
        self.main_lt.setSpacing(0)

        self.row_id: int = 0

        self.images: list[str] = []

        self.id_lbl: QLabel = QLabel("ID")
        self.id_lbl.setObjectName("header_l")
        self.id_lbl.setStyleSheet(table_style)
        self.id_lbl.setFixedHeight(row_height)

        self.wagon_id_lbl: QLabel = QLabel("Raqami")
        self.wagon_id_lbl.setObjectName("header")
        self.wagon_id_lbl.setStyleSheet(table_style)
        self.wagon_id_lbl.setFixedHeight(row_height)

        self.wagon_image_lbl: QLabel = QLabel("Vagon rasmi")
        self.wagon_image_lbl.setObjectName("header")
        self.wagon_image_lbl.setStyleSheet(table_style)
        self.wagon_image_lbl.setFixedHeight(row_height)

        self.wagon_id_image_lbl: QLabel = QLabel("Vagon raqami")
        self.wagon_id_image_lbl.setObjectName("header_id")
        self.wagon_id_image_lbl.setStyleSheet(table_style)
        self.wagon_id_image_lbl.setFixedHeight(row_height)

        self.wagon_type_lbl: QLabel = QLabel("Vagon turi")
        self.wagon_type_lbl.setObjectName("header_r")
        self.wagon_type_lbl.setStyleSheet(table_style)
        self.wagon_type_lbl.setFixedHeight(row_height)

        self.header_lt.addWidget(self.id_lbl, 1)
        self.header_lt.addWidget(self.wagon_id_lbl, 4)
        self.header_lt.addWidget(self.wagon_image_lbl, 4)
        self.header_lt.addWidget(self.wagon_id_image_lbl, 4)
        self.header_lt.addWidget(self.wagon_type_lbl, 7)
        self.header_lt.setSpacing(0)

        self.scroll_content: QWidget = QWidget()
        self.layout__: QVBoxLayout = QVBoxLayout(self.scroll_content)
        self.scroll_content.setObjectName("central")
        self.scroll_content.setStyleSheet(table_style)
        self.layout__.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.layout__.setSpacing(0)

        self.scroll_area: QScrollArea = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.scroll_area.setWidget(self.scroll_content)
        self.scroll_area.setStyleSheet(table_style)
        self.main_lt.addWidget(self.scroll_area)

        self.layout__.setContentsMargins(0, 0, 0, 0)
        self.scroll_area.setContentsMargins(0, 0, 0, 0)
        self.scroll_content.setContentsMargins(0, 0, 0, 0)

    def add_row(self, data: dict):
        lt: QHBoxLayout = QHBoxLayout()
        lt.setContentsMargins(0, 0, 0, 0)
        lt.setSpacing(0)

        self.row_id += 1

        wd: QWidget = QWidget()
        wd.setObjectName("item_row")
        wd.setStyleSheet(table_style)
        wd.setContentsMargins(0, 0, 0, 0)
        wd.setLayout(lt)

        folder_name: str = "success"
        os.makedirs(folder_name, exist_ok=True)

        wagonNumber: str = str(data.get(wagon_number, num_count * identifier)).replace(identifier, "0")
        wagonType: str = get_wagon_type(wagonNumber)

        wagon_image_np: np.ndarray | None = resize_img(
            img_res=data.get(wagon_np_image, np.zeros((450, 800, 3), dtype=np.uint8)), w=800
        )
        wagon_id_image_np: np.ndarray | None = resize_img(
            img_res=data.get(wagon_id_np_image, np.zeros((240, 800, 3), dtype=np.uint8)), w=800
        )

        wagon_img_name = f"{folder_name}/{wagonNumber}_{self.row_id}_image.jpg"
        wagon_id_img_name = f"{folder_name}/{wagonNumber}_{self.row_id}_id.jpg"
        if wagon_image_np is not None:
            cv2.imwrite(wagon_img_name, wagon_image_np)
        else:
            wagon_image_np = np.zeros((450, 800, 3), dtype=np.uint8)
            cv2.imwrite(wagon_img_name, wagon_image_np)
        if wagon_id_image_np is not None:
            cv2.imwrite(wagon_id_img_name, wagon_id_image_np)
        else:
            wagon_id_image_np = np.zeros((240, 800, 3), dtype=np.uint8)
            cv2.imwrite(wagon_id_img_name, wagon_id_image_np)

        w1: int = 120
        h1: int = 50
        w2: int = 160
        h2: int = 40

        wagonImagePixmap: QPixmap = cv2_to_qpixmap(wagon_image_np, fmt=True).scaled(
            w1, h1, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        wagonIdImagePixmap: QPixmap = cv2_to_qpixmap(wagon_id_image_np, fmt=False).scaled(
            w2, h2, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        wagonImagePixmapRounded = rounded_pixmap(pixmap=wagonImagePixmap, radius=8)
        wagonIdImageRounded = rounded_pixmap(pixmap=wagonIdImagePixmap, radius=8)
        wagonImageIcon: QIcon = QIcon(wagonImagePixmapRounded)
        wagonIdImageIcon: QIcon = QIcon(wagonIdImageRounded)

        id_lbl: QLabel = QLabel("ID")
        id_lbl.setObjectName("item_l")
        id_lbl.setStyleSheet(table_style)
        id_lbl.setFixedHeight(item_row_height)
        id_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        wagon_id_lbl: QLabel = QLabel()
        wagon_id_lbl.setObjectName("item")
        wagon_id_lbl.setStyleSheet(table_style)
        wagon_id_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        wagon_image_btn: HoverIconButton = HoverIconButton(icon=wagonImageIcon, size=30)
        wagon_image_btn.setObjectName("item_image")
        wagon_image_btn.setStyleSheet(table_style)
        wagon_image_btn.setIconSize(QSize(w1, h1))
        wagon_image_btn.clicked.connect(lambda _, nx=wagon_img_name: self.show_image(nm=nx))

        wagon_id_image_btn: HoverIconButton = HoverIconButton(icon=wagonIdImageIcon, size=30)
        wagon_id_image_btn.setObjectName("item_id_image")
        wagon_id_image_btn.setStyleSheet(table_style)
        wagon_id_image_btn.setIconSize(QSize(w2, h2))
        wagon_id_image_btn.clicked.connect(lambda _, nx=wagon_id_img_name: self.show_id(nm=nx))

        wid1: QWidget = QWidget()
        wid2: QWidget = QWidget()
        lt1: QVBoxLayout = QVBoxLayout()
        lt2: QVBoxLayout = QVBoxLayout()
        wid1.setLayout(lt1)
        wid2.setLayout(lt2)
        wid1.setObjectName("btn")
        wid2.setObjectName("btn")
        wid1.setStyleSheet(table_style)
        wid2.setStyleSheet(table_style)
        lt1.addWidget(wagon_image_btn, alignment=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        lt2.addWidget(wagon_id_image_btn, alignment=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

        wagon_type_lbl: QLabel = QLabel()
        wagon_type_lbl.setObjectName("item_r")
        wagon_type_lbl.setStyleSheet(table_style)
        wagon_type_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        id_lbl.setText(str(self.row_id))
        wagon_id_lbl.setText(wagonNumber)
        wagon_type_lbl.setText(wagonType)

        lt.addWidget(id_lbl, 1)
        lt.addWidget(wagon_id_lbl, 4)
        lt.addWidget(wid1, 4)
        lt.addWidget(wid2, 4)
        lt.addWidget(wagon_type_lbl, 7)
        
        self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        )
        
        self.layout__.addWidget(wd)

    def show_id(self, nm: str):
        modal_window: QDialog = QDialog(self)
        modal_window.setWindowTitle("Raqam rasmi")
        modal_window.setWindowModality(Qt.WindowModality.ApplicationModal)
        modal_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        modal_window.setStyleSheet(modal_style)
        modal_window.setFixedSize(QSize(640, 144))
        lt: QVBoxLayout = QVBoxLayout()
        img_lbl: QLabel = QLabel()
        img_lbl.setScaledContents(True)
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        if os.path.isfile(nm) and nm.endswith(".jpg"):
            img_lbl.setPixmap(QPixmap(nm))
        else:
            img_lbl.setFont(QFont(font, 30, QFont.Weight.Bold))
            img_lbl.setText("Rasm topilmadi")

        lt.addWidget(img_lbl)
        modal_window.setLayout(lt)
        modal_window.exec()

    def show_image(self, nm: str):
        modal_window: QDialog = QDialog(self)
        modal_window.setWindowTitle("Vagon rasmi")
        modal_window.setWindowModality(Qt.WindowModality.ApplicationModal)
        modal_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        modal_window.setStyleSheet(modal_style)
        modal_window.setFixedSize(QSize(1280, 720))
        lt: QVBoxLayout = QVBoxLayout()
        img_lbl: QLabel = QLabel()
        img_lbl.setScaledContents(True)
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        if os.path.isfile(nm) and nm.endswith(".jpg"):
            img_lbl.setPixmap(QPixmap(nm))
        else:
            img_lbl.setFont(QFont(font, 30, QFont.Weight.Bold))
            img_lbl.setText("Rasm topilmadi")

        lt.addWidget(img_lbl)
        modal_window.setLayout(lt)
        modal_window.exec()

    def clear_(self):
        while self.layout__.count():
            item = self.layout__.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        self.row_id = 0
        self.images.clear()


class TopWidget(QWidget):

    def __init__(self):
        super().__init__()
        self.lt: QHBoxLayout = QHBoxLayout()
        self.setFixedHeight(45)

        self.fps_lbl: QLabel = QLabel("FPS: 0.0")
        self.fps_lbl.setObjectName("fps")
        self.fps_lbl.setStyleSheet(camera_style)

        self.time_lbl: QLabel = QLabel("00:01:00")
        self.time_lbl.setObjectName("time")
        self.time_lbl.setStyleSheet(camera_style)

        self.name_lbl: QLabel = QLabel("Kamera 1")
        self.name_lbl.setObjectName("name")
        self.name_lbl.setStyleSheet(camera_style)

        self.lt.addWidget(self.name_lbl, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.lt.addWidget(self.time_lbl, alignment=Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignTop)
        self.lt.addWidget(self.fps_lbl, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

        self.setLayout(self.lt)


class CenterWidget(QWidget):

    def __init__(self):
        super().__init__()
        self.lt: QHBoxLayout = QHBoxLayout()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(130)

        self.count_lbl: QLabel = QLabel("\U0001F686  Soni: 0")
        self.count_lbl.setObjectName("count")
        self.count_lbl.setStyleSheet(camera_style)
        self.count_lbl.setFixedWidth(250)
        self.count_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.wagon_id_lbl: QLabel = QLabel()
        self.wagon_id_lbl.setObjectName("number")
        self.wagon_id_lbl.setStyleSheet(camera_style)
        self.wagon_id_lbl.setFixedWidth(250)
        self.wagon_id_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

        self.id_image_lbl: QLabel = QLabel()
        self.id_image_lbl.setObjectName("id_image")
        self.id_image_lbl.setStyleSheet(camera_style)
        self.id_image_lbl.setScaledContents(True)
        self.id_image_lbl.setFixedSize(QSize(190, 90))

        self.direction_text_lbl: QLabel = QLabel("Yo'nalish: ")
        self.direction_text_lbl.setObjectName("direction_text")
        self.direction_text_lbl.setStyleSheet(camera_style)

        self.direction_lbl: QLabel = QLabel()
        self.direction_lbl.setObjectName("direction")
        self.direction_lbl.setStyleSheet(camera_style)
        self.direction_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        v1_lt: QVBoxLayout = QVBoxLayout()
        v2_lt: QVBoxLayout = QVBoxLayout()
        h1_lt: QHBoxLayout = QHBoxLayout()
        h2_lt: QHBoxLayout = QHBoxLayout()
        h2_lt.setAlignment(Qt.AlignmentFlag.AlignLeft)
        v1_lt.addLayout(h1_lt)
        v1_lt.addLayout(h2_lt)

        h1_lt.addWidget(self.wagon_id_lbl, alignment=Qt.AlignmentFlag.AlignLeft)
        h2_lt.addWidget(self.count_lbl)
        h2_lt.addWidget(self.direction_text_lbl)
        h2_lt.addWidget(self.direction_lbl)
        v2_lt.addWidget(self.id_image_lbl, alignment=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

        self.lt.addLayout(v1_lt, 4)
        self.lt.addLayout(v2_lt, 1)
        self.setLayout(self.lt)
        self.setObjectName("center_widget")
        self.setStyleSheet(camera_style)


class CameraWidget(QWidget):

    def __init__(self, data: dict):
        super().__init__()
        self.lt: QVBoxLayout = QVBoxLayout()
        self.lt.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.top_widget: TopWidget = TopWidget()
        self.frame_lbl: AspectRatioLabel = AspectRatioLabel()
        self.center_widget: CenterWidget = CenterWidget()
        self.table: Table = Table()

        self.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding))

        self.lt.addWidget(self.top_widget, 1)
        self.lt.addWidget(self.frame_lbl, 5)
        self.lt.addWidget(self.center_widget, 3)
        self.lt.addWidget(self.table, 4)

        self.top_widget.name_lbl.setText(data.get(NAME, "Kamera"))
        self.top_widget.time_lbl.setText(data.get(SEND_TIME, "00:01:30"))

        self.setObjectName("camera_widget")
        self.setStyleSheet(camera_style)
        self.setLayout(self.lt)


class App(QMainWindow):

    def __init__(self):
        super().__init__()
        self.dark_theme: bool = True
        self.current_widget: CameraWidget | None = None
        self.current_name: CameraWidget | None = None
        self.current_data: CameraWidget | None = None

        self.login_name: str = get_username(file_path="settings/login_name.bin")
        self.login_password: str = get_password(file_path="settings/login_password.bin")

        self.dark_theme: bool = get_theme(file_path="settings/theme.bin")
        self.d_conf: float = get_conf(file_path="settings/det_conf.bin")
        self.r_conf: float = get_conf(file_path="settings/rec_conf.bin")
        self.station_code: str = get_station_code(file_path="settings/station_code.bin")
        self.SEND_TIME: int = get_send_time(file_path="settings/send.bin")
        self.send_time: str = f"{self.SEND_TIME // 3600:02}:{(self.SEND_TIME % 3600) // 60:02}:{self.SEND_TIME % 60:02}"

        self.side_widget: SideWidget = SideWidget()

        self.main_layout: QHBoxLayout = QHBoxLayout()
        central_widget: QWidget = QWidget()

        self.cameras: dict = {}

        cameras: dict[str, dict] = db.get_all_camera()
        if not cameras:
            self.current_widget: CameraWidget = CameraWidget(default_data)
            self.current_name: str = "Kamera X"
            self.current_data: dict = default_data

        first = True
        for cam_name, dt in cameras.items():
            self.cameras[cam_name] = dt
            self.cameras[cam_name][RUNNING] = False
            self.cameras[cam_name][SEND_TIME] = self.send_time
            if first:
                self.current_name = cam_name
                self.current_data = dt
                self.current_widget = CameraWidget(data=dt)
                self.cameras[cam_name][WIDGET] = self.current_widget
                self.current_widget.setMaximumWidth(MAX_WIDTH_C)
                first = False
            else:
                self.cameras[cam_name][WIDGET] = CameraWidget(data=dt)
                self.cameras[cam_name][WIDGET].setMaximumWidth(MAX_WIDTH_S)
                self.cameras[cam_name][WIDGET].setMinimumWidth(540)
                self.cameras[cam_name][WIDGET].center_widget.hide()
                self.cameras[cam_name][WIDGET].table.hide()
                self.side_widget.lt.addWidget(self.cameras[cam_name][WIDGET])

            self.cameras[cam_name][DIRECTION] = None
            self.cameras[cam_name][SENDING_DATA] = {
                wagon_enteredat: time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                wagon_all_count: 0,
                wagons_list: []
            }

            self.cameras[cam_name][WIDGET].frame_lbl.main_signal.connect(
                lambda n=cam_name: self.swap_widget(next_name=n)
            )
            self.cameras[cam_name][WIDGET].frame_lbl.start_btn.clicked.connect(
                lambda _, x=cam_name: self.start_video(name=x)
            )
            self.cameras[cam_name][CAM_SAVE_THREAD] = SaveCamURLThread(
                name=cam_name,
                url=dt.get(CAM_URL, default_cam_url)
            )
            self.cameras[cam_name][CAM_SAVE_THREAD].save_signal.connect(self.save_cam_url_response)
            self.cameras[cam_name][CAM_SAVE_THREAD].error_signal.connect(self.save_cam_url_error)
            self.cameras[cam_name][WIDGET].frame_lbl.update_action.triggered.connect(
                lambda _, ur=self.cameras[cam_name][CAM_URL], y=cam_name: self.save_cam_url(name=y, url=ur)
            )
            self.cameras[cam_name][WIDGET].frame_lbl.delete_action.triggered.connect(
                lambda _, y=cam_name: self.delete_camera(name=y)
            )
            self.cameras[cam_name][WIDGET].frame_lbl.settings_action.triggered.connect(
                lambda _, y=cam_name: self.open_special_settings_window(name=y)
            )
            self.cameras[cam_name][WIDGET].frame_lbl.add_action.triggered.connect(self.add_camera_dialog)

        self.login_thread: LoginThread = LoginThread(
            data={
                "login": self.login_name,
                "password": self.login_password
            }
        )
        self.login_thread.login_signal.connect(self.login_response)
        self.login_thread.start()

        self.menu: QMenuBar = QMenuBar()
        self.menu.setStyleSheet(style)
        settings_action: QAction = QAction(settings_icon, "", self)
        settings_action.triggered.connect(self.open_settings_dialog)
        self.menu.addAction(settings_action)
        self.setMenuBar(self.menu)

        self.setMinimumWidth(1440)
        self.setMinimumHeight(800)

        left_layout: QVBoxLayout = QVBoxLayout()
        right_layout: QVBoxLayout = QVBoxLayout()

        self.main_layout.addLayout(left_layout, 16)
        self.main_layout.addLayout(right_layout, 7)

        for nm, dt in self.cameras.items():
            self.cameras[nm][CAM_SAVE_THREAD].start()

        left_layout.addWidget(self.current_widget)
        right_layout.addWidget(self.side_widget)

        central_widget.setLayout(self.main_layout)
        self.setStyleSheet(style)
        self.setCentralWidget(central_widget)
        self.start_timers()

    def swap_widget(self, next_name: str):
        if next_name == self.current_name:
            return

        main_w = self.current_widget
        next_w = self.cameras[next_name][WIDGET]

        left_layout = self.main_layout.itemAt(0).layout()
        right_layout: QVBoxLayout = self.side_widget.lt

        left_layout.removeWidget(main_w)
        right_layout.addWidget(main_w)
        main_w.center_widget.hide()
        main_w.table.hide()
        main_w.setMaximumWidth(MAX_WIDTH_S)
        main_w.setMinimumWidth(540)
        next_w.setMaximumWidth(MAX_WIDTH_C)

        right_layout.removeWidget(next_w)
        left_layout.addWidget(next_w)
        next_w.center_widget.show()
        next_w.table.show()

        main_w.frame_lbl.settings_btn.show()
        next_w.frame_lbl.settings_btn.show()
        main_w.frame_lbl.start_btn.show()
        next_w.frame_lbl.start_btn.show()

        self.current_widget = next_w
        self.current_name = next_name
        self.current_data = self.cameras[next_name]

    def start_timers(self, nm: str = None):
        if nm is not None:
            self.cameras[nm][TIMER] = QTimer(self)
            self.cameras[nm][TIMER].timeout.connect(lambda: self.check_timer(name=nm))
            self.cameras[nm][TIMER].start(1000)
            return
        for name, dt in self.cameras.items():
            self.cameras[name][TIMER] = QTimer(self)
            self.cameras[name][TIMER].timeout.connect(lambda n=name: self.check_timer(name=n))
            self.cameras[name][TIMER].start(1000)

    def check_timer(self, name: str):
        if len(self.cameras[name][SENDING_DATA].get(wagons_list, [])) > 0:
            self.cameras[name][SEND_TIME] = timer_back(self.cameras[name][SEND_TIME])
        if self.cameras[name][SEND_TIME] == "00:00:00":
            self.send_data(name=name)
            self.cameras[name][SEND_TIME] = self.send_time

        self.cameras[name][WIDGET].top_widget.time_lbl.setText(self.cameras[name][SEND_TIME])

    def send_data(self, name: str):
        if len(self.cameras[name][SENDING_DATA].get(wagons_list, [])) > 0:
            if self.cameras[name][DIRECTION] is None:
                self.cameras[name][DIRECTION] = EXIT

            self.cameras[name][SENDING_DATA][direction] = self.cameras[name][DIRECTION]
            self.cameras[name][SENDING_DATA][station_name] = self.station_code
            self.save_json(name=name)
            self.cameras[name][SEND_TIME] = self.send_time
            self.cameras[name][UPLOAD_THREAD]: UploadThread = UploadThread(name=name,
                                                                           data=self.cameras[name][SENDING_DATA])
            self.cameras[name][UPLOAD_THREAD].message_signal.connect(self.upload_response)
            self.cameras[name][UPLOAD_THREAD].success_signal.connect(self.send_success)
            self.cameras[name][UPLOAD_THREAD].start()

    def upload_response(self, name: str, msg: str):
        show_message(
            title="Xabar",
            message=f"[{name}] Xabar {self.cameras[name][CAM_URL]} {msg}",
            icon=None
        )

    def save_json(self, name: str):
        try:
            os.makedirs("data", exist_ok=True)
            with open(f"data/{name}_{time.strftime('%Y-%m-%d %H.%M.%S')}.json", "w", encoding="utf-8") as f:
                json.dump(self.cameras[name][SENDING_DATA], f, indent=4)
            log(message=f"data/{name}_{time.strftime('%Y-%m-%d %H.%M.%S')}.json File saved", level=INFO)
        except (Exception, ValueError) as err:
            show_message(
                title="Xabar",
                message=f"[{name}] Xatolik sodir bo'ldi. \n{err}"
            )

    def send_success(self, name: str, ans: bool):
        if ans:
            log(
                message=f"[{name}] Data sent: success count: {len(self.cameras[name][SENDING_DATA].get(wagons_list, []))}",
                level="INFO"
            )
            self.cameras[name][DIRECTION] = None
            if self.cameras[name].get(DATA_THREAD) is not None:
                if self.cameras[name][DATA_THREAD].running:
                    self.cameras[name][DATA_THREAD].tracker.sent_wagon_ids = []
            self.cameras[name][WIDGET].center_widget.direction_lbl.clear()
            self.cameras[name][WIDGET].center_widget.id_image_lbl.clear()
            self.cameras[name][WIDGET].center_widget.wagon_id_lbl.clear()
            self.cameras[name][WIDGET].center_widget.count_lbl.setText("\U0001F686  Soni: 0")
            self.cameras[name][WIDGET].table.clear_()
            self.cameras[name][SENDING_DATA] = {
                wagon_enteredat: time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                wagon_all_count: 0,
                wagons_list: []
            }
            if self.cameras[name].get(VIDEO_THREAD) is not None:
                if self.cameras[name][VIDEO_THREAD].running:
                    self.cameras[name][VIDEO_THREAD].clear_data()

    def open_settings_dialog(self):
        modal_window: QDialog = QDialog(self)
        modal_window.setWindowTitle("Sozlamalar")
        modal_window.setWindowModality(Qt.WindowModality.ApplicationModal)
        modal_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        modal_window.setFixedSize(QSize(1280, 750))
        modal_window.setWindowIcon(window_icon)
        modal_window.setStyleSheet(modal_style)

        det_validator: QDoubleValidator = QDoubleValidator(min_det_conf, max_det_conf, 2, self)
        det_validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        det_validator.setLocale(QLocale(QLocale.Language.English))

        rec_validator: QDoubleValidator = QDoubleValidator(min_rec_conf, max_rec_conf, 2, self)
        rec_validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        rec_validator.setLocale(QLocale(QLocale.Language.English))

        tm_validator: QIntValidator = QIntValidator(min_time, max_time, self)

        central_widget = QWidget()
        central_widget.setObjectName("settings_central")

        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(30)
        shadow.setOffset(0, 0)
        shadow.setColor(QColor(30, 73, 73, 150))
        central_widget.setGraphicsEffect(shadow)

        central_lt = QVBoxLayout()
        central_lt.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        central_widget.setLayout(central_lt)
        central_widget.setFixedSize(QSize(920, 580))

        send_time_lbl: QLabel = QLabel(f"Interval [{min_time} - {max_time}]")
        send_time_lbl.setObjectName("text0")
        send_time_lbl.setStyleSheet(modal_style)

        send_time_edit: QLineEdit = QLineEdit()
        send_time_edit.setObjectName("edit")
        send_time_edit.setStyleSheet(modal_style)
        send_time_edit.setValidator(tm_validator)
        send_time_edit.setText(str(self.SEND_TIME))

        station_code_lbl: QLabel = QLabel("Stansiya kodi")
        station_code_lbl.setObjectName("text")
        station_code_lbl.setStyleSheet(modal_style)

        station_code_edit: QLineEdit = QLineEdit()
        station_code_edit.setObjectName("edit")
        station_code_edit.setStyleSheet(modal_style)
        station_code_edit.setText(self.station_code)

        det_conf_lbl: QLabel = QLabel(f"ID aniqligi [{min_det_conf} - {max_det_conf}]")
        det_conf_lbl.setObjectName("text")
        det_conf_lbl.setStyleSheet(modal_style)

        det_conf_edit: QLineEdit = QLineEdit()
        det_conf_edit.setObjectName("edit")
        det_conf_edit.setStyleSheet(modal_style)
        det_conf_edit.setValidator(det_validator)
        det_conf_edit.setText(str(self.d_conf))

        rec_conf_lbl: QLabel = QLabel(f"Raqam aniqligi [{min_rec_conf} - {max_rec_conf}]")
        rec_conf_lbl.setObjectName("text")
        rec_conf_lbl.setStyleSheet(modal_style)

        rec_conf_edit: QLineEdit = QLineEdit()
        rec_conf_edit.setObjectName("edit")
        rec_conf_edit.setStyleSheet(modal_style)
        rec_conf_edit.setValidator(rec_validator)
        rec_conf_edit.setText(str(self.r_conf))

        login_lbl: QLabel = QLabel("Login")
        login_lbl.setObjectName("text")
        login_lbl.setStyleSheet(modal_style)

        login_edit: QLineEdit = QLineEdit()
        login_edit.setObjectName("edit")
        login_edit.setStyleSheet(modal_style)
        login_edit.setText(self.login_name)

        password_lbl: QLabel = QLabel("Parol")
        password_lbl.setObjectName("text")
        password_lbl.setStyleSheet(modal_style)

        password_edit: QLineEdit = QLineEdit()
        password_edit.setObjectName("edit")
        password_edit.setStyleSheet(modal_style)
        password_edit.setText(self.login_password)

        theme_switch: Switch = Switch(text="Dark Mode")
        theme_switch.setChecked(self.dark_theme)

        save_btn: QPushButton = QPushButton("Saqlash")
        save_btn.setObjectName("save_btn")
        save_btn.setStyleSheet(modal_style)

        save_btn.clicked.connect(lambda: self.save_settings(
            station_code=station_code_edit.text().strip(),
            send_tm=send_time_edit.text().strip(),
            d_c=det_conf_edit.text().strip(),
            r_c=rec_conf_edit.text().strip(),
            l_n=login_edit.text().strip(),
            p_w=password_edit.text().strip(),
            modal=modal_window,
        ))

        central_lt.addWidget(send_time_lbl)
        central_lt.addWidget(send_time_edit)
        central_lt.addWidget(station_code_lbl)
        central_lt.addWidget(station_code_edit)
        central_lt.addWidget(rec_conf_lbl)
        central_lt.addWidget(rec_conf_edit)
        central_lt.addWidget(det_conf_lbl)
        central_lt.addWidget(det_conf_edit)
        central_lt.addWidget(login_lbl)
        central_lt.addWidget(login_edit)
        central_lt.addWidget(password_lbl)
        central_lt.addWidget(password_edit)
        
        central_lt.addWidget(theme_switch, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        central_lt.addWidget(save_btn, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)

        lt: QVBoxLayout = QVBoxLayout(modal_window)
        lt.addWidget(central_widget)
        lt.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

        lt.setContentsMargins(0, 0, 0, 0)
        central_lt.setContentsMargins(0, 0, 0, 0)
        central_widget.setContentsMargins(0, 0, 0, 0)

        modal_window.exec()

    def add_camera_dialog(self):
        try:
            modal_window: QDialog = QDialog(self)
            modal_window.setWindowTitle("Kamera qo'shish")
            modal_window.setWindowModality(Qt.WindowModality.ApplicationModal)
            modal_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            modal_window.setFixedSize(QSize(800, 500))
            modal_window.setWindowIcon(window_icon)
            modal_window.setStyleSheet(modal_style)

            regex: QRegularExpression = QRegularExpression(r"^[A-Za-z0-9_]*$")
            validator: QRegularExpressionValidator = QRegularExpressionValidator(regex)

            central_widget = QWidget()
            central_widget.setObjectName("settings_central")

            shadow = QGraphicsDropShadowEffect()
            shadow.setBlurRadius(30)
            shadow.setOffset(0, 0)
            shadow.setColor(QColor(30, 73, 73, 150))
            central_widget.setGraphicsEffect(shadow)

            central_lt = QVBoxLayout()
            central_lt.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            central_widget.setLayout(central_lt)
            central_widget.setFixedSize(QSize(600, 400))

            name_lbl: QLabel = QLabel("Kamera nomi [A-Z, a-z, 0-9, _]")
            name_lbl.setObjectName("text0")
            name_lbl.setStyleSheet(modal_style)

            name_edit: QLineEdit = QLineEdit()
            name_edit.setObjectName("edit")
            name_edit.setStyleSheet(modal_style)
            name_edit.setText(f"CamX")
            name_edit.setValidator(validator)

            cam_url_lbl: QLabel = QLabel("Kamera URL")
            cam_url_lbl.setObjectName("text")
            cam_url_lbl.setStyleSheet(modal_style)

            cam_url_edit: QLineEdit = QLineEdit()
            cam_url_edit.setObjectName("edit")
            cam_url_edit.setStyleSheet(modal_style)
            cam_url_edit.setText(default_cam_url)

            save_btn: QPushButton = QPushButton("Qo'shish")
            save_btn.setObjectName("save_btn")
            save_btn.setStyleSheet(modal_style)
            save_btn.clicked.connect(lambda: self.add_camera(
                name=name_edit.text().strip(),
                cam_url=cam_url_edit.text().strip(),
                modal=modal_window,
            ))

            central_lt.addWidget(name_lbl)
            central_lt.addWidget(name_edit)
            central_lt.addWidget(cam_url_lbl)
            central_lt.addWidget(cam_url_edit)
            central_lt.addWidget(save_btn, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)

            lt: QVBoxLayout = QVBoxLayout(modal_window)
            lt.addWidget(central_widget)
            lt.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

            lt.setContentsMargins(0, 0, 0, 0)
            central_lt.setContentsMargins(0, 0, 0, 0)
            central_widget.setContentsMargins(0, 0, 0, 0)

            modal_window.exec()
        except (Exception, ValueError) as err:
            log(f"[MainApp.add_camera_dialog] {err}")

    def add_camera(self, name: str, cam_url: str, modal: QDialog):
        try:
            if len(name) < 3:
                show_message(message="Kamera nomi kamida 3 ta belgidan iborat bo'lishi kerak !")
                return
            rsp: dict = db.add_camera(
                name=name,
                cam_url=cam_url,
            )
            status: int = rsp.get("response", -2)
            msg: str = rsp.get('message', "---")
            if status == 1:
                self.cameras[name] = default_data
                self.cameras[name][RUNNING] = False
                self.cameras[name][SEND_TIME] = self.send_time
                self.cameras[name][DIRECTION] = None
                self.cameras[name][SENDING_DATA] = {
                    "wagon_enteredat": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "wagon_all_count": 0,
                    "wagons_list": []
                }

                self.cameras[name][WIDGET] = CameraWidget(data=default_data)
                self.cameras[name][WIDGET].top_widget.name_lbl.setText(name)
                self.cameras[name][WIDGET].setMaximumWidth(MAX_WIDTH_S)
                self.cameras[name][WIDGET].center_widget.hide()
                self.cameras[name][WIDGET].table.hide()
                self.cameras[name][WIDGET].frame_lbl.show()
                self.cameras[name][WIDGET].frame_lbl.start_btn.show()
                self.cameras[name][WIDGET].frame_lbl.settings_btn.show()
                self.cameras[name][CAM_URL] = cam_url
                self.start_timers(nm=name)

                self.cameras[name][WIDGET].frame_lbl.main_signal.connect(
                    lambda n=name: self.swap_widget(next_name=n)
                )
                self.cameras[name][WIDGET].frame_lbl.start_btn.clicked.connect(
                    lambda _, x=name: self.start_video(name=x)
                )
                self.cameras[name][CAM_SAVE_THREAD] = SaveCamURLThread(
                    name=name,
                    url=cam_url,
                )
                self.cameras[name][CAM_SAVE_THREAD].save_signal.connect(self.save_cam_url_response)
                self.cameras[name][CAM_SAVE_THREAD].error_signal.connect(self.save_cam_url_error)
                self.cameras[name][CAM_SAVE_THREAD].start()
                self.side_widget.lt.addWidget(self.cameras[name][WIDGET])
                self.cameras[name][WIDGET].frame_lbl.update_action.triggered.connect(
                    lambda _, ur=self.cameras[name][CAM_URL], y=name: self.save_cam_url(name=y, url=ur)
                )
                self.cameras[name][WIDGET].frame_lbl.delete_action.triggered.connect(
                    lambda _, y=name: self.delete_camera(name=y)
                )
                self.cameras[name][WIDGET].frame_lbl.settings_action.triggered.connect(
                    lambda _, y=name: self.open_special_settings_window(name=y)
                )
                self.cameras[name][WIDGET].frame_lbl.add_action.triggered.connect(self.add_camera_dialog)


            elif status == 0:
                show_message(
                    message=f"[{name}] {msg} Nimadir xato."
                )
            elif status == -1:
                if "UNIQUE" in msg.upper():
                    show_message(
                        message=f"[{name}] Nomli kamera allaqachon mavjud."
                    )
                else:
                    show_message(
                        message=f"[{name}] {msg} Saqlashda xatolik yuz berdi."
                    )
            elif status == -2:
                show_message(
                    message=f"[{name}] Hech qanday javob qaytmadi."
                )
            else:
                show_message(
                    message=f"[{name}] Hech qanday javob qaytmadi."
                )
        except (Exception, ValueError) as err:
            log(f"[MainApp.add_camera] {err}")
            show_message(message=f"Xatolik sodir bo'ldi. {err}")
        modal.close()

    def open_special_settings_window(self, name: str):
        try:
            modal_window: QDialog = QDialog(self)
            modal_window.setWindowTitle("Maxsus sozlamalar")
            modal_window.setWindowModality(Qt.WindowModality.ApplicationModal)
            modal_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            modal_window.setFixedSize(QSize(1400, 840))
            modal_window.setWindowIcon(window_icon)
            modal_window.setStyleSheet(modal_style)

            skip_validator: QIntValidator = QIntValidator(min_skip, max_skip, self)
            batch_validator: QIntValidator = QIntValidator(min_batch, max_batch, self)
            buffer_validator: QIntValidator = QIntValidator(min_buffer, max_buffer, self)
            bal_off_validator: QIntValidator = QIntValidator(min_balloon_offset, max_balloon_offset, self)
            side_validator: QIntValidator = QIntValidator(min_side, max_side, self)

            lt: QHBoxLayout = QHBoxLayout()
            modal_window.setLayout(lt)
            lt.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)

            central_lt1: QVBoxLayout = QVBoxLayout()
            central_lt: QHBoxLayout = QHBoxLayout()
            central_lt.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

            v1_lt: QVBoxLayout = QVBoxLayout()
            v2_lt: QVBoxLayout = QVBoxLayout()

            central_lt.addLayout(v1_lt)
            central_lt.addLayout(v2_lt)

            h11_lt: QHBoxLayout = QHBoxLayout()
            h12_lt: QHBoxLayout = QHBoxLayout()
            h13_lt: QHBoxLayout = QHBoxLayout()

            h21_lt: QHBoxLayout = QHBoxLayout()
            h22_lt: QHBoxLayout = QHBoxLayout()
            h23_lt: QHBoxLayout = QHBoxLayout()

            central_widget = QWidget()
            central_widget.setObjectName("settings_central")

            shadow = QGraphicsDropShadowEffect()
            shadow.setBlurRadius(30)
            shadow.setOffset(0, 0)
            shadow.setColor(QColor(30, 73, 73, 150))
            central_widget.setGraphicsEffect(shadow)

            central_lt1.addLayout(central_lt)
            central_widget.setLayout(central_lt1)
            central_widget.setFixedSize(QSize(1280, 720))

            cuda_lbl: QLabel = QLabel(f"CUDA: " + ("Bor" if cuda_available else "Yo'q"))
            cuda_lbl.setObjectName("text0")
            cuda_lbl.setStyleSheet(modal_style)

            half_lbl: QLabel = QLabel("Yarim aniqlik: " + ("Bor" if half_available else "Yo'q"))
            half_lbl.setObjectName("text0")
            half_lbl.setStyleSheet(modal_style)

            name_lbl: QLabel = QLabel("Kamera nomi")
            name_lbl.setObjectName("text")
            name_lbl.setStyleSheet(modal_style)

            name_edit: QLineEdit = QLineEdit()
            name_edit.setObjectName("edit")
            name_edit.setStyleSheet(modal_style)
            name_edit.setText(name)
            name_edit.setReadOnly(True)

            cam_url_lbl: QLabel = QLabel("Kamera URL (kamerani to'xtatib o'zgartirish kiritishni talab qiladi.)")
            cam_url_lbl.setObjectName("text")
            cam_url_lbl.setStyleSheet(modal_style)

            cam_url_edit: QLineEdit = QLineEdit()
            cam_url_edit.setObjectName("edit")
            cam_url_edit.setStyleSheet(modal_style)
            cam_url_edit.setText(self.cameras[name][CAM_URL])

            buffer_lbl: QLabel = QLabel(f"Buffer [{min_buffer} - {max_buffer}] (kamerani to'xtatib o'zgartirish kiritishni talab qiladi.)")
            buffer_lbl.setObjectName("text")
            buffer_lbl.setStyleSheet(modal_style)

            buffer_edit: QLineEdit = QLineEdit()
            buffer_edit.setObjectName("edit")
            buffer_edit.setStyleSheet(modal_style)
            buffer_edit.setValidator(buffer_validator)
            buffer_edit.setText(str(self.cameras[name][BUFFER]))

            batch_lbl: QLabel = QLabel(f"Batch [{min_batch} - {max_batch}]")
            batch_lbl.setObjectName("text")
            batch_lbl.setStyleSheet(modal_style)

            batch_edit: QLineEdit = QLineEdit()
            batch_edit.setObjectName("edit")
            batch_edit.setStyleSheet(modal_style)
            batch_edit.setValidator(batch_validator)
            batch_edit.setText(str(self.cameras[name][BATCH]))

            balloon_offset_lbl: QLabel = QLabel(f"Chegara [{min_balloon_offset} - {max_balloon_offset}]")
            balloon_offset_lbl.setObjectName("text")
            balloon_offset_lbl.setStyleSheet(modal_style)

            balloon_offset_edit: QLineEdit = QLineEdit()
            balloon_offset_edit.setObjectName("edit")
            balloon_offset_edit.setStyleSheet(modal_style)
            balloon_offset_edit.setValidator(bal_off_validator)
            balloon_offset_edit.setText(str(self.cameras[name][B_OFFSET]))

            skip_lbl: QLabel = QLabel(f"Tashlab ketish [{min_skip} - {max_skip}]")
            skip_lbl.setObjectName("text")
            skip_lbl.setStyleSheet(modal_style)

            skip_edit: QLineEdit = QLineEdit()
            skip_edit.setObjectName("edit")
            skip_edit.setStyleSheet(modal_style)
            skip_edit.setValidator(skip_validator)
            skip_edit.setText(str(self.cameras[name][SKIP]))

            balloon_top_lbl: QLabel = QLabel(f"B. Tepadan [{min_side} - {max_side}]")
            balloon_top_lbl.setObjectName("text")
            balloon_top_lbl.setStyleSheet(modal_style)

            balloon_top_edit: QLineEdit = QLineEdit()
            balloon_top_edit.setObjectName("edit")
            balloon_top_edit.setStyleSheet(modal_style)
            balloon_top_edit.setValidator(side_validator)
            balloon_top_edit.setText(str(self.cameras[name][B_TOP]))

            balloon_bottom_lbl: QLabel = QLabel(f"B. Pastdan [{min_side} - {max_side}]")
            balloon_bottom_lbl.setObjectName("text")
            balloon_bottom_lbl.setStyleSheet(modal_style)

            balloon_bottom_edit: QLineEdit = QLineEdit()
            balloon_bottom_edit.setObjectName("edit")
            balloon_bottom_edit.setStyleSheet(modal_style)
            balloon_bottom_edit.setValidator(side_validator)
            balloon_bottom_edit.setText(str(self.cameras[name][B_BOTTOM]))

            balloon_left_lbl: QLabel = QLabel(f"B. Chapdan [{min_side} - {max_side}]")
            balloon_left_lbl.setObjectName("text")
            balloon_left_lbl.setStyleSheet(modal_style)

            balloon_left_edit: QLineEdit = QLineEdit()
            balloon_left_edit.setObjectName("edit")
            balloon_left_edit.setStyleSheet(modal_style)
            balloon_left_edit.setValidator(side_validator)
            balloon_left_edit.setText(str(self.cameras[name][B_LEFT]))

            balloon_right_lbl: QLabel = QLabel(f"B. O'ngdan [{min_side} - {max_side}]")
            balloon_right_lbl.setObjectName("text")
            balloon_right_lbl.setStyleSheet(modal_style)

            balloon_right_edit: QLineEdit = QLineEdit()
            balloon_right_edit.setObjectName("edit")
            balloon_right_edit.setStyleSheet(modal_style)
            balloon_right_edit.setValidator(side_validator)
            balloon_right_edit.setText(str(self.cameras[name][B_RIGHT]))

            fps_switch: Switch = Switch(text="FPSni ko'rsatish")
            fps_switch.setChecked(self.cameras[name].get(FPS, True))
            line_switch: Switch = Switch(text="Chiziqlarni ko'rsatish")
            line_switch.setChecked(self.cameras[name].get(LINE, False))
            stream_switch: Switch = Switch(text="Stream")
            stream_switch.setChecked(self.cameras[name].get(STREAM, False))
            half_switch: Switch = Switch(text="Yarim aniqlik")
            half_switch.setChecked(self.cameras[name].get(HALF, False))
            reverse_switch: Switch = Switch(text="Reverse")
            reverse_switch.setChecked(self.cameras[name].get(REVERSE, False))
            full_image_switch: Switch = Switch(text="To'liq rasm")
            full_image_switch.setChecked(self.cameras[name].get(FULL_IMAGE, False))

            if not half_available:
                half_switch.setDisabled(True)

            save_btn: QPushButton = QPushButton("Saqlash")
            save_btn.setObjectName("save_btn1")
            save_btn.setStyleSheet(modal_style)
            save_btn.clicked.connect(lambda: self.save_special_settings(
                name=name,
                data={
                    SKIP: skip_edit.text().strip(),
                    B_TOP: balloon_top_edit.text().strip(),
                    B_BOTTOM: balloon_bottom_edit.text().strip(),
                    B_LEFT: balloon_left_edit.text().strip(),
                    B_RIGHT: balloon_right_edit.text().strip(),
                    B_OFFSET: balloon_offset_edit.text().strip(),
                    BATCH: batch_edit.text().strip(),
                    BUFFER: buffer_edit.text().strip(),
                    CAM_URL: cam_url_edit.text().strip(),
                    STREAM: stream_switch.isChecked(),
                    LINE: line_switch.isChecked(),
                    FPS: fps_switch.isChecked(),
                    HALF: half_switch.isChecked(),
                    REVERSE: reverse_switch.isChecked(),
                    FULL_IMAGE: full_image_switch.isChecked(),
                },
                modal=modal_window,
            ))

            v1_lt.addWidget(cuda_lbl)
            v1_lt.addWidget(name_lbl)
            v1_lt.addWidget(name_edit)
            v1_lt.addWidget(buffer_lbl)
            v1_lt.addWidget(buffer_edit)
            v1_lt.addWidget(balloon_offset_lbl)
            v1_lt.addWidget(balloon_offset_edit)

            v1_lt.addLayout(h11_lt)
            v1_lt.addLayout(h12_lt)
            v1_lt.addLayout(h13_lt)
            v1_lt.addWidget(reverse_switch, 1, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

            h11_lt.addWidget(balloon_top_lbl)
            h11_lt.addWidget(balloon_bottom_lbl)
            h12_lt.addWidget(balloon_top_edit)
            h12_lt.addWidget(balloon_bottom_edit)
            h13_lt.addWidget(fps_switch, 1, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            h13_lt.addWidget(line_switch, 1, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

            v2_lt.addWidget(half_lbl)
            v2_lt.addWidget(cam_url_lbl)
            v2_lt.addWidget(cam_url_edit)
            v2_lt.addWidget(batch_lbl)
            v2_lt.addWidget(batch_edit)
            v2_lt.addWidget(skip_lbl)
            v2_lt.addWidget(skip_edit)

            v2_lt.addLayout(h21_lt)
            v2_lt.addLayout(h22_lt)
            v2_lt.addLayout(h23_lt)
            v2_lt.addWidget(full_image_switch, 1, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            central_lt1.addWidget(save_btn, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            h21_lt.addWidget(balloon_left_lbl)
            h21_lt.addWidget(balloon_right_lbl)
            h22_lt.addWidget(balloon_left_edit)
            h22_lt.addWidget(balloon_right_edit)
            h23_lt.addWidget(half_switch, 1, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            h23_lt.addWidget(stream_switch, 1, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

            lt.addWidget(central_widget)
            lt.setContentsMargins(0, 0, 0, 0)
            central_lt.setContentsMargins(0, 0, 0, 0)
            central_widget.setContentsMargins(0, 0, 0, 0)

            modal_window.exec()
        except (Exception, ValueError) as err:
            log(f"[MainApp.open_special_settings_window] {err}")
            show_message(message=f"Xatolik sodir bo'ldi. {err}")

    def save_special_settings(self, name: str, data: dict, modal: QDialog):
        try:
            updated: dict = {}
            if data.get(B_TOP, "") != "":
                val: int = int(data.get(B_TOP, top_offset))
                if min_side <= val <= max_side:
                    updated[B_TOP] = val

            if data.get(B_BOTTOM, "") != "":
                val: int = int(data.get(B_BOTTOM, bottom_offset))
                if min_side <= val <= max_side:
                    updated[B_BOTTOM] = val

            if data.get(B_LEFT, "") != "":
                val: int = int(data.get(B_LEFT, left_offset))
                if min_side <= val <= max_side:
                    updated[B_LEFT] = val

            if data.get(B_RIGHT, "") != "":
                val: int = int(data.get(B_RIGHT, right_offset))
                if min_side <= val <= max_side:
                    updated[B_RIGHT] = val

            if data.get(B_OFFSET, "") != "":
                val: int = int(data.get(B_OFFSET, default_balloon_offset))
                if min_balloon_offset <= val <= max_balloon_offset:
                    updated[B_OFFSET] = val

            if data.get(SKIP, "") != "":
                val: int = int(data.get(SKIP, default_skip))
                if min_skip <= val <= max_skip:
                    updated[SKIP] = val

            if data.get(BUFFER, "") != "":
                val: int = int(data.get(BUFFER, default_buffer))
                if min_buffer <= val <= max_buffer:
                    updated[BUFFER] = val

            if data.get(BATCH, "") != "":
                val: int = int(data.get(BATCH, default_batch))
                if min_batch <= val <= max_batch:
                    updated[BATCH] = val

            if data.get(CAM_URL, "").startswith("rtsp"):
                updated[CAM_URL] = data.get(CAM_URL)

            updated[FPS] = data.get(FPS, True)
            updated[LINE] = data.get(LINE, False)
            updated[STREAM] = data.get(STREAM, False)
            updated[HALF] = data.get(HALF, False)
            updated[REVERSE] = data.get(REVERSE, False)
            updated[FULL_IMAGE] = data.get(FULL_IMAGE, False)

            rsp: dict = db.update_camera(name=name, updates=updated)
            if rsp.get("response", -2) == 1:
                self.cameras[name][CAM_URL] = updated.get(CAM_URL, default_cam_url)
                self.cameras[name][B_BOTTOM] = updated.get(B_BOTTOM, bottom_offset)
                self.cameras[name][B_LEFT] = updated.get(B_LEFT, left_offset)
                self.cameras[name][B_RIGHT] = updated.get(B_RIGHT, right_offset)
                self.cameras[name][B_TOP] = updated.get(B_TOP, top_offset)
                self.cameras[name][B_OFFSET] = updated.get(B_OFFSET, default_balloon_offset)
                self.cameras[name][BUFFER] = updated.get(BUFFER, default_buffer)
                self.cameras[name][BATCH] = updated.get(BATCH, default_batch)
                self.cameras[name][SKIP] = updated.get(SKIP, default_skip)
                self.cameras[name][FPS] = updated.get(FPS, True)
                self.cameras[name][LINE] = updated.get(LINE, False)
                self.cameras[name][STREAM] = updated.get(STREAM, False)
                self.cameras[name][HALF] = updated.get(HALF, False)
                self.cameras[name][REVERSE] = updated.get(REVERSE, False)
                self.cameras[name][FULL_IMAGE] = updated.get(FULL_IMAGE, False)

                if self.cameras[name].get(VIDEO_THREAD) is not None:
                    if self.cameras[name][VIDEO_THREAD].running:
                        self.cameras[name][WIDGET].frame_lbl.set_lines(
                            balloon_rect=(
                                self.cameras[name][B_TOP],
                                self.cameras[name][B_LEFT],
                                self.cameras[name][B_BOTTOM],
                                self.cameras[name][B_RIGHT],
                            )
                        )
                        dx = {
                            HALF: updated.get(HALF, False),
                            STREAM: updated.get(STREAM, False),
                        }
                        if B_TOP in updated.keys():
                            dx[B_TOP] = updated[B_TOP]
                        if B_BOTTOM in updated.keys():
                            dx[B_BOTTOM] = updated[B_BOTTOM]
                        if B_LEFT in updated.keys():
                            dx[B_LEFT] = updated[B_LEFT]
                        if B_RIGHT in updated.keys():
                            dx[B_RIGHT] = updated[B_RIGHT]
                        if B_OFFSET in updated.keys():
                            dx[B_OFFSET] = updated[B_OFFSET]
                        if SKIP in updated.keys():
                            dx[SKIP] = updated[SKIP]
                        if BATCH in updated.keys():
                            dx[BATCH] = updated[BATCH]
                        self.cameras[name][VIDEO_THREAD].update_signal.emit(dx)

                if self.cameras[name].get(DATA_THREAD) is not None:
                    if self.cameras[name][DATA_THREAD].running:
                        self.cameras[name][DATA_THREAD].update2_signal.emit(
                            {
                                B_OFFSET: self.cameras[name][B_OFFSET],
                                STREAM: self.cameras[name][STREAM],
                                HALF: self.cameras[name][HALF],
                            }
                        )
                if CAM_URL in updated.keys():
                    self.cameras[name][CAM_SAVE_THREAD] = SaveCamURLThread(
                        name=name,
                        url=updated.get(CAM_URL),
                    )
                    self.cameras[name][CAM_SAVE_THREAD].save_signal.connect(self.save_cam_url_response)
                    self.cameras[name][CAM_SAVE_THREAD].error_signal.connect(self.save_cam_url_error)
                    self.cameras[name][CAM_SAVE_THREAD].start()

                modal.close()
            elif rsp.get("response", -2) == 0:
                show_message(
                    message=f"[{name}] {rsp.get('message', '---')} Nimadir xato."
                )
            elif rsp.get("response", -2) == -1:
                show_message(
                    message=f"[{name}] {rsp.get('message', ERROR)} Ma'lumotlarni saqlashda xatolik yuz berdi."
                )
            elif rsp.get("response", -2) == -2:
                show_message(
                    message=f"[{name}] Hech qanday javob qaytmadi."
                )
            else:
                show_message(
                    message=f"[{name}] Hech qanday javob qaytmadi."
                )
        except (Exception, ValueError) as err:
            log(f"[MainApp.save_special_settings] {err}")
            show_message(
                message=f"[{name}] Xatolik yuz berdi. {err}"
            )
            modal.close()

    def save_cam_url_response(self, name: str, url: str, resp: bool):
        if not resp:
            self.cameras[name][WIDGET].frame_lbl.start_btn.setDisabled(True)
            show_message(
                message=f"{name} Kamera bilan aloqa yo'q"
            )
        else:
            rsp = db.update_camera(name=name, updates={CAM_URL: url})
            self.cameras[name][WIDGET].frame_lbl.start_btn.setDisabled(False)
            if rsp.get("response", -2) == 0:
                show_message(
                    message=f"[{name}] {rsp.get('message', '---')} nimadir xato."
                )
            elif rsp.get("response", -2) == -1:
                show_message(
                    message=f"[{name}] {rsp.get('message', ERROR)} Kamera manzilini saqlashda xatolik yuz berdi."
                )
            elif rsp.get("response", -2) == -2:
                show_message(
                    message=f"[{name}] Javob qaytmadi."
                )

    def save_cam_url(self, name: str, url: str):
        self.cameras[name][CAM_SAVE_THREAD] = SaveCamURLThread(
            name=name,
            url=url,
        )
        self.cameras[name][CAM_SAVE_THREAD].save_signal.connect(self.save_cam_url_response)
        self.cameras[name][CAM_SAVE_THREAD].error_signal.connect(self.save_cam_url_error)
        self.cameras[name][CAM_SAVE_THREAD].start()

    @staticmethod
    def save_cam_url_error(name: str, err_text: str):
        show_message(
            message=f"{name} Kamera bilan aloqa yo'q\nXatolik: {err_text}"
        )

    def delete_camera(self, name: str):
        if self.cameras[name][RUNNING]:
            show_message(message=f"[{name}] Kamerani olib tashlashdan avval kamerani o'chiring")
            return

        if self.cameras[name][TIMER].isActive():
            self.cameras[name][TIMER].stop()

        ans: int = ask_message(message=f"{name} Kamerani olib tashlashni xohlaysizmi?")
        if ans != QMessageBox.StandardButton.Yes:
            return

        rsp: dict = db.delete_camera(name=name)
        status = rsp.get("response", -2)

        if status == 1:
            cam_widget = self.cameras[name][WIDGET]

            if self.current_widget is cam_widget:
                left_layout = self.main_layout.itemAt(0).layout()
                left_layout.removeWidget(cam_widget)

                next_widget = None
                for i in range(self.side_widget.lt.count()):
                    w = self.side_widget.lt.itemAt(i).widget()
                    if w is not None:
                        next_widget = w
                        break

                if next_widget:
                    self.current_widget = next_widget
                    self.current_name = self._find_name_by_widget(next_widget)
                    self.current_data = self.cameras[self.current_name]

                    self.side_widget.lt.removeWidget(next_widget)
                    left_layout.addWidget(next_widget)

                    if hasattr(next_widget, "center_widget"):
                        next_widget.center_widget.show()
                    if hasattr(next_widget, "table"):
                        next_widget.table.show()

                    next_widget.setMaximumWidth(MAX_WIDTH_C)
                else:
                    self.current_widget = None
                    self.current_name = None
                    self.current_data = None
            else:
                self.side_widget.lt.removeWidget(cam_widget)

            cam_widget.deleteLater()
            self.cameras.pop(name)

        elif status == 0:
            show_message(message=f"[{name}] {rsp.get('message', '---')} Nimadir xato.")
        elif status == -1:
            show_message(message=f"[{name}] {rsp.get('message', ERROR)} O'chirishda xatolik yuz berdi.")
        elif status == -2:
            show_message(message=f"[{name}] Hech qanday javob qaytmadi.")
        else:
            show_message(message=f"[{name}] Hech qanday javob qaytmadi.")

    def _find_name_by_widget(self, widget: QWidget) -> str | None:
        for nm, dt in self.cameras.items():
            if dt[WIDGET] is widget:
                return nm
        return None

    def save_settings(self, station_code: str, send_tm: str, d_c: str, l_n: str, p_w: str, r_c: str, modal: QDialog):
        try:
            if send_tm != "":
                st: int = int(send_tm)
                if min_time <= st <= max_time:
                    self.SEND_TIME = st
                    self.send_time = f"{self.SEND_TIME // 3600:02}:{(self.SEND_TIME % 3600) // 60:02}:{self.SEND_TIME % 60:02}"
                    cipher.write_bin_file(file_path="settings/send.bin", data=[str(self.SEND_TIME)])
                    for nm, dt in self.cameras.items():
                        self.cameras[nm][SEND_TIME] = self.send_time
                        self.cameras[nm][WIDGET].top_widget.time_lbl.setText(self.send_time)
            if station_code != "":
                self.station_code = station_code
                cipher.write_bin_file(file_path="settings/station_code.bin", data=[self.station_code])
            if d_c != "":
                dc: float = float(d_c)
                if min_det_conf <= dc <= max_det_conf:
                    self.d_conf = dc
                    cipher.write_bin_file(file_path="settings/det_conf.bin", data=[str(self.d_conf)])
                    for nm, dt in self.cameras.items():
                        if self.cameras[nm].get(VIDEO_THREAD) is not None:
                            if self.cameras[nm][VIDEO_THREAD].running:
                                self.cameras[nm][VIDEO_THREAD].conf_signal.emit(self.d_conf)
                        if self.cameras[nm].get(DATA_THREAD) is not None:
                            if self.cameras[nm][DATA_THREAD].running:
                                self.cameras[nm][DATA_THREAD].update1_signal.emit(
                                    {
                                        D_CONF: self.d_conf,
                                        R_CONF: self.r_conf
                                    }
                                )
            if r_c != "":
                rc: float = float(r_c)
                if min_rec_conf <= rc <= max_rec_conf:
                    self.r_conf = rc
                    cipher.write_bin_file(file_path="settings/rec_conf.bin", data=[str(self.r_conf)])
                    for nm, dt in self.cameras.items():
                        if self.cameras[nm].get(DATA_THREAD) is not None:
                            if self.cameras[nm][DATA_THREAD].running:
                                self.cameras[nm][DATA_THREAD].update1_signal.emit(
                                    {
                                        D_CONF: self.d_conf,
                                        R_CONF: self.r_conf
                                    }
                                )
            if len(l_n) >= 5:
                self.login_name = l_n
                cipher.write_bin_file(file_path="settings/login_name.bin", data=[self.login_name])
            if len(p_w) >= 5:
                self.login_password = p_w
                cipher.write_bin_file(file_path="settings/login_password.bin", data=[self.login_password])
            
            self.login_thread: LoginThread = LoginThread(
                data={
                    "login": self.login_name,
                    "password": self.login_password
                }
            )
            self.login_thread.login_signal.connect(self.login_response)
            self.login_thread.start()

        except (Exception, ValueError) as err:
            log(f"[MainApp.save_settings] {err}")
            show_message(
                message=f"Xatolik sodir bo'ldi. {err}"
            )
        modal.close()

    def login_response(self, ans: bool):
        if not ans:
            show_message(
                title="Xabar",
                message="Login qilishda xatolik yuz berdi. Internet aloqangizni tekshiring yoki login ma'lumotlaringizni qayta ko'rib chiqing."
            )

    def start_video(self, name: str):
        try:
            self.cameras[name][RUNNING] = not self.cameras[name][RUNNING]
            self.cameras[name][WIDGET].frame_lbl.start_btn.setDisabled(True)
            if self.cameras[name][RUNNING]:
                path = f"temp_{name}"
                # path = "Cam1_history_2025-08-25_18-21-52"
                self.cameras[name][VIDEO_THREAD]: VideoThread = VideoThread(
                    name=name,
                    img_save_path=path,
                    conf=self.d_conf,
                    data=self.cameras[name],
                )
                self.cameras[name][VIDEO_THREAD].fps_signal.connect(self.update_fps)
                self.cameras[name][VIDEO_THREAD].image_signal.connect(self.update_frame)
                self.cameras[name][VIDEO_THREAD].direction_signal.connect(self.set_direction)
                self.cameras[name][VIDEO_THREAD].disconnected_signal.connect(self.disconnected)
                self.cameras[name][VIDEO_THREAD].conf_signal.connect(self.cameras[name][VIDEO_THREAD].update_conf)
                self.cameras[name][VIDEO_THREAD].update_signal.connect(self.cameras[name][VIDEO_THREAD].update_parameter)
                self.cameras[name][VIDEO_THREAD].start()

                self.cameras[name][DATA_THREAD]: GetDataThread = GetDataThread(
                    name=name,
                    img_save_path=path,
                    d_conf=self.d_conf,
                    r_conf=self.r_conf,
                    data=self.cameras[name],
                )
                self.cameras[name][DATA_THREAD].wagon_id_signal.connect(self.get_data)
                self.cameras[name][DATA_THREAD].update1_signal.connect(self.cameras[name][DATA_THREAD].update1_parameter)
                self.cameras[name][DATA_THREAD].update2_signal.connect(self.cameras[name][DATA_THREAD].update2_parameter)
                self.cameras[name][DATA_THREAD].start()

                self.cameras[name][WIDGET].frame_lbl.start_btn.setIcon(stop_icon)
                if self.cameras[name][LINE]:
                    self.cameras[name][WIDGET].frame_lbl.set_lines(
                        balloon_rect=(
                            self.cameras[name][B_TOP],
                            self.cameras[name][B_LEFT],
                            self.cameras[name][B_BOTTOM],
                            self.cameras[name][B_RIGHT],
                        )
                    )
            else:
                if self.cameras[name][LINE]:
                    self.cameras[name][WIDGET].frame_lbl.set_lines(balloon_rect=(None, None, None, None))

                if self.cameras[name].get(VIDEO_THREAD) is not None:
                    if self.cameras[name][VIDEO_THREAD].running:
                        self.cameras[name][VIDEO_THREAD].stop()

                if self.cameras[name].get(DATA_THREAD) is not None:
                    if self.cameras[name][DATA_THREAD].running:
                        self.cameras[name][DATA_THREAD].stop()
                        self.cameras[name][DATA_THREAD].wait()

                self.cameras[name][WIDGET].frame_lbl.start_btn.setIcon(start_icon)
                self.cameras[name][WIDGET].frame_lbl.clear()
            self.cameras[name][WIDGET].frame_lbl.start_btn.setDisabled(False)
        except (Exception, ValueError) as err:
            log(f"[MainApp.start_video({name})] {err}")
            show_message(
                message=f"[MainApp.start_video({name})] {err}"
            )

    def disconnected(self, name: str):
        log(message=f"{self.cameras[name]} Camera disconnected", level=WARNING)
        if self.cameras[name][VIDEO_THREAD] is not None:
            if self.cameras[name][VIDEO_THREAD].running:
                self.cameras[name][VIDEO_THREAD].stop()
        if self.cameras[name][LINE]:
            self.cameras[name][WIDGET].frame_lbl.set_lines(balloon_rect=(None, None, None, None))
        self.cameras[name][WIDGET].frame_lbl.start_btn.setIcon(start_icon)
        self.cameras[name][WIDGET].frame_lbl.clear()
        self.cameras[name][RUNNING] = False
        show_message(
            title="Xabar",
            message=f"[{name}] Kamera bilan aloqa uzilib qoldi."
        )

    def set_direction(self, name: str, dirs: int):
        if dirs == 0:
            return
        if dirs > 0:
            if self.cameras[name][REVERSE]:
                self.cameras[name][WIDGET].center_widget.direction_lbl.setPixmap(right_pixmap)
                self.cameras[name][DIRECTION] = ENTER
            else:
                self.cameras[name][WIDGET].center_widget.direction_lbl.setPixmap(left_pixmap)
                self.cameras[name][DIRECTION] = EXIT
        else:
            if self.cameras[name][REVERSE]:
                self.cameras[name][WIDGET].center_widget.direction_lbl.setPixmap(left_pixmap)
                self.cameras[name][DIRECTION] = EXIT
            else:
                self.cameras[name][WIDGET].center_widget.direction_lbl.setPixmap(right_pixmap)
                self.cameras[name][DIRECTION] = ENTER

    def update_fps(self, name: str, fps: str):
        if self.cameras[name][FPS]:
            self.cameras[name][WIDGET].top_widget.fps_lbl.setText(fps)
        else:
            self.cameras[name][WIDGET].top_widget.fps_lbl.clear()

    def update_frame(self, name: str, qpixmap: QPixmap):
        if self.cameras[name][RUNNING]:
            self.cameras[name][WIDGET].frame_lbl.setPixmap(qpixmap)
        else:
            self.cameras[name][WIDGET].frame_lbl.clear()

    def get_data(self, name: str, data: dict):
        number: str = data.get(wagon_number, identifier * num_count)
        id_img: np.ndarray | None = data.get(wagon_id_np_image, None)
        full_img: np.ndarray | None = data.get(wagon_np_image, None)
        id_pix: QPixmap | None = data.get(id_pixmap, None)

        if id_pix is not None:
            self.cameras[name][WIDGET].center_widget.id_image_lbl.setPixmap(
                rounded_pixmap(pixmap=id_pix, radius=30)
            )
        else:
            self.cameras[name][WIDGET].center_widget.id_image_lbl.clear()

        self.cameras[name][WIDGET].center_widget.wagon_id_lbl.setText(number)
        if len(self.cameras[name][SENDING_DATA].get(wagons_list, [])) == 0:
            self.cameras[name][SENDING_DATA][wagon_enteredat] = time.strftime("%Y-%m-%dT%H:%M:%SZ")

        self.cameras[name][SENDING_DATA][wagon_all_count] += 1
        self.cameras[name][WIDGET].center_widget.count_lbl.setText(
            f"\U0001F686  Soni: {self.cameras[name][SENDING_DATA].get(wagon_all_count, 0)}")

        dt = {
            wagon_number: number,
            wagon_count: int(self.cameras[name][SENDING_DATA].get(wagon_all_count, 0)),
        }

        if self.cameras[name][FULL_IMAGE]:
            if isinstance(full_img, np.ndarray):
                dt[wagon_full_image] = image_to_base64(full_img)
            if isinstance(id_img, np.ndarray):
                dt[wagon_detect_image] = image_to_base64(id_img)
        else:
            if isinstance(id_img, np.ndarray):
                dt[wagon_detect_image] = image_to_base64(id_img)
            else:
                if isinstance(full_img, np.ndarray):
                    dt[wagon_detect_image] = image_to_base64(np.zeros((100, 200, 3), dtype=np.uint8))
        dxs = {
            wagon_number: number,
            wagon_np_image: full_img,
            wagon_id_np_image: id_img
        }

        self.cameras[name][WIDGET].table.add_row(
            data=dxs
        )
        self.cameras[name][SENDING_DATA][wagons_list].append(dt)
        self.cameras[name][SEND_TIME] = self.send_time

    def closeEvent(self, a0):
        try:
            ans: int = ask_message(message="Dasturdan chiqishni xohlaysizmi?")
            if ans == QMessageBox.StandardButton.Yes:
                for nm, dt in self.cameras.items():
                    if self.cameras[nm].get(VIDEO_THREAD) is not None:
                        if self.cameras[nm].get(VIDEO_THREAD).running:
                            self.cameras[nm].get(VIDEO_THREAD).stop()
                    if self.cameras[nm].get(DATA_THREAD) is not None:
                        if self.cameras[nm].get(DATA_THREAD).running:
                            self.cameras[nm].get(DATA_THREAD).stop()
                            self.cameras[nm].get(DATA_THREAD).wait()
                a0.accept()
                log(f"[MainApp.closeEvent] leave the program.", level=INFO)
            else:
                a0.ignore()
        except (Exception, ValueError) as err:
            log(f"[MainApp.closeEvent] {err}")
            a0.accept()


files_exist: list[str] = check_files_exist()
if __name__ == "__main__" and len(files_exist) == 0:
    win = App()
    win.show()
    application.exec()
else:
    show_message(
        message=f"File(s) not found: {files_exist}",
        ic=False
    )
