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

