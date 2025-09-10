import base64
import itertools
import socket
from PyQt6.QtCore import (
    Qt, QSize, QThread, pyqtSignal, QRectF, QEvent, QTimer, QLocale, QPropertyAnimation, QEasingCurve,
    pyqtProperty, QPoint, QRegularExpression, QRect, pyqtSlot,
)
from PyQt6.QtGui import (
    QIcon, QImage, QPixmap, QPainter, QPainterPath, QColor, QIntValidator, QDoubleValidator, QMouseEvent,
    QCursor, QFont, QCloseEvent, QPalette, QAction, QRegularExpressionValidator, QFontMetrics, QPen,
)
from PyQt6.QtWidgets import (
    QApplication, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QWidget, QLineEdit, QDialog, QCheckBox,
    QMainWindow, QTabWidget, QScrollArea, QSizePolicy, QMessageBox, QComboBox, QGraphicsDropShadowEffect,
    QMenu, QWidgetAction, QMenuBar, QStackedWidget,
)
from ultralytics import YOLO
from ultralytics.engine.results import Results
import torch
import datetime
import time
import os
import cv2
import numpy as np
from bin_files import Cipher
import requests


cipher: Cipher = Cipher()
LOG_PATH: str = "log/logs.bin"

application: QApplication = QApplication([])
application.setStyle("Fusion")
SCREEN_WIDTH: int = application.primaryScreen().geometry().width()
SCREEN_HEIGHT: int = application.primaryScreen().geometry().height()
WIDTH: int = 1600
HEIGHT: int = 900

######################################################
wagon_number: str = "wagon_number"
wagon_full_image: str = "wagon_full_image"
wagon_detect_image: str = "wagon_detect_image"
wagon_enteredat: str = "wagon_enteredat"
wagon_count: str = "wagon_count"
wagon_all_count: str = "wagon_all_count"
wagons_list: str = "wagons_list"
id_pixmap: str = "id_pixmap"
wagon_id_np_image: str = "wagon_id_np_image"
wagon_np_image: str = "wagon_np_image"
station_name: str = "station_name"
direction: str = "direction"
num_count: int = 8
identifier: str = "*"
login_name: str = "vision-superadmin"
login_password: str = "visionAiVision"
######################################################

row_height: int = 50
item_row_height: int = 50

offset: int = 6

half: bool = False
verbose: bool = False

top_offset: int = 20
bottom_offset: int = 10
left_offset: int = 5
right_offset: int = 2

min_side: int = 1
max_side: int = 95

default_frame_count: int = 2
min_frame_count: int = 1
max_frame_count: int = 10

default_balloon_offset: int = 150
min_balloon_offset: int = 20
max_balloon_offset: int = 400

default_balloon_border: int = 5
min_balloon_border: int = 1
max_balloon_border: int = 70

default_time: int = 60
min_time: int = 30
max_time: int = 300

default_buffer: int = 400
min_buffer: int = 10
max_buffer: int = 640

default_skip: int = 1
min_skip: int = 1
max_skip: int = 20

default_batch: int = 4
min_batch: int = 2
max_batch: int = 128

default_rec_conf: float = 0.75
min_rec_conf: float = 0.50
max_rec_conf: float = 0.92

default_det_conf: float = 0.60
min_det_conf: float = 0.50
max_det_conf: float = 0.90

default_percent_left: float = 0.3
min_percent_left: float = 0.01
max_percent_left: float = 0.60

default_percent_right: float = 0.90
min_percent_right: float = 0.70
max_percent_right: float = 0.99

upload_url: str = "https://api-vision.das-uty.uz/api/v1/wagon-session"
get_token_url: str = "https://api-vision.das-uty.uz/api/v1/auth/login"
timeout: int = 10

default_cam_url: str = "rtsp://admin:password@192.168.1.1:554"
LEFT: str = "LEFT"
SENDING_DATA: str = "SENDING_DATA"
RUNNING: str = "RUNNING"
SEND_TIME: str = "SEND_TIME"
RIGHT: str = "RIGHT"
ENTER: str = "enter"
EXIT: str = "exit"

VIDEO_THREAD: str = "VIDEO_THREAD"
DATA_THREAD: str = "DATA_THREAD"
UPLOAD_THREAD: str = "UPLOAD_THREAD"
CAM_SAVE_THREAD: str = "CAM_SAVE_THREAD"

D_CONF: str = "D_CONF"
R_CONF: str = "R_CONF"
WIDGET: str = "WIDGET"
TIMER: str = "TIMER"
SENDING_DATA: str = "SENDING_DATA"
RUNNING: str = "RUNNING"
SEND_TIME: str = "SEND_TIME"
REVERSE: str = "REVERSE"
DIRECTION: str = "DIRECTION"
FPS: str = "FPS"
HALF: str = "HALF"
NAME: str = "NAME"
STREAM: str = "STREAM"
LINE: str = "LINE"
CAM_URL: str = "CAM_URL"
FULL_IMAGE: str = "FULL_IMAGE"
BATCH: str = "BATCH"
BUFFER: str = "BUFFER"
SKIP: str = "SKIP"
B_TOP: str = "B_TOP"
B_BOTTOM: str = "B_BOTTOM"
B_LEFT: str = "B_LEFT"
B_RIGHT: str = "B_RIGHT"
B_OFFSET: str = "B_OFFSET"

MAX_WIDTH_C: int = 960
MAX_WIDTH_S: int = 880

INFO: str = "INFO"
ERROR: str = "ERROR"
WARNING: str = "WARNING"

default_data: dict = {
    NAME: "Kamera X",
    CAM_URL: "rtsp://admin:password@192.168.1.1:554",
    B_TOP: 10,
    B_BOTTOM: 5,
    B_LEFT: 20,
    B_RIGHT: 5,
    BUFFER: default_buffer,
    BATCH: default_batch,
    SKIP: default_skip,
    LINE: False,
    RUNNING: False,
    FPS: True,
    HALF: half,
    REVERSE: False,
    FULL_IMAGE: False,
    STREAM: False,
    B_OFFSET: 160,
    DIRECTION: None,
    WIDGET: None,
    DATA_THREAD: None,
    VIDEO_THREAD: None,
    TIMER: None,
    SEND_TIME: "00:01:00",
}

if not os.path.exists("settings"):
    os.mkdir("settings")

if not os.path.exists("models"):
    os.mkdir("models")


no_frame: np.ndarray = np.zeros((720, 1280, 3), dtype=np.uint8)

icon_size: QSize = QSize(28, 28)

success_pixmap: QPixmap = QPixmap("img/success.png").scaled(
    32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
)
failed_pixmap: QPixmap = QPixmap("img/failed.png").scaled(
    32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
)

right_pixmap: QPixmap = QPixmap("img/arrow-right.png").scaled(
    32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
)
left_pixmap: QPixmap = QPixmap("img/arrow-left.png").scaled(
    32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
)
px: QPixmap = QPixmap("img/111.png")

window_icon: QIcon = QIcon("img/icon.png")
settings_icon: QIcon = QIcon("img/settings.png")
exit_icon: QIcon = QIcon("img/exit.png")
start_icon: QIcon = QIcon("img/play.png")
stop_icon: QIcon = QIcon("img/stop.png")
eye_icon: QIcon = QIcon("img/eye.png")


needed_files: list[str] = [
    "img/left-icon.svg",
    "img/right-icon.svg",
    "img/up-icon.png",
    "img/down-icon.png",
    "img/icon.png",
    "img/settings.png",
    "img/exit.png",
    "img/play.png",
    "img/stop.png",
    "img/arrow-left.png",
    "img/arrow-right.png",
    "img/eye.png",
    "img/success.png",
    "img/failed.png",

    "settings/botsort.yaml",

    "models/wagon_id_v8.pt",
    "models/wagon_id_number_v5.pt",
]


def log(message: str, level: str = "ERROR"):
    os.makedirs("log", exist_ok=True)
    try:
        cipher.add_bin_data(file_path=LOG_PATH, data=f"[{level}] {message} >>> {datetime.datetime.now()}\n")
    except (Exception, ValueError):
        pass


def timer_back(tm: str) -> str:
    try:
        h, m, s = tm.split(":")[:3]
        vq: int = int(h) * 3600 + int(m) * 60 + int(s)
        vq -= 1
        h = vq // 3600
        m = (vq % 3600) // 60
        s = vq % 60
        return f"{h:02}:{m:02}:{s:02}"
    except (Exception, ValueError):
        return "00:01:00"


def show_message(title: str = "Xabar", message: str = "Xabar", icon: bool | None = False, ic: bool = True) -> int:
    msb: QMessageBox = QMessageBox()
    if ic:
        msb.setWindowIcon(window_icon)
    msb.setText(message)
    msb.setMinimumWidth(250)
    msb.setMinimumHeight(200)
    if icon is None:
        msb.setIconPixmap(failed_pixmap)
    if icon:
        msb.setIconPixmap(success_pixmap)
    msb.setWindowTitle(title)
    msb.addButton(QMessageBox.StandardButton.Yes)
    msb.setDefaultButton(QMessageBox.StandardButton.No)
    return msb.exec()


def ask_message(title: str = "Tanlang", message: str = "Tanlang") -> int:
    msb: QMessageBox = QMessageBox()
    msb.setIcon(QMessageBox.Icon.Question)
    msb.setWindowIcon(window_icon)
    msb.setText(message)
    msb.setWindowTitle(title)
    msb.addButton(QMessageBox.StandardButton.Yes)
    msb.addButton(QMessageBox.StandardButton.No)
    msb.setDefaultButton(QMessageBox.StandardButton.No)
    return msb.exec()


def get_wagon_type(wagon_id: str) -> str:
    if wagon_id.startswith("2"):
        return "Крытый"
    if wagon_id.startswith("3"):
        return "фитинговая платформа"
    if wagon_id.startswith("4"):
        return "Платформа"
    if wagon_id.startswith("5"):
        return "Газовая цистерна,\nмашина-вагон"
    if wagon_id.startswith("6"):
        return "Полувагон"
    if wagon_id.startswith("7"):
        return "Цистерна"
    if wagon_id.startswith("8"):
        return "Рефрижератор"
    if wagon_id.startswith("9"):
        return "Прочие фитинговые\n платформы"
    else:
        return "Неизвестный тип"


def rounded_pixmap(pixmap: QPixmap, radius: int = 15) -> QPixmap:
    size: QSize = pixmap.size()
    rounded = QPixmap(size)
    rounded.fill(Qt.GlobalColor.transparent)

    painter: QPainter = QPainter(rounded)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    path: QPainterPath = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size.width(), size.height()), radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, pixmap)
    painter.end()

    return rounded


def qpixmap_to_ndarray(pixmap: QPixmap | np.ndarray) -> np.ndarray:
    if isinstance(pixmap, np.ndarray):
        return pixmap
    image: QImage = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    width = image.width()
    height = image.height()
    ptr = image.bits()
    ptr.setsize(width * height * 4)
    arr = np.array(ptr, dtype=np.uint8).reshape((height, width, 4))  # RGBA
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return bgr


def cv2_to_qpixmap(cv_img: np.ndarray, fmt: bool = False) -> QPixmap:
    height, width, channel = cv_img.shape
    bytes_per_line: int = channel * width
    cv_img: np.ndarray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

    if fmt:
        q_image: QImage = QImage(cv_img.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
        q_pixmap = QPixmap.fromImage(q_image)
        return q_pixmap
    q_image: QImage = QImage(cv_img.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
    q_pixmap = QPixmap.fromImage(q_image).scaled(236, 48)
    return q_pixmap


def image_to_base64(np_img: np.ndarray) -> str:
    try:
        _, buffer = cv2.imencode('.jpg', np_img)
        img_base64 = base64.b64encode(buffer).decode("utf-8")
        return img_base64
    except (Exception, ValueError):
        return "IMAGE_NOT ENCODED"


def base64_to_image(base64_str: str) -> np.ndarray:
    try:
        img_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except (Exception, ValueError):
        return np.zeros((1080, 1920, 3), dtype=np.uint8)


def get_ip_and_port(cam_url: str) -> tuple[str, int]:
    try:
        ind = cam_url.rfind(":")
        ind1 = cam_url.rfind("@")
        if ind > 0 and ind1 > 0:
            ip = str(cam_url[ind1 + 1:ind])
            port = int(cam_url[ind + 1:])
            return ip, port
        return "192.168.1.64", 554
    except (Exception, ValueError):
        return "192.168.1.64", 554


def get_station_code(file_path: str) -> str:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=["111111"])
            return "111111"
        data = cipher.read_bin_file(file_path)[0]
        return str(data)
    except (Exception, ValueError):
        return "111111"


def get_send_time(file_path: str) -> int:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=[default_time])
            return default_time
        data = cipher.read_bin_file(file_path=file_path)[0]
        return int(data)
    except (Exception, ValueError):
        return default_time


def get_conf(file_path: str) -> float:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path=file_path, data=[str(default_det_conf)])
            return default_det_conf
        data = cipher.read_bin_file(file_path=file_path)[0]
        return float(data)
    except (Exception, ValueError):
        return default_det_conf


def get_theme(file_path: str) -> bool:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=["1"])
            return True
        data = cipher.read_bin_file(file_path=file_path)[0]
        return int(data) > 0
    except (Exception, ValueError):
        return True


def get_username(file_path: str ="settings/login_name.bin") -> str:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=[login_name])
            return login_name
        data = cipher.read_bin_file(file_path=file_path)[0]
        return data
    except (Exception, ValueError):
        return login_name


def get_password(file_path: str = "settings/login_pssword.bin") -> str:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=[login_password])
            return login_password
        data = cipher.read_bin_file(file_path=file_path)[0]
        return data
    except (Exception, ValueError):
        return login_password


def get_line_view(file_path: str) -> bool:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=["1"])
            return True
        data = cipher.read_bin_file(file_path=file_path)[0]
        return int(data) > 0
    except (Exception, ValueError):
        return True


def get_cls_view(file_path: str) -> bool:
    try:
        if not os.path.exists(file_path):
            cipher.write_bin_file(file_path, data=["1"])
            return True
        data = cipher.read_bin_file(file_path=file_path)[0]
        return int(data) > 0
    except (Exception, ValueError):
        return True


def check_rtsp_connection(ip: str, port: int, timeout: int = 2) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((ip, port))
        return True
    except socket.timeout:
        return False
    except socket.error:
        return False
    finally:
        sock.close()


def check_files_exist() -> list[str]:
    not_found_files: list[str] = []
    for path in needed_files:
        if not os.path.exists(path):
            not_found_files.append(path)
    return not_found_files


def resize_img(img_res: np.ndarray, w: int = 800):
    if img_res is None or not hasattr(img_res, "shape"):
        return np.zeros((w, w, 3), dtype=np.uint8)
    img_res = cv2.resize(img_res, (w, int(w * img_res.shape[0] / img_res.shape[1])))
    return img_res


def apply_clahe_bgr(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    enhanced_img = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced_img


def calculate_luhn_check_digit(code7: str) -> str:
    digits = [int(c) for c in code7]
    checksum = 0
    for i in range(7):
        digit = digits[i]
        if i % 2 == 0:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return str((10 - (checksum % 10)) % 10)


def fix_luhn_code(code: str) -> str:
    if len(code) != 8:
        return code

    if '*' not in code:
        code7 = code[:7]
        return code7 + calculate_luhn_check_digit(code7)

    indices = [g for g, c in enumerate(code) if c == '*']
    if len(indices) > 2:
        return code

    for repl in itertools.product('0123456789', repeat=len(indices)):
        candidate = list(code)
        for idx, val in zip(indices, repl):
            candidate[idx] = val

        if candidate[0] in {'0', '1'}:
            continue

        candidate7 = ''.join(candidate[:7])
        correct_check = calculate_luhn_check_digit(candidate7)
        full_code = candidate7 + correct_check
        if ''.join(candidate) == full_code:
            return full_code

    return code


def check_luhn_code(code: str) -> bool:
    if len(code) != 8:
        return False
    if "*" in code:
        return False
    code7 = code[:7]
    digits = list(map(int, code7))
    checksum: int = 0
    for u in range(7):
        digit = digits[u]
        if u % 2 == 0:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum == int(code[-1])


def supports_half() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    if major == 7 and minor == 0:
        return True
    if major == 7 and minor == 5:
        return True
    if major >= 8:
        return True
    return False


def login(data: dict = None) -> tuple[bool, dict]:
    if data is None:
        data = {
            "login": get_username(),
            "password": get_password(),
        }
    try:
        response = requests.post(
            url=get_token_url,
            json=data,
            headers={"Content-Type": "application/json"},
            timeout=timeout
        )
        js = response.json()
        if response.status_code == 201:
            token = f"{js.get('access_token', 'TOKEN_OLINMADI')}"
            cipher.write_bin_file(file_path="settings/tkn.bin", data=[token])
            log(message=f"(login) response: {response.json()}", level="INFO")
            return True, response.json().get("data", {})
        log(message=f"(login) {response.json()}", level="INFO")
        return False, {"response": response.text}
    except (Exception, requests.Timeout) as err:
        log(message=f"(login) {err}", level="ERROR")
        return False, {"response": str(err)}


def check_internet_connection():
    try:
        response = requests.get("https://www.google.com", timeout=timeout)
        if response.status_code == 200:
            return True
        return False
    except (Exception, requests.ConnectionError):
        return False


def get_token() -> str:
    try:
        if not os.path.exists("settings/tkn.bin"):
            return "TOKEN_OLINMADI"
        data = cipher.read_bin_file(file_path="settings/tkn.bin")[0]
        return str(data)
    except (Exception, ValueError):
        log(message="(get_token) TOKEN_OLINMADI", level="ERROR")
        return "TOKEN_OLINMADI"


cuda_available: bool = torch.cuda.is_available()
half_available: bool = supports_half()
