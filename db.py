import datetime
import os
import re
import sqlite3 as sql
from bin_files import Cipher

table_name: str = "camera"
db_name: str = "settings/database"
LOG_PATH: str = "log/logs.bin"
cipher: Cipher = Cipher()

VIDEO_THREAD: str = "VIDEO_THREAD"
DATA_THREAD: str = "DATA_THREAD"
WIDGET: str = "WIDGET"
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
ID: str = "ID"
default_cam_url: str = "rtsp://admin:password@192.168.1.1:554"



def log(message: str, level: str = "ERROR"):
    os.makedirs("log", exist_ok=True)
    try:
        cipher.add_bin_data(file_path=LOG_PATH, data=f"[{level}] {message} >>> {datetime.datetime.now()}\n")
    except (Exception, ValueError):
        pass


class DataBase:

    def __init__(self):
        self.connection: sql.Connection = sql.connect(f"{db_name}.sqlite3")
        self.cursor: sql.Cursor = self.connection.cursor()

        self.cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                {ID} INTEGER PRIMARY KEY AUTOINCREMENT,
                {NAME} TEXT NOT NULL UNIQUE,
                {CAM_URL} TEXT NOT NULL DEFAULT 'rtsp://admin:password@192.168.1.1:554',

                {B_TOP} INTEGER NOT NULL DEFAULT 50,
                {B_BOTTOM} INTEGER NOT NULL DEFAULT 10,
                {B_LEFT} INTEGER NOT NULL DEFAULT 10,
                {B_RIGHT} INTEGER NOT NULL DEFAULT 2,
                {BUFFER} INTEGER NOT NULL DEFAULT 100,
                {BATCH} INTEGER NOT NULL DEFAULT 4,
                {SKIP} INTEGER NOT NULL DEFAULT 1,
                {B_OFFSET} INTEGER NOT NULL DEFAULT 160,

                {STREAM} BOOLEAN NOT NULL DEFAULT 0,
                {LINE} BOOLEAN NOT NULL DEFAULT 1,
                {FPS} BOOLEAN NOT NULL DEFAULT 1,
                {HALF} BOOLEAN NOT NULL DEFAULT 0,
                {REVERSE} BOOLEAN NOT NULL DEFAULT 0,
                {FULL_IMAGE} BOOLEAN NOT NULL DEFAULT 0
            );
        """)

        self.connection.commit()

    def get_all_camera(self) -> dict[str, dict]:
        self.cursor.execute(f"SELECT * FROM {table_name}")
        rows: list = self.cursor.fetchall()
        col_names = [desc[0] for desc in self.cursor.description]

        result: dict[str, dict] = {}
        for row in rows:
            row_dict = {}
            for key, value in zip(col_names, row):
                if key in (STREAM, LINE, LINE, HALF, REVERSE, FULL_IMAGE):
                    row_dict[key] = bool(value)
                else:
                    row_dict[key] = value
            result[row_dict[NAME]] = row_dict

        return result

    def add_camera(self, name: str, cam_url: str = default_cam_url, **kwargs) -> dict:
        """
        :param name: str
        :param cam_url: str
        :param kwargs:
        :return: dict (-1 error, 0 not valid, 1 success)
        """
        resp: dict = {}
        try:
            def validate_name(nm: str) -> bool:
                return bool(re.fullmatch(r"[A-Za-z0-9_]+", nm))

            if not validate_name(name):
                resp["response"] = 0
                resp["message"] = "Name is not valid. (A-Z, a-z, 0-9, _)"
                return resp

            fields = [NAME, CAM_URL]
            values = [name, cam_url]

            for key, value in kwargs.items():
                if key in [STREAM, LINE, LINE, HALF, REVERSE, FULL_IMAGE]:
                    value = int(value)  # bool → int
                fields.append(key)
                values.append(value)

            query = f"INSERT INTO {table_name} ({', '.join(fields)}) VALUES ({', '.join(['?'] * len(values))})"
            self.cursor.execute(query, values)
            self.connection.commit()
            resp["response"] = 1
        except (Exception, sql.IntegrityError) as err:
            log(f"[db.add_camera] ERROR detected: {err}")
            resp["response"] = -1
            resp["message"] = f"ERROR: {err}"
        return resp

    def update_camera(self, name: str, updates: dict) -> dict:
        """
        Faqat updates dict ichidagi maydonlarni yangilaydi.
        Misol:
            db.update_camera(1, {"balloon_top": 50, "stream": True})
        :return: dict (-1 error, 0 not valid, 1 success)
        """
        resp: dict = {}
        try:
            if not updates:
                resp["response"] = 0
                resp["message"] = "Update data not found"
                return resp

            for key in (STREAM, LINE, LINE, HALF, REVERSE, FULL_IMAGE):
                if key in updates:
                    updates[key] = 1 if updates[key] else 0

            set_clause: str = ", ".join([f"{k} = ?" for k in updates.keys()])
            values: list = list(updates.values())
            values.append(name)

            query: str = f"UPDATE {table_name} SET {set_clause} WHERE {NAME} = ?"
            self.cursor.execute(query, values)
            self.connection.commit()

            if self.cursor.rowcount > 0:
                resp["response"] = 1
            else:
                resp["response"] = 1
        except (Exception, ValueError) as err:
            resp["response"] = -1
            resp["message"] = f"[db.update_camera] ERROR detected: {err}"
        return resp

    def delete_camera(self, name: str = None) -> dict:
        resp: dict = {}
        """
        Kamerani ID yoki name orqali o‘chirish.
        ID ustuvor, agar ID berilmasa name ishlatiladi.
        """
        try:
            if name is not None:
                query = f"DELETE FROM {table_name} WHERE {NAME} = ?"
                self.cursor.execute(query, (name,))
                resp["response"] = 1
                self.connection.commit()
            else:
                resp["response"] = 0
                resp["message"] = "Camera Name Not Found"

        except (Exception, ValueError) as err:
            log(f"[db.Database] {err}")
            resp["response"] = -1
            resp["message"] = f"[db.delete_camera] ERROR detected: {err}"
        return resp


# db: DataBase = DataBase()
# res = db.add_camera(
#     name="Cam1",
#     cam_url="rtsp://admin:1q2w3e4r5t@10.21.10.164:554"
# )
# print(res)
# res = db.add_camera(
#     name="Cam2",
#     cam_url="rtsp://admin:1q2w3e4r5t@10.21.10.169:554"
# )
# print(res)
# res = db.add_camera(
#     name="Cam3",
#     cam_url="rtsp://admin:1q2w3e4r5t@10.21.10.163:554"
# )
# print(res)
# res = db.add_camera(
#     name="Cam4",
#     cam_url="rtsp://admin:1q2w3e4r5t@10.21.10.173:554"
# )
# print(res)
