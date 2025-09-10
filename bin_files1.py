import os
from typing import List
from Crypto.Protocol.KDF import PBKDF2
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad


class Cipher:

    def __init__(self):
        self.current_path: str = os.getcwd()
        self.salt: bytes = b"L\xc9^\x12\x9d@g\xcdsH\xb3\x88\xf3\xf7!\x1c}\x1b\x14Y\x81\xfe\x97\\5\x95\xb3\x1fGl\xf7\xd3"
        self.msg: str = "LZVnqSHDaJA3KK9JcjC8"

        self.settings_path = os.path.join(self.current_path, "settings")
        if not os.path.exists(self.settings_path):
            os.mkdir(self.settings_path)

        self.key_file = os.path.join(self.settings_path, "key.bin")
        if not os.path.exists(self.key_file):
            key_bytes = PBKDF2(password=self.msg, salt=self.salt, dkLen=32)
            with open(self.key_file, "wb") as kx:
                kx.write(key_bytes)

        with open(self.key_file, "rb") as kz:
            self.key = kz.read()

    def get_bin_data(self, file_path: str) -> List[str]:
        try:
            if not os.path.exists(file_path):
                return []

            with open(file_path, "rb") as f:
                iv = f.read(16)
                encrypted = f.read()

            if not encrypted:
                return []

            ciph = AES.new(self.key, AES.MODE_CBC, iv=iv)
            decrypted_bytes = unpad(ciph.decrypt(encrypted), AES.block_size)
            decrypted_text = decrypted_bytes.decode("utf-8")
            return decrypted_text.split("\n")

        except (ValueError, Exception) as err:
            print(f"[Cipher.get_bin_data] ERROR: {err}")
            return []

    def write_bin_file(self, file_path: str, data: List[str] | None = None) -> None:
        try:
            if data is None:
                data = []

            text_to_encrypt = "\n".join(data).strip()
            ciph = AES.new(self.key, AES.MODE_CBC)
            encrypted_data = ciph.encrypt(pad(text_to_encrypt.encode("utf-8"), AES.block_size))

            with open(file_path, "wb") as f:
                f.write(ciph.iv)
                f.write(encrypted_data)

        except (ValueError, Exception) as err:
            print(f"[Cipher.write_bin_file] ERROR: {err}")

    def add_bin_data(self, file_path: str, data: str | None = None) -> None:
        if data is None:
            return
        try:
            old_lines: List[str] = []
            if os.path.exists(file_path):
                old_lines = self.get_bin_data(file_path)

            all_lines = old_lines + [data]
            text_to_encrypt = "\n".join(all_lines).strip()

            ciph = AES.new(self.key, AES.MODE_CBC)
            encrypted_data = ciph.encrypt(pad(text_to_encrypt.encode("utf-8"), AES.block_size))

            with open(file_path, "wb") as f:
                f.write(ciph.iv)
                f.write(encrypted_data)

        except (ValueError, Exception) as err:
            print(f"[Cipher.add_bin_data] ERROR: {err}")

    def read_bin_file(self, file_path: str) -> List[str]:
        return self.get_bin_data(file_path)


cipher: Cipher = Cipher()
data1 = cipher.get_bin_data(file_path="/home/bahrombek/Desktop/Wagon_Vision_Design/logs.bin")

for i in data1:
    print(i, end="\n")
