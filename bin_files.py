import os
from Crypto.Protocol.KDF import PBKDF2
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad


class Cipher:

    def __init__(self):
        self.current_path: str = os.getcwd()
        self.salt: bytes = b"L\xc9^\x12\x9d@g\xcdsH\xb3\x88\xf3\xf7!\x1c}\x1b\x14Y\x81\xfe\x97\\5\x95\xb3\x1fGl\xf7\xd3"
        self.msg: str = "LZVnqSHDaJA3KK9JcjC8"

        if not os.path.exists(f"{self.current_path}\\settings"):
            os.mkdir(f"{self.current_path}\\settings")
        if not os.path.exists(f"{self.current_path}\\settings\\key.bin"):
            pbkdf2 = PBKDF2(password=self.msg, salt=self.salt, dkLen=32)
            with open(f"{self.current_path}\\settings\\key.bin", "wb") as kx:
                kx.write(pbkdf2)
        with open(f"{self.current_path}\\settings\\key.bin", "rb") as kz:
            self.key = kz.read()

    def read_bin_file(self, file_path: str) -> list[str]:
        try:
            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    i_v = f.read(16)
                    file = f.read()
                    f.close()
                    chiph = AES.new(key=self.key, mode=AES.MODE_CBC, iv=i_v)
                    data = str(unpad(chiph.decrypt(file), block_size=AES.block_size)).split("'")[1]
                return data.split("\\n")
            return []
        except (Exception, ValueError):
            pass
        return []

    def write_bin_file(self, file_path: str, data: list | None = None) -> None:
        try:
            if data is None:
                data = []
            if data:
                txt = "\n".join(data)
                txt = txt.strip("\n")
                c = AES.new(key=self.key, mode=AES.MODE_CBC)
                org = c.encrypt(pad(data_to_pad=txt.encode(), block_size=AES.block_size))
                with open(file_path, "wb") as fl:
                    fl.write(c.iv)
                    fl.write(org)
                    fl.close()
        except (Exception, ValueError):
            pass

    def add_bin_data(self, file_path: str, data: str | None = None) -> None:
        try:
            if data is None:
                return

            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    i_v = f.read(16)
                    file = f.read()

                chiph = AES.new(key=self.key, mode=AES.MODE_CBC, iv=i_v)
                d = unpad(chiph.decrypt(file), block_size=AES.block_size)

                with open(file_path, "wb") as fl:
                    c = AES.new(key=self.key, mode=AES.MODE_CBC)
                    org = c.encrypt(pad(data_to_pad=data.encode() + d, block_size=AES.block_size))
                    fl.write(c.iv)
                    fl.write(org)
            else:
                c = AES.new(key=self.key, mode=AES.MODE_CBC)
                org = c.encrypt(pad(data_to_pad=data.encode(), block_size=AES.block_size))
                with open(file_path, "wb") as fl:
                    fl.write(c.iv)
                    fl.write(org)

        except (Exception, ValueError):
            pass

    def get_bin_data(self, file_path: str) -> list[str]:
        try:
            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    iv = f.read(16)
                    if iv:
                        encrypted = f.read()
                    else:
                        return []
                cip = AES.new(self.key, AES.MODE_CBC, iv=iv)
                decrypted = str(unpad(cip.decrypt(encrypted), AES.block_size)).encode(encoding="utf-8")
                return decrypted.decode("utf-8").split("\\n")
        except (Exception, ValueError) as err:
            print("[Cipher.get_bin_data] ERROR: ", err)
        return []


# cipher: Cipher = Cipher()
# data1 = cipher.get_bin_data(file_path="log/logs.bin")
# # open("log.txt", "w").write(f"{''.join(data1)}")
# for i in data1:
#     print(i, end="\n") 
#  App ichidan get_data ni oching
# print(cipher.get_bin_data(file_path="settings/tkn.bin"))