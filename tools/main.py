import hashlib
import string

from speechbrain.utils.text_to_sequence import lowercase

BASE62 = string.digits + string.ascii_letters

def sha256_base62(path: str, length: int = 8) -> str:
    # SHA-256 Hash
    h = hashlib.sha256(path.encode("utf-8")).digest()

    # In Integer umwandeln
    num = int.from_bytes(h, "big")

    # Base62-Encoding
    chars = []
    while num > 0:
        num, rem = divmod(num, 62)
        chars.append(BASE62[rem])

    base62_hash = "".join(reversed(chars))

    # deterministisch kürzen
    return lowercase(base62_hash[:length])


if __name__ == "__main__":
    print(sha256_base62("wertzjhgfdsnmjuztrdvsnhg"))