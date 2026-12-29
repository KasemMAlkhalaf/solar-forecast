"""Скачивает GEFCom2014 Solar из репозитория Dumas et al. и проверяет контрольную сумму."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/jonathandumas/generative-models/c1eff78cd17bb943bfd79d13dbee7bdc03c66955/GEFcom2014/data/solar_new.csv"
SHA256 = "c963eca1291e433b4c191ce181df69c51a12b12121db1d4566835c038a1e226b"


def main():
    out = Path("data/solar_new.csv")
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        print("Скачивание:", URL)
        out.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    if hashlib.sha256(out.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"Контрольная сумма {out} не совпала. Удалите файл и повторите.")
    print("Готово:", out)


if __name__ == "__main__":
    main()
