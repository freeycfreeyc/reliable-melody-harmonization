"""Chordonomicon 다운로드 (윈도우·맥·리눅스 공용).

실행: python scripts/download_chordonomicon.py
- data/raw/chordonomicon_v2.csv (약 264MB, CC BY-NC 4.0, Hugging Face ailsntua/Chordonomicon)
- 출처: Kantarelis et al., CHORDONOMICON (arXiv:2410.22046). 레포에는 올리지 않는다.
"""
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/ailsntua/Chordonomicon/resolve/main/chordonomicon_v2.csv"
DEST = Path(__file__).resolve().parent.parent / "data/raw/chordonomicon_v2.csv"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"이미 있음: {DEST} ({DEST.stat().st_size / 1e6:.0f}MB)")
        return
    tmp = DEST.with_suffix(".part")

    def progress(blocks, block_size, total):
        done = blocks * block_size
        if total > 0 and blocks % 2000 == 0:
            print(f"  {done / 1e6:.0f} / {total / 1e6:.0f}MB")

    print(f"다운로드: {URL}")
    urllib.request.urlretrieve(URL, tmp, progress)
    tmp.rename(DEST)
    print(f"완료: {DEST} ({DEST.stat().st_size / 1e6:.0f}MB)")


if __name__ == "__main__":
    main()
