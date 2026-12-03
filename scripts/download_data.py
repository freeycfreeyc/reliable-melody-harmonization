"""Hooktheory 데이터셋 다운로드 (윈도우·맥·리눅스 공용).

실행: python scripts/download_data.py [--test-midi]
- data/raw/Hooktheory.json.gz (약 20MB, CC BY-NC-SA 3.0)
- --test-midi: octave 기준 검증에 썼던 테스트 MIDI도 받는다 (학습에는 필요 없음)
"""
import argparse
import urllib.request
from pathlib import Path

BASE = "https://github.com/chrisdonahue/sheetsage-data/raw/refs/heads/main/hooktheory"
RAW = Path(__file__).resolve().parent.parent / "data/raw"


def fetch(name):
    dest = RAW / name
    if dest.exists():
        print(f"이미 있음: {dest}")
        return
    print(f"다운로드: {name}")
    urllib.request.urlretrieve(f"{BASE}/{name}", dest)
    print(f"  → {dest} ({dest.stat().st_size / 1e6:.1f}MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-midi", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    fetch("Hooktheory.json.gz")
    if args.test_midi:
        fetch("Hooktheory_Test_MIDI.tar.gz")


if __name__ == "__main__":
    main()
