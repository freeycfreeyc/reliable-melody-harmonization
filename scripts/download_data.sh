#!/usr/bin/env bash
# Hooktheory 데이터셋 (Sheet Sage 배포본, CC BY-NC-SA 3.0) 다운로드
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
BASE=https://github.com/chrisdonahue/sheetsage-data/raw/refs/heads/main/hooktheory
curl -L --fail -o data/raw/Hooktheory.json.gz "$BASE/Hooktheory.json.gz"
# octave 기준 검증 등에 쓸 테스트 MIDI가 필요하면 아래 주석 해제
# curl -L --fail -o data/raw/Hooktheory_Test_MIDI.tar.gz "$BASE/Hooktheory_Test_MIDI.tar.gz"
ls -la data/raw
