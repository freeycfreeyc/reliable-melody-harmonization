"""발표 대표 멜로디 후보: VALID 곡별로 멜로디만 / 원곡 코드 / 규칙 MIDI를 원곡 키·템포로 내보낸다.

실행: python -m scripts.make_slide_candidates  →  outputs/midi/candidates/
모델 버전까지 (데스크탑): python -m scripts.make_slide_candidates --checkpoint checkpoints/d4_beat/last --seeds 3
"""
import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from harmony.baselines import rule_based
from harmony.export import chord_line
from harmony.midi_io import window_to_midi
from harmony.preprocess import section_bpm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/midi/candidates"

# (분류, 표시 이름, 파일용 이름, [(artist, song), ...])
SONGS = [
    ("K-pop", "IU - 너랑 나 (You and I)", "IU_YouAndI", [("iu", "you-and-i")]),
    ("K-pop", "IU - 분홍신 (Red Shoes)", "IU_RedShoes", [("iu", "red-shoes")]),
    ("K-pop", "BLACKPINK - 마지막처럼", "BLACKPINK_AsIfItsYourLast", [("blackpink", "as-if-its-your-last")]),
    ("K-pop", "BLACKPINK - 휘파람 (Whistle)", "BLACKPINK_Whistle", [("blackpink", "whistle")]),
    ("K-pop", "오마이걸 - Closer", "OhMyGirl_Closer", [("oh-my-girl", "closer")]),
    ("K-pop", "소유 x 매드클라운 - 착해 빠졌어", "Soyu_MadClown_StupidInLove", [("soyu-x-mad-clown", "stupid-in-love")]),
    ("Pop", "Lewis Capaldi - Someone You Loved", "LewisCapaldi_SomeoneYouLoved", [("lewis-capaldi", "someone-you-loved")]),
    ("Pop", "OneRepublic - Counting Stars", "OneRepublic_CountingStars", [("onerepublic", "counting-stars")]),
    ("Pop", "Idina Menzel - Let It Go (겨울왕국)", "Frozen_LetItGo", [("idina-menzel", "let-it-go")]),
    ("Pop", "Mariah Carey - All I Want for Christmas Is You", "MariahCarey_AllIWantForChristmas",
     [("mariah-carey", "all-i-want-for-christmas-is-you")]),
    ("Pop", "Alan Walker - Faded", "AlanWalker_Faded", [("alan-walker", "faded")]),
    ("Pop", "Carly Rae Jepsen - Call Me Maybe", "CarlyRaeJepsen_CallMeMaybe", [("carly-rae-jepsen", "call-me-maybe")]),
    ("Pop", "Luis Fonsi - Despacito", "LuisFonsi_Despacito",
     [("luis-fonsi", "despacito"), ("luis-fonsi", "despacito-ft-daddy-yankee")]),
    ("Pop", "Owl City - Fireflies", "OwlCity_Fireflies", [("owl-city", "fireflies")]),
    ("Pop", "La La Land - Another Day of Sun", "LaLaLand_AnotherDayOfSun",
     [("la-la-land", "another-day-of-sun"), ("justin-hurwitz", "another-day-of-sun")]),
    ("Pop", "John Lennon - Imagine", "JohnLennon_Imagine", [("john-lennon", "imagine")]),
    ("Pop", "The Script - Hall of Fame", "TheScript_HallOfFame", [("the-script", "hall-of-fame")]),
    ("Pop", "Green Day - Boulevard of Broken Dreams", "GreenDay_BoulevardOfBrokenDreams",
     [("green-day", "boulevard-of-broken-dreams")]),
    ("기악·테마", "Pachelbel - Canon in D", "Pachelbel_Canon", [("johann-pachelbel", "canon-in-d-major")]),
    ("기악·테마", "Ryuichi Sakamoto - Merry Christmas Mr. Lawrence", "Sakamoto_MerryChristmasMrLawrence",
     [("ryuchi-sakamoto", "merry-christmas-mr-lawrence")]),
    ("기악·테마", "포켓몬스터 오프닝 (Pokemon Theme)", "Pokemon_OpeningTheme", [("pokemon", "opening-theme")]),
    ("기악·테마", "Axel F (Beverly Hills Cop, 크레이지 프로그)", "AxelF",
     [("harold-faltermeyer", "axel-f"), ("harold-faltermeyer", "beverly-hills-cop-theme---axel-f")]),
]


def beat_time(entry, beat):
    al = entry.get("alignment") or {}
    t = al.get("refined") or al.get("user")
    if not t:
        return None
    bs, ts = t["beats"], t["times"]
    for (b0, t0), (b1, t1) in zip(zip(bs, ts), zip(bs[1:], ts[1:])):
        if b0 <= beat <= b1:
            return t0 + (t1 - t0) * (beat - b0) / (b1 - b0)
    if beat <= bs[0]:
        return ts[0]
    return ts[-1]


def render_tempo(bpm):
    if not bpm:
        return 100.0
    while bpm >= 200:  # 2배속으로 잡힌 정렬 (CLAUDE.md A.8)
        bpm /= 2
    return round(bpm) if bpm >= 50 else 100.0


def load_generator(checkpoint):
    from harmony.generate import Generator
    from harmony.model import load_checkpoint, pick_device

    device = pick_device()
    return Generator(*load_checkpoint(checkpoint, device), device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="주면 모델 생성 버전도 만든다 (예: checkpoints/d4_beat/last)")
    parser.add_argument("--seeds", type=int, default=3, help="모델 생성 seed 수 (같은 멜로디의 서로 다른 생성)")
    args = parser.parse_args()
    gen = load_generator(args.checkpoint) if args.checkpoint else None

    data = json.load(gzip.open(ROOT / "data/raw/Hooktheory.json.gz"))
    wins = defaultdict(list)
    for line in open(ROOT / "data/processed/valid.jsonl"):
        w = json.loads(line)
        sid, k = w["id"].split("#")
        h = data[sid]["hooktheory"]
        wins[(h["artist"], h["song"])].append((sid, int(k), w))

    # 폴더를 지웠다 다시 만들지 않는다: iCloud 동기화 폴더에서 "이름 2" 같은 빈 충돌 사본이 생긴다.
    # 같은 이름의 파일을 덮어쓰기만 한다.
    OUT.mkdir(parents=True, exist_ok=True)
    summary = ["# 대표 멜로디 후보 (VALID 곡만)", "",
               "| 번호 | 분류 | 곡 | 구간 수 |", "|---|---|---|---|"]
    for n, (group, title, fname, keys) in enumerate(SONGS, 1):
        items = [x for key in keys for x in wins.get(key, [])]
        if not items:
            print("없음:", title)
            continue

        def start(x):
            sid, k, _ = x
            t = beat_time(data[sid], 32 * k)
            return (t is None, t or 0, sid, k)

        items.sort(key=start)
        folder = OUT / f"{n:02d}_{fname}"
        folder.mkdir(exist_ok=True)
        lines = [f"{title}", ""]
        for j, (sid, k, w) in enumerate(items, 1):
            e = data[sid]
            tonic = e["annotations"]["keys"][0]["tonic_pitch_class"]
            shift = tonic if tonic <= 6 else tonic - 12  # 원곡 키로 되돌림 (음역 이동 최소)
            t = beat_time(e, 32 * k)
            stamp = f"{int(t // 60)}m{int(t % 60):02d}s" if t is not None else "time-unknown"
            yt = (e.get("youtube") or {}).get("url")
            link = f"{yt}&t={int(t)}s" if yt and t is not None else (yt or "없음")
            tempo = render_tempo(w.get("bpm") or section_bpm(e))
            base = f"{fname}_part{j}_{stamp}"
            window_to_midi({**w, "chords": []}, folder / f"{base}_1melody.mid", tempo=tempo, transpose=shift)
            window_to_midi(w, folder / f"{base}_2original.mid", tempo=tempo, transpose=shift)
            window_to_midi(rule_based(w), folder / f"{base}_3rule.mid", tempo=tempo, transpose=shift)
            gt = re.sub(r"\s+", " ", chord_line(w))
            lines += [f"[part{j}] 원곡 {stamp} 부근 | {w['n_bars']}마디 | {w['mode']} | tension={w['tension']} "
                      f"| 템포 {tempo} | id={w['id']}",
                      f"  유튜브: {link}",
                      f"  원곡 코드 (C 기준 표기): {gt}",
                      f"  규칙 코드 (C 기준 표기): {chord_line(rule_based(w))}"]
            if gen is not None:
                # 윈도우 하나씩 생성한다: 배치 구성에 따라 샘플이 바뀌지 않게 (곡을 골라 다시 만들어도 같은 결과)
                runs = [(f"4model_s{s}", f"모델 seed {s}", None, s) for s in range(1, args.seeds + 1)]
                runs += [("5model_tensionHIGH", "모델 Tension=High", "high", 1),
                         ("6model_tensionLOW", "모델 Tension=Low", "low", 1)]
                for tag, label, tension, seed in runs:
                    pred = gen.generate([w], tension=tension, seed=seed)[0]
                    window_to_midi(pred, folder / f"{base}_{tag}.mid", tempo=tempo, transpose=shift)
                    lines.append(f"  {label} (C 기준 표기): {chord_line(pred)}")
            lines.append("")
        (folder / "index.txt").write_text("\n".join(lines), encoding="utf-8")
        summary.append(f"| {n:02d} | {group} | {title} | {len(items)} |")
        print(f"{n:02d} {title}: {len(items)}구간")
    (OUT / "목록.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (OUT / "README.txt").write_text(README, encoding="utf-8")


README = """발표 대표 멜로디 후보. VALID 곡만 (TEST 동결, TRAIN 곡은 모델이 학습한 곡이라 제외).

폴더: <번호>_<곡>/   목록은 목록.md
파일: <곡>_part<k>_<원곡 시각>_<종류>.mid
  1melody   멜로디만
  2original 멜로디 + 원곡 코드 (사람이 붙인 정답)
  3rule     멜로디 + 규칙 베이스라인 코드
  - part 번호는 원곡에서 나오는 순서. <원곡 시각>은 index.txt의 유튜브 링크 시작 위치와 같다.
  - MIDI는 원곡 키, 원곡 템포(박 정렬에서 계산)로 렌더링했다. 일부 곡은 정렬 오류로 템포가 2배나 절반일 수 있다.
  - index.txt의 코드 심볼은 C 기준으로 조옮김한 표기다 (MIDI는 원곡 키).
  4model_s1~s3       모델(d4_beat/last) 생성, seed만 다름 (윈도우의 Tension 라벨 그대로)
  5model_tensionHIGH 같은 멜로디에 Tension=High를 강제 (seed 1)
  6model_tensionLOW  같은 멜로디에 Tension=Low를 강제 (seed 1)
  - 4~6은 --checkpoint를 줬을 때만 생긴다 (데스크탑). 리랭킹·제약 디코딩 없음, temperature 1.0 / top-p 0.9.
재생성: python -m scripts.make_slide_candidates
"""


if __name__ == "__main__":
    main()
