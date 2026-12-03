"""윈도우 ↔ 토큰 시퀀스 변환 (CLAUDE.md 6.2절).

시퀀스 구조:
  [BOS] [KEY_MAJ|KEY_MIN] [TENSION_HIGH|TENSION_LOW] [RHYTHM_*]? [TEMPO_*]?
  (BAR_k [SECT]? (POS_p PITCH_x DUR_d)*)*   ← 멜로디, 마디마다 마디 번호 토큰 하나
  [SEP]
  (BAR_k [SECT]? [HINT]* (POS_p [FUNC_f]? ROOT_r QUAL_q)*)*   ← 코드, 마디마다 마디 번호 토큰 하나
  [EOS]

- 마디 번호 토큰 (bar_index=True, 기본): BAR_1~BAR_8. 코드 쪽 BAR_3이 멜로디 쪽 BAR_3을 바로 찾아 참고할 수
  있게 한다. 번호 없는 BAR만 쓰면 모델이 BAR 개수를 세어야 해서 멜로디 조건화가 약했다 (2026-10-01,
  CLAUDE.md 6.2절). bar_index=False는 이전 체크포인트 호환용이며, 그때는 모든 마디가 BAR 하나다.
- 멜로디 힌트 (melody_hint=True, 실험): 코드 쪽 각 마디 토큰 뒤에 그 마디 멜로디에서 가장 오래 울리는
  음이름을 최대 MAX_HINTS개 HINT_pc 토큰으로 넣는다. 코드를 고르는 위치 바로 옆에 멜로디 정보를 둬서
  조건화를 쉽게 하려는 것이다. 힌트는 멜로디에서 계산되는 입력이라 손실에서 제외하고(`no_loss_ids`),
  생성 때는 생성기가 자동으로 끼워 넣는다.

- 기능 토큰 (func_token=True, 실험, 2026-10-02): 코드마다 근음 앞에 화성 기능 FUNC_T/S/D를 넣는다
  (harmony.music.FUNCTION). 모델이 "T→S→D→T" 같은 큰 흐름을 먼저 정하고 구체적인 코드를 고르게 해서
  진행 논리를 직접 학습시키려는 장치다. 예측 대상(손실 포함)이다.
- 화성 리듬 조건 (rhythm_cond=True, 실험, 2026-10-02): 조건 토큰 RHYTHM_SLOW/MID/FAST. 윈도우의 마디당 코드 수가
  1 미만이면 SLOW, 1.5 이상이면 FAST, 그 사이는 MID (TRAIN 분포 34% / 38% / 28%). 학습 때는 정답에서 계산하고,
  생성 때는 사용자가 고른다. 원곡처럼 마디 안에서 코드를 쪼개는 진행을 요청할 수 있게 하려는 것이다.

- 코드만 있는 시퀀스 (chord_only=True, 사전학습용, 2026-10-02): Chordonomicon처럼 멜로디·박자 정보가 없는
  코드 진행은 [BOS] [KEY] [TENSION] [NOMELODY] [SEP] ([FUNC]? ROOT QUAL)* [EOS]로 쓴다 (`encode_chord_only`).
  사전학습한 모델로 파인튜닝하려면 파인튜닝 쪽 토크나이저도 chord_only=True여야 어휘가 같다.

- 긴 문맥 (2026-10-03, max_bars=32): 마디 번호 토큰을 BAR_1~BAR_max_bars로 늘린다 (기본 8은 이전과 동일).
  같은 곡의 구간을 시간순으로 이어 붙인 8·16·32마디 윈도우를 학습하기 위함이다 (harmony.preprocess_long).
- 구간 경계 (sect_token=True): 원곡에서 건너뛴 곳(이어지지 않는 구간 사이)이 시작되는 마디에 SECT를 넣는다.
- 음악적 전환 (sect_new=True, 2026-10-06): 시간상 **이어진** 구간 전환(verse->chorus 등)이 시작되는
  마디에 SECT_NEW를 넣는다. SECT는 "이 이음새를 진짜 진행으로 믿지 말라"는 경고이고 SECT_NEW는
  "여기서 음악이 바뀐다"는 정보여서 의미가 반대이므로 토큰을 분리한다. 어디서 바꿀지만 알려주고
  무엇으로 바꿀지는 말하지 않으므로 앞 코드를 베끼는 지름길이 생기지 않는다.
  멜로디 쪽과 코드 쪽 모두. 코드 쪽 SECT는 입력에서 정해지므로 손실에서 제외하고 생성기가 끼워 넣는다.
  가짜 전환(벌스 끝 → 건너뛴 코러스 시작)을 진짜 진행으로 배우지 않게 하려는 표시다.
- 템포 조건 (tempo_cond=True): TEMPO_SLOW(<90 BPM) / MID(90~130) / FAST(>=130) / UNK(정보 없음).
  느린 곡일수록 마디당 코드가 많다 (TRAIN 8마디 윈도우: <90 BPM 1.46개 vs >=150 BPM 1.00개, 스피어만 −0.26).
  멜로디 토큰은 박 단위라 템포를 모르므로 유일하게 "새 정보"인 특성이다 (CLAUDE.md 12절 2026-10-03).
- 리듬 "모름" (rhythm_unk=True): RHYTHM_UNK. 학습 때 리듬 조건을 일정 비율로 가려(조건 드롭아웃, dataset)
  사용자가 리듬을 지정하지 않아도 템포·멜로디로 화성 리듬을 정하게 한다.

- POS는 마디 안 16분음표 위치(0~15), DUR은 16분음표 개수(1~32, 넘으면 32로 자름).
- 코드는 길이 토큰이 없고 다음 코드(또는 윈도우 끝)까지 이어진다.
- 디코딩할 때 연속된 같은 코드는 하나로 합친다 (모델이 같은 코드를 다시 내면 "유지"로 본다).
- 마디마다 코드를 다시 적는 "재명시" 표현을 시험했으나, 모델이 앞 코드를 베끼는 지름길을 써서 긴 지속이
  오히려 2배로 늘어 되돌렸다 (CLAUDE.md 6.2절, 2026-10-01).
- 학습 손실은 SEP 다음 토큰부터 계산한다 (`encode`가 돌려주는 loss_start).
"""
import json
from pathlib import Path

from harmony.music import QUALITY_NAMES, function_of

SPECIALS = ["PAD", "BOS", "EOS", "SEP", "KEY_MAJ", "KEY_MIN", "TENSION_HIGH", "TENSION_LOW", "BAR"]
STEPS_PER_BAR = 16
PITCH_MIN, PITCH_MAX = 36, 96
MAX_DUR = 32
MAX_BARS = 8  # 기본값 (이전 체크포인트와 같다). 긴 문맥 모델은 Tokenizer(max_bars=32)
MAX_HINTS = 4


def sect_new_bars(window):
    """이어진 구간 전환 마디 = 모든 구간 시작 - 끊긴 전환."""
    return set(window.get("section_starts") or ()) - set(window.get("boundaries") or ())
RHYTHM_BOUNDS = (1.0, 1.5)  # 마디당 코드 수: 미만 SLOW / 이상 FAST
RHYTHMS = ("slow", "mid", "fast")
TEMPO_BOUNDS = (90.0, 130.0)  # BPM: 미만 SLOW / 이상 FAST
TEMPOS = ("slow", "mid", "fast", "unk")
CONFIG_NAME = "tokenizer_config.json"


def tempo_label(bpm):
    """BPM(또는 이미 라벨인 문자열) → slow / mid / fast / unk."""
    if isinstance(bpm, str):
        return bpm
    if bpm is None or bpm != bpm or bpm <= 0:
        return "unk"
    return "slow" if bpm < TEMPO_BOUNDS[0] else "fast" if bpm >= TEMPO_BOUNDS[1] else "mid"


def rhythm_label(window):
    """윈도우의 화성 리듬 라벨: 마디당 코드 수로 slow / mid / fast."""
    per_bar = len(window["chords"]) / window["n_bars"]
    return "slow" if per_bar < RHYTHM_BOUNDS[0] else "fast" if per_bar >= RHYTHM_BOUNDS[1] else "mid"


class Tokenizer:
    def __init__(self, bar_index=True, melody_hint=False, func_token=False, rhythm_cond=False,
                 chord_only=False, hint_beat=False, max_bars=MAX_BARS, sect_token=False,
                 sect_new=False, tempo_cond=False,
                 rhythm_unk=False):
        self.bar_index, self.melody_hint = bar_index, melody_hint
        self.func_token, self.rhythm_cond, self.chord_only = func_token, rhythm_cond, chord_only
        self.hint_beat = hint_beat      # 힌트를 박 정렬로 낸다 (각 박의 음이름, 쉬면 HINT_R)
        self.max_bars, self.sect_token, self.tempo_cond = max_bars, sect_token, tempo_cond
        self.sect_new = sect_new      # 이어진 구간 전환(진짜 음악적 전환)을 SECT_NEW로 표시
        self.rhythm_unk = rhythm_unk and rhythm_cond
        # 새 기능을 모두 끈 설정(기본값)은 이전과 어휘가 완전히 같다 (이전 체크포인트 호환)
        self.vocab = (
            SPECIALS
            + ([f"BAR_{k}" for k in range(1, max_bars + 1)] if bar_index else [])
            + ([f"HINT_{pc}" for pc in range(12)] + (["HINT_R"] if hint_beat else []) if melody_hint else [])
            + (["FUNC_T", "FUNC_S", "FUNC_D"] if func_token else [])
            + ([f"RHYTHM_{r.upper()}" for r in RHYTHMS] if rhythm_cond else [])
            + (["NOMELODY"] if chord_only else [])
            + (["SECT"] if sect_token else []) + (["SECT_NEW"] if sect_new else [])
            + ([f"TEMPO_{t.upper()}" for t in TEMPOS] if tempo_cond else [])
            + (["RHYTHM_UNK"] if self.rhythm_unk else [])
            + [f"POS_{i}" for i in range(STEPS_PER_BAR)]
            + [f"PITCH_{p}" for p in range(PITCH_MIN, PITCH_MAX + 1)]
            + [f"DUR_{d}" for d in range(1, MAX_DUR + 1)]
            + [f"ROOT_{r}" for r in range(12)]
            + [f"QUAL_{q}" for q in QUALITY_NAMES]
        )
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.pad_id, self.bos_id, self.eos_id, self.sep_id = (
            self.id[t] for t in ("PAD", "BOS", "EOS", "SEP"))

    # 저장·불러오기: 체크포인트 폴더에 설정을 함께 둔다. 설정 파일이 없으면 이전 형식(bar_index=False).
    def save(self, directory):
        Path(directory, CONFIG_NAME).write_text(json.dumps(self.config()))

    def config(self):
        cfg = {"bar_index": self.bar_index, "melody_hint": self.melody_hint, "func_token": self.func_token,
               "rhythm_cond": self.rhythm_cond, "chord_only": self.chord_only, "hint_beat": self.hint_beat}
        # 새 옵션은 켜졌을 때만 적는다 → 기본 설정의 config(사전학습 캐시 해시)가 이전과 같다
        for k, default in (("max_bars", MAX_BARS), ("sect_token", False), ("sect_new", False),
                           ("tempo_cond", False),
                           ("rhythm_unk", False)):
            if getattr(self, k) != default:
                cfg[k] = getattr(self, k)
        return cfg

    @classmethod
    def load(cls, directory):
        path = Path(directory, CONFIG_NAME)
        return cls(**json.loads(path.read_text())) if path.exists() else cls(bar_index=False)

    def bar_token(self, bar):
        """마디 bar(0부터)의 시작 토큰 이름."""
        return f"BAR_{bar + 1}" if self.bar_index else "BAR"

    def bar_token_id(self, bar):
        return self.id[self.bar_token(bar)]

    @staticmethod
    def is_bar(token):
        return token == "BAR" or token.startswith("BAR_")

    @property
    def no_loss_ids(self):
        """입력으로만 쓰고 예측하지 않는 토큰 (멜로디 힌트, 구간 경계)."""
        return set(self.ids_with_prefix("HINT_")) | set(self.ids_with_prefix("SECT"))

    def bar_extras(self, melody, bar, boundaries=(), sect_new=()):
        """코드 쪽 마디 토큰 바로 뒤에 오는 입력 전용 토큰: 구간 경계 → 멜로디 힌트."""
        return self._sect_tokens(bar, boundaries, sect_new) + self.bar_hints(melody, bar)

    def _sect_tokens(self, bar, boundaries=(), sect_new=()):
        """SECT(끊긴 전환 = 가짜 전환 경고) 또는 SECT_NEW(이어진 구간 전환 = 진짜 음악적 전환).

        둘의 의미가 반대이므로 같은 토큰으로 묶지 않는다 (2026-10-06).
        """
        if self.sect_token and bar in boundaries:
            return ["SECT"]
        if self.sect_new and bar in sect_new:
            return ["SECT_NEW"]
        return []

    def condition_positions(self):
        """접두부에서 RHYTHM·TEMPO 토큰의 위치 (조건 드롭아웃용). 없으면 None."""
        pos = 3
        rhythm = pos if self.rhythm_cond else None
        tempo = pos + (1 if self.rhythm_cond else 0) if self.tempo_cond else None
        return rhythm, tempo

    def bar_hints(self, melody, bar):
        """마디 bar(0부터)의 힌트 토큰 이름: 그 마디에서 오래 울리는 음이름 순, 최대 MAX_HINTS개."""
        if not self.melody_hint:
            return []
        lo, hi = bar * 4, (bar + 1) * 4
        if self.hint_beat:
            # 박마다 그때 울리는 음 (겹치면 가장 높은 음, 없으면 HINT_R). 순서가 박 위치를 뜻한다.
            out = []
            for beat in range(MAX_HINTS):
                t = lo + beat
                sounding = [p for onset, dur, p in melody if onset <= t < onset + dur]
                out.append(f"HINT_{max(sounding) % 12}" if sounding else "HINT_R")
            return out
        weight = {}
        for onset, dur, pitch in melody:
            overlap = min(onset + dur, hi) - max(onset, lo)
            if overlap > 0:
                weight[pitch % 12] = weight.get(pitch % 12, 0) + overlap
        ranked = sorted(weight, key=lambda pc: (-weight[pc], pc))[:MAX_HINTS]
        return [f"HINT_{pc}" for pc in ranked]

    def __len__(self):
        return len(self.vocab)

    def ids_with_prefix(self, prefix):
        return [i for t, i in self.id.items() if t.startswith(prefix)]

    # ---------- 인코딩 ----------
    @staticmethod
    def _fit_pitch(p):
        while p < PITCH_MIN:
            p += 12
        while p > PITCH_MAX:
            p -= 12
        return p

    @staticmethod
    def _step(beats):
        return round(beats * 4)  # 박 → 16분음표 칸

    def _melody_events(self, melody):
        """같은 위치의 음은 가장 높은 음만 남긴다 (단선율 보장)."""
        by_step = {}
        for onset, dur, pitch in melody:
            s = self._step(onset)
            if s not in by_step or pitch > by_step[s][1]:
                by_step[s] = (max(1, min(MAX_DUR, self._step(dur))), pitch)
        return sorted((s, d, self._fit_pitch(p)) for s, (d, p) in by_step.items())

    def encode_prefix(self, mode, tension, melody, n_bars, rhythm="mid", tempo=None, boundaries=(),
                      sect_new=()):
        """조건 + 멜로디 + SEP. 생성 시 모델 입력으로 쓴다.

        rhythm: slow/mid/fast(/unk) — rhythm_cond일 때만. tempo: BPM 숫자 또는 라벨 — tempo_cond일 때만.
        boundaries: 원곡에서 건너뛴 구간이 시작되는 마디 번호(0부터) — sect_token일 때만.
        """
        assert n_bars <= self.max_bars or not self.bar_index, f"{n_bars}마디 > max_bars {self.max_bars}"
        toks = ["BOS", "KEY_MAJ" if mode == "major" else "KEY_MIN",
                "TENSION_HIGH" if tension == "high" else "TENSION_LOW"]
        if self.rhythm_cond:
            toks.append(f"RHYTHM_{rhythm.upper()}")
        if self.tempo_cond:
            toks.append(f"TEMPO_{tempo_label(tempo).upper()}")
        events = self._melody_events(melody)
        for bar in range(n_bars):
            toks.append(self.bar_token(bar))
            toks += self._sect_tokens(bar, boundaries, sect_new)
            for s, d, p in events:
                if s // STEPS_PER_BAR == bar:
                    toks += [f"POS_{s % STEPS_PER_BAR}", f"PITCH_{p}", f"DUR_{d}"]
        toks.append("SEP")
        return [self.id[t] for t in toks]

    def encode_chords(self, chords, n_bars, melody=(), mode="major", boundaries=(), sect_new=()):
        """melody는 힌트 계산용(melody_hint), mode는 기능 토큰용(func_token), boundaries는 구간 경계용(sect_token)."""
        toks = []
        for bar in range(n_bars):
            toks.append(self.bar_token(bar))
            toks += self.bar_extras(melody, bar, boundaries, sect_new)
            for onset, _dur, root, quality in chords:
                s = self._step(onset)
                if s // STEPS_PER_BAR == bar:
                    toks.append(f"POS_{s % STEPS_PER_BAR}")
                    if self.func_token:
                        toks.append(f"FUNC_{function_of(root, mode)}")
                    toks += [f"ROOT_{root}", f"QUAL_{quality}"]
        toks.append("EOS")
        return [self.id[t] for t in toks]

    def encode_chord_only(self, mode, tension, chords):
        """코드만 있는 시퀀스 (사전학습용). chords = [[root, quality], ...]. → (ids, loss_start)."""
        assert self.chord_only, "chord_only=True 토크나이저에서만 쓴다"
        toks = ["BOS", "KEY_MAJ" if mode == "major" else "KEY_MIN",
                "TENSION_HIGH" if tension == "high" else "TENSION_LOW", "NOMELODY", "SEP"]
        loss_start = len(toks)
        for root, quality in chords:
            if self.func_token:
                toks.append(f"FUNC_{function_of(root, mode)}")
            toks += [f"ROOT_{root}", f"QUAL_{quality}"]
        toks.append("EOS")
        return [self.id[t] for t in toks], loss_start

    def encode(self, window):
        """윈도우 → (토큰 id 리스트, 손실 시작 위치)."""
        boundaries = window.get("boundaries", ())
        sect_new = sect_new_bars(window)
        prefix = self.encode_prefix(window["mode"], window["tension"], window["melody"], window["n_bars"],
                                    window.get("rhythm") or rhythm_label(window), window.get("bpm"), boundaries,
                                    sect_new)
        chords = self.encode_chords(window["chords"], window["n_bars"], window["melody"], window["mode"],
                                    boundaries, sect_new)
        return prefix + chords, len(prefix)

    # ---------- 디코딩 ----------
    def decode_chords(self, ids, n_bars):
        """SEP 이후 코드 토큰 → [[onset, dur, root, quality], ...]. 형식이 깨진 토큰은 건너뛴다."""
        toks = [self.vocab[i] for i in ids]
        events, bar, i = [], -1, 0
        while i < len(toks) and toks[i] != "EOS":
            t = toks[i]
            if self.is_bar(t):
                bar += 1
                i += 1
            elif t.startswith("POS_") and bar >= 0:
                j = i + 1 + (i + 1 < len(toks) and toks[i + 1].startswith("FUNC_"))  # 기능 토큰은 건너뛴다
                if j + 1 < len(toks) and toks[j].startswith("ROOT_") and toks[j + 1].startswith("QUAL_"):
                    step = bar * STEPS_PER_BAR + int(t[4:])
                    events.append([step / 4, None, int(toks[j][5:]), toks[j + 1][5:]])
                    i = j + 2
                else:
                    i += 1
            else:
                i += 1
        merged = []  # 같은 코드를 다시 고른 경우는 "유지"로 합친다
        for e in events:
            if not merged or merged[-1][2:] != e[2:]:
                merged.append(e)
        events = merged
        end = n_bars * 4
        for k, e in enumerate(events):
            nxt = events[k + 1][0] if k + 1 < len(events) else end
            e[1] = max(nxt, e[0] + 0.25) - e[0]
        return events

    def decode(self, ids):
        """전체 시퀀스 → 윈도우 형식 dict (멜로디·코드·조건)."""
        toks = [self.vocab[i] for i in ids]
        sep = toks.index("SEP")
        n_bars = sum(self.is_bar(t) for t in toks[:sep])
        melody, bar = [], -1
        for k, t in enumerate(toks[:sep]):
            if self.is_bar(t):
                bar += 1
            elif t.startswith("POS_") and k + 2 < sep:
                step = bar * STEPS_PER_BAR + int(t[4:])
                melody.append([step / 4, int(toks[k + 2][4:]) / 4, int(toks[k + 1][6:])])
        return {
            "mode": "major" if "KEY_MAJ" in toks[:sep] else "minor",
            "tension": "high" if "TENSION_HIGH" in toks[:sep] else "low",
            "n_bars": n_bars, "melody": melody,
            "chords": self.decode_chords(ids[sep + 1:], n_bars),
        }
