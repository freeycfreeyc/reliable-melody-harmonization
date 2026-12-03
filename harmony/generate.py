"""멜로디 + 조건 → 코드 생성 (배치, KV 캐시).

제약의 종류:
- 형식 제약 (항상 적용): 출력이 BAR → (POS ROOT QUAL)* 문법을 따르고, 마디 수가 입력과 같고,
  마디 안 POS가 증가하도록 마스킹한다. 또 멜로디가 시작됐는데 아직 코드가 없으면, 첫 멜로디 음 위치(또는 그
  이전)에 코드를 두게 한다 (첫 마디들이 비는 출력은 못갖춘마디가 아니면 부자연스럽다는 청취 피드백, 2026-10-02).
  해석 가능하고 자연스러운 형식을 보장할 뿐이며 실험 변수가 아니다.
- 기능 토큰(tokenizer.func_token): POS 다음에 기능(FUNC_T/S/D)을 먼저 고르고, 근음은 그 기능에 속하는 것만
  허용한다 (harmony.music.FUNCTION). 충돌 제약이 켜져 있으면 충돌 없는 근음·종류가 하나라도 있는 기능만 허용.
- 화성 리듬 조건(tokenizer.rhythm_cond): generate(rhythm=...)로 slow/mid/fast를 준다. None이면 윈도우의
  정답에서 계산한 라벨(평가용)을 쓴다.
- 각 출력에는 lm_score(코드 내용 토큰 ROOT·QUAL의 평균 로그확률, 마스크·벌점 적용 전 모델 분포 기준)가
  붙는다. 여러 후보 중 고르기(harmony.rerank)에 쓴다.
- 충돌 제약 (constrained=True, 실험 변수): 코드 시작 위치부터 그 마디 끝까지의 강박 멜로디 음과
  충돌(harmony.metrics.is_clash)하는 근음·품질을 마스킹한다. 또 새 마디가 시작될 때 이전 코드가 이어지면서
  그 마디의 강박 음과 충돌하게 되면, 그 음 이전(또는 같은 위치)에 새 코드를 두도록 POS를 제한한다.
  허용되는 후보가 없으면 제약을 풀어 준다.
- 지속 벌점 (hold_penalty=λ, 실험 변수): 화성 정체(같은 코드를 여러 마디 끄는 반복 퇴행)를 줄이는 부드러운 벌점.
  같은 코드가 hold_free_bars(기본 2)마디를 넘어 이어지게 만드는 선택지(새 코드 없이 다음 마디로 넘어가는
  BAR·EOS, 또는 같은 코드를 다시 고르는 QUAL)의 logit에서 λ × (넘는 마디 수)를 뺀다. 금지하지 않으므로
  모델이 강하게 원하면 여전히 유지할 수 있고, 바꾸는 위치도 마디 어디든 된다.
"""
import torch

from harmony.metrics import is_clash, is_strong_beat
from harmony.music import FUNCTION, QUALITY_NAMES
from harmony.tokenizer import STEPS_PER_BAR, rhythm_label, sect_new_bars

# 디코딩 상태
START, AFTER_EVENT, AFTER_POS, AFTER_FUNC, AFTER_ROOT, DONE = range(6)


class _State:
    def __init__(self, window):
        self.n_bars = window["n_bars"]
        self.mode = window["mode"]
        self.func = None        # 고른 화성 기능 (기능 토큰 사용 시)
        self.bars = 0           # 지금까지 나온 BAR 수 (= 현재 마디 번호, 1부터)
        self.last_pos = -1      # 현재 마디에서 마지막 POS
        self.phase = START
        self.onset = None       # 고르고 있는 코드의 시작 시각(박)
        self.root = None
        self.chord = None       # 지금 울리고 있는 (근음, 품질)
        self.chord_start = 0    # 지금 코드가 시작된 마디 번호
        self.out = []           # 생성된 토큰 id
        self.melody = window["melody"]
        self.boundaries = set(window.get("boundaries", ()))  # 원곡에서 건너뛴 구간이 시작되는 마디 (0부터)
        self.sect_new = sect_new_bars(window)                # 이어진 구간 전환 마디
        self.forced = []        # 다음 스텝들에 강제로 넣을 토큰 id (구간 경계 SECT, 멜로디 힌트)
        self.first_note = min((on for on, _d, _p in window["melody"]), default=None)
        self.lm_sum, self.lm_n = 0.0, 0
        self.strong = [(on, p % 12) for on, _d, p in window["melody"] if is_strong_beat(on)]

    def melody_ahead(self):
        """현재 코드 시작부터 그 마디 끝까지의 강박 멜로디 pitch class."""
        bar_end = self.bars * 4
        return [pc for on, pc in self.strong if self.onset <= on < bar_end]

    def first_clash_step(self):
        """새 마디 시작 직후, 이어지는 코드가 이 마디에서 처음 충돌하는 칸(0~15). 없으면 None."""
        if self.chord is None:
            return None
        bar_start = (self.bars - 1) * 4
        for on, pc in self.strong:
            if bar_start <= on < bar_start + 4 and is_clash(pc, *self.chord):
                return round((on - bar_start) * 4)
        return None

    def hold_if_kept(self):
        """지금 코드를 현재 마디 끝까지 유지하면 그 코드가 걸치는 마디 수."""
        return self.bars - self.chord_start + 1


def split_window(w, size):
    """긴 윈도우를 size마디 조각들로 나눈다 (마디 상한이 짧은 모델로 긴 입력을 생성하기 위함).

    각 조각은 그 구간의 멜로디만 갖고 시간은 조각 시작 기준이다. 정답 코드·경계도 같이 자른다.
    """
    pieces = []
    for start in range(0, w["n_bars"], size):
        n = min(size, w["n_bars"] - start)
        lo, hi = start * 4, (start + n) * 4
        pieces.append({**w, "n_bars": n,
                       "melody": [[on - lo, d, p] for on, d, p in w["melody"] if lo <= on < hi],
                       "chords": [[max(on, lo) - lo, min(on + d, hi) - max(on, lo), r, q]
                                  for on, d, r, q in w["chords"] if on < hi and on + d > lo],
                       "boundaries": [b - start for b in w.get("boundaries", ()) if start < b < start + n],
                       "section_starts": [b - start for b in w.get("section_starts", ())
                                          if start < b < start + n]})
    return pieces


def join_pieces(window, preds, size):
    """조각별 생성 결과를 원래 윈도우 시간으로 이어 붙인다 (연속된 같은 코드는 합친다)."""
    chords = []
    for k, p in enumerate(preds):
        off = k * size * 4
        for on, d, r, q in p["chords"]:
            if chords and chords[-1][2:] == [r, q] and abs(chords[-1][0] + chords[-1][1] - (on + off)) < 1e-6:
                chords[-1][1] += d
            else:
                chords.append([on + off, d, r, q])
    lm = [p.get("lm_score", 0.0) for p in preds]
    return {**window, "tension": preds[0]["tension"], "chords": chords, "lm_score": sum(lm) / len(lm)}


class Generator:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.device = model, tok, device
        self.pos_ids = [tok.id[f"POS_{i}"] for i in range(STEPS_PER_BAR)]
        self.root_ids = [tok.id[f"ROOT_{r}"] for r in range(12)]
        self.qual_ids = [tok.id[f"QUAL_{q}"] for q in QUALITY_NAMES]

    def _clash_free_quals(self, root, pcs):
        return [q for q in QUALITY_NAMES if not any(is_clash(pc, root, q) for pc in pcs)]

    def _allowed(self, st, constrained):
        """상태에 따라 허용되는 토큰 id 목록."""
        tok = self.tok
        if st.phase == DONE:
            return [tok.pad_id]
        if st.phase == START:
            return [tok.bar_token_id(0)]
        if st.phase == AFTER_EVENT:
            bar_start = (st.bars - 1) * 4
            if st.chord is None and st.first_note is not None and st.first_note < bar_start + 4:
                # 멜로디가 이미 시작됐거나 이 마디에서 시작된다 → 첫 음 위치까지 코드를 둬야 한다
                limit = max(0, round((st.first_note - bar_start) * 4))
                return self.pos_ids[st.last_pos + 1:limit + 1] or self.pos_ids[st.last_pos + 1:]
            if constrained and st.last_pos == -1 and st.bars > 0:
                c = st.first_clash_step()
                if c is not None:  # 충돌 전에 새 코드가 나와야 한다
                    return self.pos_ids[:c + 1]
            ids = self.pos_ids[st.last_pos + 1:]
            return ids + ([tok.bar_token_id(st.bars)] if st.bars < st.n_bars else [tok.eos_id])
        pcs = st.melody_ahead() if constrained else []
        if st.phase == AFTER_POS and tok.func_token:  # 기능 먼저
            funcs = ["T", "S", "D"]
            if pcs:
                ok = [f for f in funcs if any(self._clash_free_quals(r, pcs)
                                              for r in range(12) if FUNCTION[st.mode][r] == f)]
                funcs = ok or funcs
            return [tok.id[f"FUNC_{f}"] for f in funcs]
        if st.phase in (AFTER_POS, AFTER_FUNC):
            roots = [r for r in range(12) if st.func is None or FUNCTION[st.mode][r] == st.func]
            if pcs:
                ok = [r for r in roots if self._clash_free_quals(r, pcs)]
                roots = ok or roots
            return [self.root_ids[r] for r in roots]
        # AFTER_ROOT
        if pcs:
            ok = self._clash_free_quals(st.root, pcs)
            if ok:
                return [tok.id[f"QUAL_{q}"] for q in ok]
        return self.qual_ids

    def _hold_penalties(self, st, penalty, free_bars):
        """지속을 늘리는 토큰 id → 뺄 logit 값."""
        if not penalty or st.chord is None or st.phase not in (AFTER_EVENT, AFTER_ROOT):
            return {}
        excess = st.hold_if_kept() - free_bars
        if excess <= 0:
            return {}
        if st.phase == AFTER_EVENT and st.last_pos == -1:  # 이 마디에 새 코드 없이 넘어가기
            nxt = self.tok.bar_token_id(st.bars) if st.bars < st.n_bars else self.tok.eos_id
            return {nxt: penalty * excess}
        if st.phase == AFTER_ROOT and st.root == st.chord[0]:  # 같은 코드를 다시 고르기
            return {self.tok.id[f"QUAL_{st.chord[1]}"]: penalty * excess}
        return {}

    def _advance(self, st, tid):
        t = self.tok.vocab[tid]
        st.out.append(tid)
        if t == "EOS":
            st.phase = DONE
        elif self.tok.is_bar(t):
            st.bars += 1
            st.last_pos = -1
            st.phase = AFTER_EVENT
            st.forced = [self.tok.id[h] for h in
                         self.tok.bar_extras(st.melody, st.bars - 1, st.boundaries, st.sect_new)]
        elif t.startswith("HINT_") or t.startswith("SECT"):
            pass  # 입력 전용 토큰, 상태 변화 없음
        elif t.startswith("POS_"):
            st.last_pos = int(t[4:])
            st.onset = ((st.bars - 1) * STEPS_PER_BAR + st.last_pos) / 4
            st.func = None
            st.phase = AFTER_POS
        elif t.startswith("FUNC_"):
            st.func = t[5:]
            st.phase = AFTER_FUNC
        elif t.startswith("ROOT_"):
            st.root = int(t[5:])
            st.phase = AFTER_ROOT
        elif t.startswith("QUAL_"):
            chord = (st.root, t[5:])
            if chord != st.chord:  # 같은 코드를 다시 고르면 디코딩에서 합쳐지므로 지속으로 본다
                st.chord, st.chord_start = chord, st.bars
            st.phase = AFTER_EVENT

    @torch.no_grad()
    def _batch(self, windows, tensions, gen, constrained, temperature, top_p, hold_penalty, hold_free_bars,
               return_tokens=False, rhythms=None, tempos=None):
        tok, dev = self.tok, self.device
        rhythms = rhythms or ["mid"] * len(windows)
        tempos = tempos or [None] * len(windows)
        prefixes = [tok.encode_prefix(w["mode"], t, w["melody"], w["n_bars"], r, tp,
                                      w.get("boundaries", ()), sect_new_bars(w))
                    for w, t, r, tp in zip(windows, tensions, rhythms, tempos)]
        B, L = len(prefixes), max(map(len, prefixes))
        ids = torch.full((B, L), tok.pad_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for b, p in enumerate(prefixes):  # 왼쪽 패딩
            ids[b, L - len(p):] = torch.tensor(p)
            mask[b, L - len(p):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
        next_pos = pos[:, -1] + 1

        states = [_State(w) for w in windows]
        max_steps = max(w["n_bars"] for w in windows) * (1 + 3 * STEPS_PER_BAR) + 1
        for _ in range(max_steps):
            if all(s.phase == DONE for s in states):
                break
            logits = logits.float().cpu()
            raw_logp = torch.log_softmax(logits, -1)  # 마스크·벌점 전 모델 분포 (lm_score용)
            allow = torch.zeros_like(logits, dtype=torch.bool)
            for b, st in enumerate(states):
                allow[b, self._allowed(st, constrained)] = True
                for tid, p in self._hold_penalties(st, hold_penalty, hold_free_bars).items():
                    logits[b, tid] -= p
            logits = logits.masked_fill(~allow, float("-inf")) / temperature
            probs = torch.softmax(logits, -1)
            if top_p < 1.0:
                sp, si = probs.sort(-1, descending=True)
                drop = sp.cumsum(-1) - sp > top_p
                sp = sp.masked_fill(drop, 0)
                probs = torch.zeros_like(probs).scatter(-1, si, sp)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
            forced_now = set()
            for b, st in enumerate(states):  # 강제 토큰(멜로디 힌트)이 남아 있으면 샘플 대신 넣는다
                if st.forced and st.phase != DONE:
                    nxt[b] = st.forced.pop(0)
                    forced_now.add(b)
            for b, st in enumerate(states):
                if st.phase != DONE:
                    tid = nxt[b].item()
                    if b not in forced_now and st.phase in (AFTER_POS, AFTER_FUNC, AFTER_ROOT):  # 코드 내용 선택
                        st.lm_sum += raw_logp[b, tid].item()
                        st.lm_n += 1
                    self._advance(st, tid)
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], -1)
            out = self.model(input_ids=nxt.view(B, 1).to(dev), attention_mask=mask,
                             position_ids=next_pos.view(B, 1), past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1]
            next_pos = next_pos + 1

        preds = [{**w, "tension": t, "chords": tok.decode_chords(st.out, w["n_bars"]),
                  "lm_score": st.lm_sum / max(1, st.lm_n)}
                 for w, t, st in zip(windows, tensions, states)]
        if return_tokens:  # 디버깅·테스트용: 생성된 원시 토큰 이름
            for p, st in zip(preds, states):
                p["tokens"] = [tok.vocab[i] for i in st.out]
        return preds

    def generate(self, windows, tension=None, constrained=False, hold_penalty=0.0, hold_free_bars=2,
                 temperature=1.0, top_p=0.9, seed=0, batch_size=64, return_tokens=False,
                 n_candidates=1, reranker=None, rhythm=None, tempo=None):
        """tension=None이면 각 윈도우의 라벨을 쓰고, "high"/"low"면 모든 윈도우에 그 조건을 준다.

        n_candidates>1이면 윈도우마다 후보를 그만큼 샘플링하고 reranker(harmony.rerank.Reranker)로 하나를 고른다.
        rhythm: "slow"/"mid"/"fast" (rhythm_cond 모델용). None이면 윈도우의 "rhythm" 값이나 정답에서 계산한 라벨.
                "unk"는 "지정 안 함" (rhythm_unk 모델용: 모델이 템포·멜로디로 화성 리듬을 정한다).
        tempo: BPM 숫자 또는 "slow"/"mid"/"fast"/"unk" (tempo_cond 모델용). None이면 윈도우의 "bpm".
        """
        if rhythm == "unk":
            assert self.tok.rhythm_unk, "rhythm='unk'는 rhythm_unk 토크나이저(--rhythm-dropout>0으로 학습)에서만"
        limit = self.tok.max_bars if self.tok.bar_index else None
        if limit and any(w["n_bars"] > limit for w in windows):
            # 모델의 마디 상한보다 긴 입력: limit마디 조각으로 나눠 따로 생성하고 이어 붙인다 ("긴 문맥 없음" 기준선).
            # 리듬 조건은 원래 윈도우 기준 라벨을 조각에 그대로 준다.
            kw = dict(tension=tension, constrained=constrained, hold_penalty=hold_penalty,
                      hold_free_bars=hold_free_bars, temperature=temperature, top_p=top_p, seed=seed,
                      batch_size=batch_size, n_candidates=n_candidates, reranker=reranker, tempo=tempo)
            flat, owners = [], []
            for i, w in enumerate(windows):
                r = rhythm or w.get("rhythm") or (rhythm_label(w) if w.get("chords") else "mid")
                for piece in (split_window(w, limit) if w["n_bars"] > limit else [w]):
                    flat.append({**piece, "rhythm": r})
                    owners.append(i)
            preds = self.generate(flat, **kw)
            out = []
            for i, w in enumerate(windows):
                mine = [p for p, o in zip(preds, owners) if o == i]
                out.append(join_pieces(w, mine, limit) if w["n_bars"] > limit else mine[0])
            return out
        gen = torch.Generator().manual_seed(seed)
        expanded = [w for w in windows for _ in range(n_candidates)]
        preds = []
        for s in range(0, len(expanded), batch_size):
            ws = expanded[s:s + batch_size]
            ts = [tension or w["tension"] for w in ws]
            rs = [rhythm or w.get("rhythm") or (rhythm_label(w) if w.get("chords") else "mid") for w in ws]
            tps = [tempo if tempo is not None else w.get("bpm") for w in ws]
            preds += self._batch(ws, ts, gen, constrained, temperature, top_p, hold_penalty, hold_free_bars,
                                 return_tokens, rs, tps)
        if n_candidates == 1:
            return preds
        assert reranker is not None, "n_candidates>1이면 reranker가 필요하다"
        if hasattr(reranker, "annotate"):   # prior 점수를 후보 전체에 대해 배치로 채점
            reranker.annotate(preds)
        return [reranker.select(preds[i:i + n_candidates]) for i in range(0, len(preds), n_candidates)]
