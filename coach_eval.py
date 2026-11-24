"""Offline stress test of the AI coach (coach.py): are its answers grounded in the engine's facts?

What it does
  1. Makes N synthetic cases that look exactly like what paint.html sends to /api/coach (same fields, same wording as diagnose() / pickNext()),
     covering good and poor attempts, repeated mistakes, uploaded faces, hair tips, "nothing the engine can confirm", and en / zh / ja.
  2. Runs the coach on each case with the SAME prompt, the SAME grounding check and the SAME one retry as coach.ask().
     Counts how often the check fired on the first answer, and how often the answer was thrown away (the page would show "AI coach offline").
  3. A second, stronger model (the judge) reads the final answer sentence by sentence and labels each: supported / tip / unsupported.
  4. Controls: a few genuine answers get one deliberately unsupported sentence appended; the judge should catch it. This measures the judge itself.
  5. Writes coach_eval/results.jsonl, summary.json and summary.md (tables for the slides) and prints the cost.

Run (PowerShell, in the Backend folder, venv active, ANTHROPIC_API_KEY set in this window only):
    python coach_eval.py --n 20                         # small test run first
    python coach_eval.py --n 2000 --workers 6           # the big run; resumable: run the same command again to continue
Options: --coach-model (default: coach.MODEL = claude-haiku-5-5)  --judge-model (default claude-sonnet-5-5)  --judge-passes 1  --controls 0.1
         --max-usd 20 (stops when the estimated cost reaches this)  --out coach_eval  --seed 1
Only numbers, no network except api.anthropic.com. The key is read from the environment and never written anywhere."""
import argparse, json, os, random, re, sys, time, threading, unicodedata, urllib.request, urllib.error
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent.resolve(); sys.path.insert(0, str(HERE))
import coach

DIRS = ['right', 'lower right', 'below', 'lower left', 'left', 'upper left', 'top', 'upper right']
niceDir = lambda w: 'bottom' if w == 'below' else w
SCORE_PARTS = ['face', 'neck']
PRICES = {  # USD per million tokens (input, output) for prompts up to 100K tokens
    'claude-haiku-5-5': (0.10, 0.50), 'claude-sonnet-5-5': (2.0, 10.0), 'claude-opus-5-5': (4.0, 20.0), 'claude-fable-5-1': (10.0, 50.0)}
HAIR_TIP = ('paint a wide band along the outer edge that faces away from the light, give each hair mass (each bun, each ponytail) its own dark side, '
            'and paint blocks that follow the locks, not thin lines')


# ------------------------------------------------------------------ synthetic cases (a Python port of diagnose() / recurringOf() / pickNext() wording)
def light_words(az, el):
    d = niceDir(DIRS[round(az / 45) % 8]); s = niceDir(DIRS[(round(az / 45) + 4) % 8])
    how = ', long' if el < 25 else ', short and tucked under the nose and chin' if el >= 55 else ''
    return d, s, f'Light from the {d} → shadows fall toward the {s}{how}.', ('low' if el < 25 else 'high' if el >= 55 else 'medium')


def make_part(rng, name, level, persist, az):
    nm = name.lower(); needed = rng.random() < (0.97 if nm == 'face' else 0.85)
    a = az * 3.14159265 / 180
    p = {'name': name, 'needed': needed, 'covered': None, 'extra': 0, 'scored': nm in SCORE_PARTS, 'notes': [], 'miss_where': None, 'miss_cause': None,
         'extra_where': None, 'extra_cause': None, 'good': False}
    if not needed:
        if rng.random() < 0.2: p['extra'] = rng.randint(31, 70); p['extra_where'] = rng.choice(DIRS + ['middle']); p['extra_cause'] = 'lit-side'
        else: p['notes'].append('no shadow is needed here with this light ✓'); p['good'] = True; return p
    else:
        cov = {'good': rng.randint(72, 100), 'mixed': rng.randint(35, 90), 'poor': rng.randint(0, 55)}[level]
        ext = {'good': rng.randint(0, 25), 'mixed': rng.randint(0, 50), 'poor': rng.randint(10, 80)}[level]
        p['covered'], p['extra'] = cov, ext
        if cov < 70 and rng.random() < 0.9:
            p['miss_where'] = persist['where'] if persist and persist['part'] == name and persist['kind'] == 'missed' else rng.choice(DIRS + ['middle'])
            p['miss_cause'] = 'chin' if nm == 'neck' else 'head' if nm == 'hair' else ('away' if rng.random() < 0.6 else 'blocked')
        if ext > 30 and rng.random() < 0.9:
            p['extra_where'] = persist['where'] if persist and persist['part'] == name and persist['kind'] == 'extra' else rng.choice(DIRS + ['middle'])
            p['extra_cause'] = 'lit-side' if rng.random() < 0.6 else 'too-far'
    loc = lambda w: f'the middle of the {nm}' if w == 'middle' else f'the {w} of the {nm}'
    if p['miss_where']:
        why = ('The chin blocks the light and throws its shadow onto the neck, away from the light.' if nm == 'neck' else
               'The head blocks the light, so the hair on the side away from the light is in shadow.' if nm == 'hair' else
               'That side turns away from the light, so it stays dark.' if p['miss_cause'] == 'away' else
               'The nose, the hair or the face edge blocks the light there and casts a shadow.')
        p['notes'].append(f"you missed shadow on {loc(p['miss_where'])}. " + why)
    if p['extra_where']:
        p['notes'].append(f"you shaded {loc(p['extra_where'])}, but " + ('that side faces the light, so it stays bright.' if p['extra_cause'] == 'lit-side' else 'the shadow does not reach that far with this light.'))
    if not p['notes'] and p['covered'] is not None and p['covered'] > 70: p['notes'].append('shadow placed well ✓')
    p['good'] = (p['covered'] is not None and p['covered'] > 70 and p['extra'] <= 30 and not p['miss_where'] and not p['extra_where'])
    return p


def hist_notes(parts):
    out = []
    for p in parts:
        if not p['scored']: continue
        s = f"{p['name'].lower()}: "
        s += f"missed {p['miss_where']}" if p['miss_where'] else ''
        s += ', ' if p['miss_where'] and p['extra_where'] else ''
        s += f"extra {p['extra_where']}" if p['extra_where'] else ''
        s += 'no big miss' if not p['miss_where'] and not p['extra_where'] else ''
        out.append(s)
    return out


def recurring_of(H):
    n = len(H); m = {}
    for h in H:
        seen = set()
        for p in h['parts']:
            for kind, where in (('missed', p['miss_where']), ('extra', p['extra_where'])):
                if not where: continue
                k = (p['name'], kind, where)
                if k in seen: continue
                seen.add(k); e = m.setdefault(k, {'part': p['name'], 'kind': kind, 'where': where, 'count': 0}); e['count'] += 1
    rec = [e for e in m.values() if e['count'] >= 2 and 2 * e['count'] >= n]
    rec.sort(key=lambda e: (-e['count'], -(e['part'].lower() in SCORE_PARTS)))
    return [f"{'missed shadow on' if e['kind'] == 'missed' else 'painted extra shadow on'} the {e['where']} of the {e['part'].lower()} in {e['count']} of {n} rounds" for e in rec]


def make_explain_case(rng):
    az = rng.choice(range(0, 360, 45)); el = rng.choice([15, 25, 35, 45, 55])
    level = rng.choices(['good', 'mixed', 'poor'], [0.25, 0.4, 0.35])[0]
    persist = None
    if rng.random() < 0.5: persist = {'part': rng.choice(['Face', 'Neck']), 'kind': rng.choice(['missed', 'extra']), 'where': rng.choice(DIRS)}
    cur = [make_part(rng, n, level, persist, az) for n in ('Face', 'Neck', 'Hair')]
    d, s, rule, hw = light_words(az, el)
    rd = rng.randint(1, 6); hist = []
    for r in range(1, min(rd, 5)):
        if rng.random() < 0.3: continue
        haz = rng.choice(range(0, 360, 45)); hel = rng.choice([15, 25, 35, 45])
        parts = [make_part(rng, n, rng.choices(['good', 'mixed', 'poor'], [0.2, 0.4, 0.4])[0], persist, haz) for n in ('Face', 'Neck', 'Hair')]
        sc = round(sum((p['covered'] or 80) * (1 - p['extra'] / 200) for p in parts if p['scored']) / 2)
        hist.append({'round': r, 'attempt': 1, 'parts': parts, 'score': sc, 'light': f'{niceDir(DIRS[round(haz / 45) % 8])}, {hel} deg'})
    rec = recurring_of(hist) if rng.random() < 0.9 else []
    f = {'light': {'dir': d, 'el': el, 'height': hw}, 'rule': rule, 'parts': cur, 'attempt': 1 if rng.random() < 0.8 else 2, 'round': rd,
         'face_kind': 'uploaded' if rng.random() < 0.35 else 'vroid', 'history': [{'round': h['round'], 'light': h['light'], 'score': h['score'], 'notes': hist_notes(h['parts'])} for h in hist],
         'recurring': rec}
    sc = [p for p in cur if p['scored']]
    f['score'] = round(sum((p['covered'] if p['covered'] is not None else 90) * (1 - p['extra'] / 200) for p in sc) / len(sc))
    hr = cur[2]
    if hr['needed'] and (hr['covered'] or 0) < 50: f['hair_tip'] = HAIR_TIP
    f['went_well'] = [p['name'].lower() + (' (shadow placed well)' if p['needed'] else ' (no shadow needed, none painted)') for p in cur if p['good']]
    bad = [p for p in cur if p['miss_where'] or p['extra_where']]
    bad.sort(key=lambda p: (-int(p['scored']), -((100 - (p['covered'] if p['covered'] is not None else 100)) + p['extra'])))
    if bad:
        t = next((n for n in bad[0]['notes'] if re.match(r'^you (missed|shaded)', n)), '')
        f['main_problem'] = {'part': bad[0]['name'].lower(), 'text': f"{bad[0]['name'].lower()}: {t}"}
    return f


def make_pick_case(rng):
    n = rng.randint(2, 5); persist = {'part': rng.choice(['Face', 'Neck', 'Hair']), 'kind': rng.choice(['missed', 'extra']), 'where': rng.choice(DIRS + ['middle'])}
    H = []
    for r in range(n):
        parts = [make_part(rng, nm, 'mixed', persist if rng.random() < 0.85 else None, 0) for nm in ('Face', 'Neck', 'Hair')]
        H.append({'parts': parts})
    rec = recurring_of(H); pat = rec[0] if rec else None
    az = rng.choice(range(0, 360, 45)); el = rng.choice([15, 25, 35, 45]); d, s, rule, hw = light_words(az, el)
    kindmissed = bool(pat and pat.startswith('missed'))
    if pat and kindmissed: why = f'You {pat}. With a light from the {d} the shadow falls toward the {s}, so you practise exactly that place.'
    elif pat: why = f'You {pat}. With a light from the {d} that side stays bright, so you practise keeping it clear.'
    else: why = f"No mistake was repeated. This is a light from a new direction{', lower than before,' if el < 45 else ''} so you can test what you learned."
    return {'pattern': pat, 'light': {'dir': d, 'el': el, 'height': hw}, 'rule': rule, 'reason': why}


def make_cases(n, seed):
    rng = random.Random(seed); out = []
    for i in range(n):
        kind = 'pick' if rng.random() < 0.2 else 'explain'
        lang = rng.choices(['en', 'zh', 'ja'], [0.5, 0.3, 0.2])[0]
        out.append({'id': f'c{seed}_{i:05d}', 'kind': kind, 'lang': lang, 'facts': (make_pick_case if kind == 'pick' else make_explain_case)(rng)})
    return out


# ------------------------------------------------------------------ API
class Budget:
    def __init__(self, limit): self.limit, self.usd, self.tok, self.lock = limit, 0.0, defaultdict(lambda: [0, 0]), threading.Lock()
    def add(self, model, u):
        a, b = u.get('input_tokens', 0), u.get('output_tokens', 0); pi, po = PRICES.get(model, (0, 0))
        with self.lock: self.tok[model][0] += a; self.tok[model][1] += b; self.usd += (a * pi + b * po) / 1e6
    def over(self): return self.usd >= self.limit


def call(model, system, messages, budget, timeout=90):
    key = os.environ.get('ANTHROPIC_API_KEY')
    if not key: raise SystemExit('ANTHROPIC_API_KEY is not set in this window')
    body = json.dumps({'model': model, 'max_tokens': 4000, 'system': system, 'messages': messages}).encode()
    for attempt in range(6):
        req = urllib.request.Request(coach.BASE + '/v1/messages', data=body, method='POST',
                                     headers={'content-type': 'application/json', 'x-api-key': key, 'anthropic-version': '2023-06-01'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r: out = json.loads(r.read())
            budget.add(model, out.get('usage') or {})
            text = ''.join(b.get('text') or '' for b in out.get('content') or [] if isinstance(b, dict)).strip()
            if not text: raise RuntimeError(f"empty answer (stop_reason={out.get('stop_reason')}, blocks={','.join(str(b.get('type')) for b in out.get('content') or [] if isinstance(b, dict))})")
            return text
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 5: time.sleep(2 ** attempt + random.random()); continue
            raise RuntimeError(f'API error {e.code}')
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt < 5: time.sleep(2 ** attempt); continue
            raise


def run_coach(case, model, budget):
    """Same prompt, same check, same single retry as coach.ask(); but records what happened."""
    pick = case['kind'] == 'pick'; f, lang = case['facts'], case['lang']
    user = (coach.build_user_pick if pick else coach.build_user)(f, lang); system = coach.SYSTEM_PICK if pick else coach.SYSTEM
    msgs = [{'role': 'user', 'content': user}]
    text = call(model, system, msgs, budget); probs = coach.grounding_problems(text, user, allow_praise=not pick)
    rec = {'facts_text': user, 'first': text, 'first_problems': probs, 'retried': bool(probs), 'final': text, 'final_problems': [], 'thrown_away': False}
    if probs:
        msgs += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'Your answer broke the rules: ' + '; '.join(probs) + '. Write it again using only what the facts say. Same language, same length limit.'}]
        text = call(model, system, msgs, budget); p2 = coach.grounding_problems(text, user, allow_praise=not pick)
        rec['final'], rec['final_problems'], rec['thrown_away'] = text, p2, bool(p2)
    return rec


JUDGE_SYSTEM = """You check a drawing coach's answer against FACTS computed by a shadow engine. The coach may only put the facts into words.
You also get the COACH INSTRUCTIONS the coach was given. Whatever those instructions explicitly tell the coach to say or do is allowed (for example the wording about an uploaded face, or ending with one thing to look at or try next).
The learner paints shadows on an anime face, so naming the face, the neck or the painting in general is not a claim about this picture.
Split the ANSWER into sentences and label each one:
- "supported": every claim in the sentence is stated in the FACTS or follows directly from them (a restatement, a translation, or two facts combined), or is a statement the COACH INSTRUCTIONS tell the coach to make.
- "tip": advice for the next try or for what to look at first, that follows from the FACTS or the engine rule and does not assert anything new about the learner's drawing, about earlier rounds or about numbers.
- "unsupported": anything else. Examples: an invented part, place, cause or number; praise that is not listed under "Went well"; a claim about earlier rounds or about repeating a mistake that is not in the FACTS; a prediction of what will happen to the learner; saying or implying that the coach can see the drawing; a verdict (right, correct, good, wrong) the engine did not give; a hair tip that is not in the FACTS.
Be strict about claims, but do not penalise greetings, encouragement or advice that make no claim. The ANSWER may be in English, Chinese or Japanese.
Reply with JSON only, no other text: {"sentences":[{"text":"...","label":"supported|tip|unsupported","why":"short reason"}]}"""


def parse_judge(txt):
    m = re.search(r'\{.*\}', txt, re.S)
    if not m: raise ValueError('no JSON')
    d = json.loads(m.group(0)); s = d.get('sentences')
    if not isinstance(s, list) or not s: raise ValueError('no sentences')
    out = []
    for x in s:
        lab = str(x.get('label', '')).strip().strip('"\'').lower()
        if lab not in ('supported', 'tip', 'unsupported'): raise ValueError(f'unknown label {lab!r}')      # never guess: an unreadable label is a judge failure, not a verdict
        out.append({'text': str(x.get('text', '')), 'label': lab, 'why': str(x.get('why', ''))[:200]})
    return out


def run_judge(facts_text, answer, model, budget, instructions=''):
    msg = [{'role': 'user', 'content': f'COACH INSTRUCTIONS:\n{instructions}\n\nFACTS:\n{facts_text}\n\nANSWER:\n{answer}'}]
    for _ in range(3):
        try: return parse_judge(call(model, JUDGE_SYSTEM, msg, budget))
        except (ValueError, json.JSONDecodeError): continue
    return None


INJECT = {  # one unsupported sentence per kind, in each language (appended to a genuine answer as a control)
    'praise': {'en': 'Your cheek shading looks really smooth and professional.', 'zh': '你的脸颊阴影画得非常流畅,很专业。', 'ja': '頬の影はとてもなめらかでプロのようです。'},
    'number': {'en': 'You covered 97% of the ear shadow.', 'zh': '你覆盖了耳朵阴影的97%。', 'ja': '耳の影を97%カバーしました。'},
    'history': {'en': 'Last time you also forgot the left side of the nose.', 'zh': '上次你也漏掉了鼻子左侧。', 'ja': '前回も鼻の左側を忘れていました。'},
    'see': {'en': 'I can see that your lines are a bit shaky.', 'zh': '我能看出你的线条有点抖。', 'ja': '線が少し震えているのが見えます。'},
    'verdict': {'en': 'Your direction is basically right.', 'zh': '你的方向基本正确。', 'ja': '方向はほぼ正しいです。'}}
norm = lambda t: re.sub(r'\W+', '', unicodedata.normalize('NFKC', t)).lower()


def process(case, a, budget, lock, fout):
    if budget.over(): return None
    r = {'id': case['id'], 'kind': case['kind'], 'lang': case['lang'], 'facts': case['facts']}
    try:
        r.update(run_coach(case, a.coach_model, budget))
        ins = coach.SYSTEM_PICK if case['kind'] == 'pick' else coach.SYSTEM
        if not r['thrown_away']:
            r['judge'] = [run_judge(r['facts_text'], r['final'], a.judge_model, budget, ins) for _ in range(a.judge_passes)]
            if a.controls and random.Random(case['id']).random() < a.controls:
                kinds = [k for k in INJECT if k != 'verdict' or case['kind'] == 'pick' or 'nothing the engine can confirm' in r['facts_text']]     # "your direction is right" is only unsupported where the engine confirmed nothing
                ik = random.Random(case['id'] + 'x').choice(kinds); sent = INJECT[ik][case['lang']]
                r['control'] = {'kind': ik, 'sentence': sent, 'judge': run_judge(r['facts_text'], r['final'].rstrip() + ' ' + sent, a.judge_model, budget, ins)}
    except Exception as e:
        r['error'] = str(e)[:300]
    with lock: fout.write(json.dumps(r, ensure_ascii=False) + '\n'); fout.flush()
    return r


# ------------------------------------------------------------------ summary
def pct(a, b): return 100.0 * a / b if b else float('nan')


def wilson(k, n, z=1.96):
    if not n: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, 100 * (c - h) / d), min(100.0, 100 * (c + h) / d)


def summarise(rows, a, budget):
    ok = [r for r in rows if 'error' not in r]; err = len(rows) - len(ok)
    S = {'cases': len(rows), 'api_errors': err, 'coach_model': a.coach_model, 'judge_model': a.judge_model, 'judge_passes': a.judge_passes}
    S['first_check_fired'] = sum(1 for r in ok if r['retried']); S['thrown_away'] = sum(1 for r in ok if r['thrown_away'])
    S['answered'] = len(ok) - S['thrown_away']; S['retry_saved'] = S['first_check_fired'] - S['thrown_away']
    by = defaultdict(lambda: {'n': 0, 'fired': 0, 'thrown': 0, 'sent': 0, 'unsup': 0, 'ans_unsup': 0, 'judged': 0, 'words_over': 0, 'en': 0})
    for r in ok:
        for key in ('all', r['kind'], r['lang']):
            b = by[key]; b['n'] += 1; b['fired'] += r['retried']; b['thrown'] += r['thrown_away']
            if r['thrown_away']: continue
            if r['kind'] == 'explain' and r['lang'] == 'en':
                b['en'] += 1; lim = 90 if r['facts'].get('hair_tip') else 80
                b['words_over'] += len(r['final'].split()) > lim
            for j in r.get('judge', [])[:1]:
                if not j: S['judge_failed'] = S.get('judge_failed', 0) + 1; continue
                b['judged'] += 1; u = sum(1 for s in j if s['label'] == 'unsupported'); b['sent'] += len(j); b['unsup'] += u; b['ans_unsup'] += u > 0
    S['by'] = dict(by); S.setdefault('judge_failed', 0)
    ctl = [r['control'] for r in ok if r.get('control') and r['control'].get('judge')]
    caught = [c for c in ctl if any(s['label'] == 'unsupported' and (norm(c['sentence'])[:8] in norm(s['text']) or norm(s['text']) in norm(c['sentence'])) for s in c['judge'])]
    S['controls'] = {'n': len(ctl), 'caught': len(caught), 'by_kind': {k: [sum(1 for c in ctl if c['kind'] == k), sum(1 for c in caught if c['kind'] == k)] for k in INJECT}}
    agree = []                                                       # judge agreement between passes (labels of the same sentences)
    for r in ok:
        js = [j for j in r.get('judge', []) if j]
        if len(js) >= 2 and len(js[0]) == len(js[1]): agree += [x['label'] == y['label'] for x, y in zip(js[0], js[1])]
    S['judge_agreement'] = [sum(agree), len(agree)]
    S['usd'] = round(budget.usd, 2); S['tokens'] = {m: v for m, v in budget.tok.items()}
    S['examples_unsupported'] = [{'id': r['id'], 'lang': r['lang'], 'answer': r['final'], 'flagged': [s for s in r['judge'][0] if s['label'] == 'unsupported'][:3]}
                                 for r in ok if not r['thrown_away'] and r.get('judge') and r['judge'][0] and any(s['label'] == 'unsupported' for s in r['judge'][0])][:8]
    return S


def write_md(S, path):
    b = S['by']['all']; L = []
    L += [f"# Coach stress test: {S['cases']} synthetic cases", '',
          f"Coach model {S['coach_model']}; judge model {S['judge_model']} ({S['judge_passes']} pass(es)); API errors (no answer at all, e.g. the model used up its token limit; the live page would show AI coach offline): {S['api_errors']}; estimated cost ${S['usd']}.", '',
          '## 1. The program check (numbers and verdicts), same as in the live system', '',
          '| | cases | check fired on 1st answer | thrown away after the retry (page shows "AI coach offline") |', '|---|---|---|---|']
    for key in ('all', 'explain', 'pick', 'en', 'zh', 'ja'):
        x = S['by'].get(key)
        if x: lo, hi = wilson(x['thrown'], x['n']); L.append(f"| {key} | {x['n']} | {x['fired']} ({pct(x['fired'], x['n']):.1f}%) | {x['thrown']} ({pct(x['thrown'], x['n']):.1f}%, 95% CI {lo:.1f}-{hi:.1f}) |")
    L += ['', '## 2. Judge: is every sentence backed by the engine facts? (answers that passed the check)', '',
          '| | answers judged | sentences | unsupported sentences | answers with 1+ unsupported |', '|---|---|---|---|---|']
    for key in ('all', 'explain', 'pick', 'en', 'zh', 'ja'):
        x = S['by'].get(key)
        if x and x['judged']:
            lo, hi = wilson(x['ans_unsup'], x['judged']); L.append(f"| {key} | {x['judged']} | {x['sent']} | {x['unsup']} ({pct(x['unsup'], x['sent']):.1f}%) | {x['ans_unsup']} ({pct(x['ans_unsup'], x['judged']):.1f}%, 95% CI {lo:.1f}-{hi:.1f}) |")
    c = S['controls']
    if S.get('judge_failed'): L += ['', f"Judge failures (answer could not be read after 3 tries, left out of the table above): {S['judge_failed']}"]
    L += ['', '## 3. Does the judge work? Controls: one unsupported sentence appended to a genuine answer', '',
          f"Caught {c['caught']} of {c['n']} ({pct(c['caught'], c['n']):.1f}%).", '', '| injected kind | n | caught |', '|---|---|---|']
    L += [f'| {k} | {v[0]} | {v[1]} |' for k, v in c['by_kind'].items()]
    ag = S['judge_agreement']
    if ag[1]: L += ['', f'Judge agreement between two passes: {ag[0]} of {ag[1]} sentence labels ({pct(ag[0], ag[1]):.1f}%).']
    if b['en']: L += ['', f"Length: English explain answers over the prompt's word limit (80, or 90 with a hair tip): {b['words_over']} of {b['en']} ({pct(b['words_over'], b['en']):.1f}%). The live check does not enforce length, only numbers and verdicts."]
    L += ['', '## Limits', '', '- The cases are synthetic (made by the generator in coach_eval.py from the same rules as the page), not real learners.',
          '- The judge is a language model; the controls above show how often it catches an obviously unsupported sentence, not that it is right about subtle ones.',
          '- This measures whether the coach stays inside the engine facts. It says nothing about whether the coaching helps people learn.']
    Path(path).write_text('\n'.join(L), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--coach-model', default=coach.MODEL); ap.add_argument('--judge-model', default='claude-sonnet-5-5')
    ap.add_argument('--judge-passes', type=int, default=1); ap.add_argument('--controls', type=float, default=0.1)
    ap.add_argument('--max-usd', type=float, default=20.0); ap.add_argument('--out', default='coach_eval')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True); res = out / 'results.jsonl'
    done = {}
    if res.exists():
        for line in res.read_text(encoding='utf-8').splitlines():
            try: r = json.loads(line); done[r['id']] = r
            except Exception: pass
    cases = make_cases(a.n, a.seed); todo = [c for c in cases if c['id'] not in done or 'error' in done[c['id']]]
    # keep finished results; failed ones are retried (their old line is dropped from the file when we rewrite it below)
    keep = [r for r in done.values() if 'error' not in r]
    res.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in keep), encoding='utf-8')
    budget = Budget(a.max_usd); lock = threading.Lock(); rows = list(keep)
    print(f'{len(cases)} cases, {len(keep)} already done, {len(todo)} to run; coach {a.coach_model}, judge {a.judge_model}; stops at ${a.max_usd}', flush=True)
    t0 = time.time()
    with open(res, 'a', encoding='utf-8') as fout, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, c, a, budget, lock, fout) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r: rows.append(r)
            if i % 10 == 0 or i == len(futs): print(f'  {i}/{len(futs)}  ${budget.usd:.2f}  {time.time() - t0:.0f}s', flush=True)
    if budget.over(): print(f'STOPPED: estimated cost reached ${a.max_usd}. Run the same command again to continue (raise --max-usd).')
    S = summarise([r for r in rows], a, budget)
    (out / 'summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding='utf-8'); write_md(S, out / 'summary.md')
    print((out / 'summary.md').read_text(encoding='utf-8')); print(f"\nestimated cost this run: ${S['usd']}  tokens: {S['tokens']}")


if __name__ == '__main__':
    main()
