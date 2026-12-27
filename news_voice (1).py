"""Makes newscast.mp3 in the host's voice. Run automatically by .github/workflows/newscast.yml"""
import base64, datetime, difflib, email.utils, glob, html, json, os, re, subprocess, tarfile, time, urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo
import numpy as np, sherpa_onnx, soundfile as sf

FEEDS = [('CoinDesk', 'https://www.coindesk.com/arc/outboundfeeds/rss/'), ('Cointelegraph', 'https://cointelegraph.com/rss'),
         ('Decrypt', 'https://decrypt.co/feed'), ('The Block', 'https://www.theblock.co/rss.xml')]

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (DegenDesk)'}), timeout=30).read()

def summary(item, limit=55):
    """The short teaser the outlet puts in its own feed (never the full article): whole sentences, up to `limit` words."""
    raw = html.unescape(item.findtext('description') or '')
    raw = re.sub(r'<(script|style|figcaption)\b.*?</\1>', ' ', raw, flags=re.S | re.I)
    text = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', raw)).split())
    text = re.split(r'(?:The post .{0,200}appeared first on|Read more|Continue reading)', text)[0]
    kept, count = [], 0
    for sentence in re.split(r'(?<=[.!?]) +', text):
        count += len(sentence.split())
        if count > limit or not sentence.endswith(('.', '!', '?')):
            break
        kept.append(sentence)
    return ' '.join(kept)

def already_read():
    """Headlines read in earlier newscasts, so no story is told twice."""
    repo = os.environ.get('GITHUB_REPOSITORY', 'BlockWallStreetHub/ETHLIVE-DESK')
    try:
        return json.loads(get(f'https://raw.githubusercontent.com/{repo}/audio/newscast.json?t={int(time.time())}')).get('read', [])
    except Exception as e:
        print('no earlier list', e)
        return []

def headlines(limit=8, skip=()):
    found = []
    for source, url in FEEDS:
        try:
            for item in ET.fromstring(get(url)).iter('item'):
                title = html.unescape(item.findtext('title') or '').strip()
                when = email.utils.parsedate_to_datetime(item.findtext('pubDate')).timestamp()
                if title and title not in skip and time.time() - when < 172800:
                    found.append((when, source, title, summary(item)))
        except Exception as e:
            print('skipped', source, e)
    return [(s, t, d) for _, s, t, d in sorted(found, reverse=True)[:limit]]

PRICE_LINES = {}  # each price sentence -> the numbers that must be heard in it

ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = '_ _ twenty thirty forty fifty sixty seventy eighty ninety'.split()

def say_number(n):
    """Whole numbers in words, because the voice stumbles over digits."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (' ' + ONES[n % 10] if n % 10 else '')
    for size, name in ((1000000, 'million'), (1000, 'thousand'), (100, 'hundred')):
        if n >= size:
            rest = n % size
            return say_number(n // size) + ' ' + name + (' ' + say_number(rest) if rest else '')

def price_line(name, last, opened):
    change = (last / opened - 1) * 100
    if last >= 100:
        price, must = say_number(round(last)) + ' dollars', [{round(last)}]
    else:
        whole, cents = divmod(round(last * 100), 100)
        parts = ([say_number(whole) + ' dollars'] if whole else []) + ([say_number(cents) + ' cents'] if cents or not whole else [])
        price = ' and '.join(parts)
        value = (whole * 100 + cents) / 100
        must = [{value, cents} if not whole else {value, whole}]
        if whole and cents:
            must.append({value, cents})
    tenths = round(abs(change) * 10)
    moved = say_number(tenths // 10) + ' point ' + say_number(tenths % 10)
    must.append({tenths / 10})
    text = f"{name} is at {price}, {'up' if change >= 0 else 'down'} {moved} percent."
    PRICE_LINES[text] = must
    return text

def market():
    said = []
    for symbol, name in [('BTC', 'Bitcoin'), ('ETH', 'Ethereum'), ('SOL', 'Solana'), ('XRP', 'X R P'), ('HYPE', 'Hyperliquid')]:
        try:
            d = json.loads(get(f'https://api.exchange.coinbase.com/products/{symbol}-USD/stats'))
            said.append(price_line(name, float(d['last']), float(d['open'])))
        except Exception as e:
            print('no price', symbol, e)
    if said:
        return "Now let's check the market over the last 24 hours. " + ' '.join(said)


def script(news, price):
    now = datetime.datetime.now(ZoneInfo('America/Chicago')).strftime('%I:%M %p').lstrip('0')
    lines = [f"You're watching Degen Desk Live from Block Wall Street. It's {now} in Chicago. Here's what's moving." if news else f"You're watching Degen Desk Live from Block Wall Street. It's {now} in Chicago. No new stories since the last update, so here are the prices."]
    for i, (source, title, detail) in enumerate(news):
        lines.append(f"From {source}. {title.rstrip('.')}. {detail}".strip())
        if price and i == min(2, len(news) - 1):
            lines.append(price)
    if price and not news:
        lines.append(price)
    lines.append('This is education, not financial advice.')
    lines = [re.sub(r'\$(\d[\d,.]*)\s*([KMBT]\b|thousand|million|billion|trillion)?',
                   lambda m: m[1] + ' ' + {'K': 'thousand ', 'M': 'million ', 'B': 'billion ', 'T': 'trillion ', None: ''}.get(m[2], (m[2] or '') + ' ') + 'dollars ', x).replace('dollars .', 'dollars.').replace('dollars ,', 'dollars,').replace('dollars  ', 'dollars ') for x in lines]
    return [re.sub(r'(\d)\.(\d)', r'\1 point \2', x) for x in lines]  # otherwise the voice skips the point

ASR_URL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2'

def listener():
    """A small speech-to-text model used to proof-listen every line before it goes on air."""
    d = 'asr/sherpa-onnx-whisper-tiny.en/'
    if not os.path.isdir(d):
        urllib.request.urlretrieve(ASR_URL, 'asr.tar.bz2')
        with tarfile.open('asr.tar.bz2') as t:
            t.extractall('asr', filter='data')
    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=d + 'tiny.en-encoder.int8.onnx', decoder=d + 'tiny.en-decoder.int8.onnx', tokens=d + 'tiny.en-tokens.txt')

def pieces(line, limit=110):
    """Short pieces are far less likely to break down than long ones."""
    out = []
    for sentence in re.split(r'(?<=[.!?]) +', line):
        while len(sentence) > limit and sentence not in PRICE_LINES:
            cut = sentence.rfind(', ', 30, limit) + 1
            if cut <= 0:
                cut = sentence.rfind(' ', 30, limit)
            if cut <= 0:
                break
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            out.append(sentence)
    joined = []
    for part in out:  # very short pieces come out badly, so attach them to a neighbour
        if joined and part not in PRICE_LINES and joined[-1] not in PRICE_LINES and (len(joined[-1]) < 40 or len(part) < 25) and len(joined[-1]) + len(part) < 160:
            joined[-1] += ' ' + part
        else:
            joined.append(part)
    return joined

def words(text):
    return re.findall(r'[a-z]+', text.lower().replace('$', ' dollars ').replace('%', ' percent '))

def score(asr, text, samples, sr):
    """How much of the line can be understood, 0 to 1. Run-on noise scores 0."""
    if len(samples) / sr > len(text) * 0.11 + 3:
        return 0
    stream = asr.create_stream()
    stream.accept_waveform(sr, samples)
    asr.decode_stream(stream)
    want, heard = words(text), words(stream.result.text)
    if text in PRICE_LINES:  # a price only passes if the right numbers are heard, with no stuttering
        found = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', stream.result.text.replace(',', ''))]
        right = all(any(v in found for v in group) for group in PRICE_LINES[text])
        return 1 if right and len(found) <= len(PRICE_LINES[text]) + 2 else 0
    if not want:
        return 1
    if len(heard) > len(want) * 1.8 + 6:
        return 0
    # names are often spelled differently by the listener, so near matches count
    return sum(bool(difflib.get_close_matches(w, heard, 1, 0.7)) for w in want) / len(want)

def speak(tts, cfg, asr, text, tries=4):
    for _ in range(tries + 4 if text in PRICE_LINES else tries):
        audio = tts.generate(text, cfg)
        samples = np.asarray(audio.samples, dtype='float32')
        if score(asr, text, samples, audio.sample_rate) >= 0.55:
            return samples, audio.sample_rate
        print('redoing:', text)
    print('left out:', text)
    return None, audio.sample_rate

def main():
    done = already_read()
    news = headlines(skip=done)
    price = market()
    if not news and not price:
        raise SystemExit('Nothing new to say, keeping the last newscast')
    open('sample.ogg', 'wb').write(base64.b64decode(os.environ['VOICE_SAMPLE']))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'sample.ogg', '-ar', '24000', '-ac', '1', 'sample.wav'], check=True)
    m = glob.glob(os.environ.get('MODEL_DIR', 'model') + '/*/')[0]
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        pocket=sherpa_onnx.OfflineTtsPocketModelConfig(
            lm_flow=m + 'lm_flow.int8.onnx', lm_main=m + 'lm_main.int8.onnx', encoder=m + 'encoder.onnx',
            decoder=m + 'decoder.int8.onnx', text_conditioner=m + 'text_conditioner.onnx',
            vocab_json=m + 'vocab.json', token_scores_json=m + 'token_scores.json'), num_threads=2)))
    ref, rate = sf.read('sample.wav', dtype='float32')
    cfg = sherpa_onnx.GenerationConfig()
    cfg.reference_audio, cfg.reference_sample_rate, cfg.num_steps = ref, rate, 5
    cfg.extra = {'temperature': '0.4'}
    asr = listener()
    parts, sr, good, total = [], 24000, 0, 0
    for line in script(news, price):
        said = []
        for piece in pieces(line):
            total += 1
            samples, sr = speak(tts, cfg, asr, piece)
            if samples is not None:
                good += 1
                said += [samples, np.zeros(int(sr * 0.15), dtype='float32')]
        if said:
            parts += said + [np.zeros(int(sr * 0.45), dtype='float32')]
    print(f'{good} of {total} pieces passed')
    if good < total * 0.7:
        raise SystemExit('Too many bad lines, keeping the last newscast')
    os.makedirs('out', exist_ok=True)
    sf.write('out/all.wav', np.concatenate(parts), sr)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'out/all.wav', '-af', 'loudnorm=I=-16:TP=-1.5', '-b:a', '64k', 'out/newscast.mp3'], check=True)
    os.remove('out/all.wav')
    json.dump({'made': int(time.time()), 'read': (done + [t for _, t, _ in news])[-300:]}, open('out/newscast.json', 'w'))

if __name__ == '__main__':
    main()
