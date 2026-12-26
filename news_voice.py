"""Makes newscast.mp3 in the host's voice. Run automatically by .github/workflows/newscast.yml"""
import base64, datetime, email.utils, glob, html, json, os, re, subprocess, time, urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo
import numpy as np, sherpa_onnx, soundfile as sf

FEEDS = [('CoinDesk', 'https://www.coindesk.com/arc/outboundfeeds/rss/'), ('Cointelegraph', 'https://cointelegraph.com/rss'),
         ('Decrypt', 'https://decrypt.co/feed'), ('The Block', 'https://www.theblock.co/rss.xml')]

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (DegenDesk)'}), timeout=30).read()

def headlines(limit=9):
    found = []
    for source, url in FEEDS:
        try:
            for item in ET.fromstring(get(url)).iter('item'):
                title = html.unescape(item.findtext('title') or '').strip()
                when = email.utils.parsedate_to_datetime(item.findtext('pubDate')).timestamp()
                if title and time.time() - when < 172800:
                    found.append((when, source, title))
        except Exception as e:
            print('skipped', source, e)
    return [(s, t) for _, s, t in sorted(found, reverse=True)[:limit]]

def market():
    said = []
    for symbol, name in [('BTC', 'Bitcoin'), ('ETH', 'Ethereum'), ('SOL', 'Solana'), ('XRP', 'X R P'), ('HYPE', 'Hyperliquid')]:
        try:
            d = json.loads(get(f'https://api.exchange.coinbase.com/products/{symbol}-USD/stats'))
            last, opened = float(d['last']), float(d['open'])
            change = (last / opened - 1) * 100
            price = f'{round(last):,}' if last >= 100 else f'{last:.2f}'
            said.append(f"{name} is at {price} dollars, {'up' if change >= 0 else 'down'} {abs(change):.1f} percent.")
        except Exception as e:
            print('no price', symbol, e)
    if said:
        return "Now let's check the market over the last 24 hours. " + ' '.join(said)


def script(news, price):
    now = datetime.datetime.now(ZoneInfo('America/Chicago')).strftime('%I:%M %p').lstrip('0')
    lines = [f"You're watching Degen Desk Live from Block Wall Street. It's {now} in Chicago. Here's what's moving."]
    for i, (source, title) in enumerate(news):
        lines.append(f'From {source}. {title}.')
        if price and i == 2:
            lines.append(price)
    lines.append('This is education, not financial advice.')
    return [re.sub(r'\$(\d[\d,.]*)\s*([KMBT]\b|thousand|million|billion|trillion)?',
                   lambda m: m[1] + ' ' + {'K': 'thousand ', 'M': 'million ', 'B': 'billion ', 'T': 'trillion ', None: ''}.get(m[2], (m[2] or '') + ' ') + 'dollars', x) for x in lines]

def main():
    news = headlines()
    if not news:
        raise SystemExit('No headlines, keeping the last newscast')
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
    parts, sr = [], 24000
    for line in script(news, market()):
        audio = tts.generate(line, cfg)
        sr = audio.sample_rate
        parts += [np.asarray(audio.samples, dtype='float32'), np.zeros(int(sr * 0.6), dtype='float32')]
    os.makedirs('out', exist_ok=True)
    sf.write('out/all.wav', np.concatenate(parts), sr)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'out/all.wav', '-af', 'loudnorm=I=-16:TP=-1.5', '-b:a', '64k', 'out/newscast.mp3'], check=True)
    os.remove('out/all.wav')
    json.dump({'made': int(time.time())}, open('out/newscast.json', 'w'))

if __name__ == '__main__':
    main()
