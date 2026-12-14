# OpenAI-style picture request against a nordchat: python3 httptest.py URL PHOTO "question" [max_tokens]
import base64, json, sys, time, urllib.request
url, photo, q = sys.argv[1], sys.argv[2], sys.argv[3]; mx = int(sys.argv[4]) if len(sys.argv) > 4 else 120
mime = 'image/png' if photo.endswith('.png') else 'image/jpeg'
uri = 'data:%s;base64,%s' % (mime, base64.b64encode(open(photo, 'rb').read()).decode())
body = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}}, {'type': 'text', 'text': q}]}], 'max_tokens': mx, 'stream': False}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=900))
print('%.1fs' % (time.time() - t), json.dumps(r.get('timings')))
print(r['choices'][0]['message']['content'] if 'choices' in r else r)
