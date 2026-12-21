"""Gemini Developer API transport, with no retries or fallback."""
import json
import os
import time
from urllib.request import Request, urlopen
from urllib.parse import quote

BASE = 'https://generativelanguage.googleapis.com/v1beta/'

def request(path, payload=None):
    req = Request(BASE + path, data=json.dumps(payload).encode() if payload is not None else None,
                  headers={'x-goog-api-key': os.environ['GEMINI_API_KEY'], 'Content-Type':'application/json'})
    with urlopen(req, timeout=90) as response:
        return json.load(response)

def available_models():
    path = 'models?pageSize=100'
    names = set()
    while path:
        result = request(path)
        names.update(m['name'].removeprefix('models/') for m in result.get('models', [])
                     if 'generateContent' in m.get('supportedGenerationMethods', []))
        token = result.get('nextPageToken')
        path = 'models?pageSize=100&pageToken='+quote(token, safe='') if token else None
    return names

def complete(model, prompt, config):
    start = time.perf_counter()
    result = request('models/'+quote(model, safe='')+':generateContent', {
        'contents':[{'role':'user','parts':[{'text':prompt}]}],
        'generationConfig':{'temperature':config['temperature'], 'maxOutputTokens':config['max_completion_tokens']}})
    elapsed = time.perf_counter()-start
    choice = next(iter(result.get('candidates', [])), {})
    answer = ''.join(p.get('text','') for p in choice.get('content',{}).get('parts',[]) if not p.get('thought'))
    return {'response':answer, 'latency_s':elapsed,
            'finish_reason':choice.get('finishReason','BLOCKED').lower(), 'usage':result.get('usageMetadata',{}),
            'returned_model':result.get('modelVersion'), 'cost_usd':None}
