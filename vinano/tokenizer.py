"""Lossless syllable-like tokens with UTF-8 byte fallback and CVNSS features."""
import collections
import json
import pathlib
import re
import subprocess

PAD, BOS, EOS, SEP = range(4)
OFFSET = 260
PIECES = re.compile(r"\w+|[^\w]", re.UNICODE)

def base27_group(code):
    n = 0
    for char in code.lower():
        if not ("a" <= char <= "z"):
            return 0
        n = (27*n + ord(char)-96) % 511
    return n+1 if code else 0

class Tokenizer:
    def __init__(self, words, codes):
        if not isinstance(words,list) or not isinstance(codes,list) or len(words) != len(codes) or len(words)>3836:
            raise ValueError("Invalid vocabulary")
        if not all(isinstance(w,str) and 0<len(w)<=256 for w in words+codes):
            raise ValueError("Invalid token")
        if len(set(words)) != len(words) or any(not w.isalpha() for w in words):
            raise ValueError("Invalid vocabulary surface")
        for w in words+codes:
            w.encode("utf-8",errors="strict")
        self.words, self.codes = list(words), list(codes)
        self.ids = {w: i+OFFSET for i,w in enumerate(words)}
        self.groups = [0]*OFFSET + [base27_group(c) for c in codes]

    @classmethod
    def build(cls, texts, limit=4096):
        if not OFFSET <= limit <= 4096:
            raise ValueError("Vocabulary limit must be 260..4096")
        counter = collections.Counter(p for text in texts for p in PIECES.findall(text) if p.isalpha() and len(p)<=256)
        words = sorted(counter, key=lambda p: (-counter[p],p))[:limit-OFFSET]
        out = subprocess.run(["node", str(pathlib.Path(__file__).with_name("bridge.cjs"))],
            input=json.dumps(words, ensure_ascii=False), encoding="utf-8",
            capture_output=True, check=True, timeout=120)
        return cls(words, json.loads(out.stdout))

    def __len__(self):
        return OFFSET+len(self.words)

    def encode(self, text):
        result=[]
        for p in PIECES.findall(text):
            if p in self.ids:
                result.append(self.ids[p])
            else:
                result.extend(4+b for b in p.encode("utf-8"))
        return result

    def bounded(self, text, limit, suffix=False):
        """Truncate without splitting a UTF-8 code point."""
        if limit<0: raise ValueError("Negative token budget")
        ids=self.encode(text)
        if len(ids)<=limit: return ids
        ids=(ids[-limit:] if suffix else ids[:limit]) if limit else []
        while ids:
            try:
                self.decode(ids,errors="strict")
                break
            except UnicodeDecodeError:
                if suffix: ids=ids[1:]
                else: ids=ids[:-1]
        return ids

    def decode(self, ids, errors="replace"):
        out=bytearray()
        for t in ids:
            if 4 <= t < OFFSET:
                out.append(t-4)
            elif OFFSET <= t < len(self):
                out.extend(self.words[t-OFFSET].encode("utf-8"))
            elif t not in (PAD,BOS,EOS,SEP):
                raise ValueError("Invalid token ID")
        return out.decode("utf-8", errors=errors)

    def to_dict(self):
        return {"words":self.words,"codes":self.codes}
