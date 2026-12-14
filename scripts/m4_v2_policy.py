"""Frozen deterministic text rules for both references and decoded gloss strings. No fitted vocabulary."""
import re
import unicodedata as ud

VERSION='FRONT_V2_DOT_COMMA_20261213'
SEED=42
RATIO=(8,1)
HARD=frozenset({'bracket_split','terminal_symbol','backslash','annotation_note','broken_quote',
                'mixed_sentence','hyphen_review','repeated_punct','leading_punct','internal_comma',
                'inconsistent_id','invalid_text'})
WORD=re.compile(r'[^\W\d_]+')
PLAIN=r'[^\W\d_]+(?: [^\W\d_]+)*'
ACCENTS={a+ud.normalize('NFC',b+mark):ud.normalize('NFC',a+mark)+b
         for a,b in ('oa','oe','uy') for mark in '\u0300\u0301\u0303\u0309\u0323'}

def spell(match):
    w=match.group()
    if w.startswith('qu') or w[-2:] not in ACCENTS or any(c in 'aăâeêioôơuưy' for c in w[:-2]):return w
    return w[:-2]+ACCENTS[w[-2:]]

def base(text):
    s=' '.join(ud.normalize('NFC',text).replace('\u200b','').lower().split())
    return re.sub(r'\s+([?!.,:;…])',r'\1',s)

def unit(text):
    t=base(text)
    if not t:raise ValueError('Empty gloss')
    if re.fullmatch(r'[^()]+\([^()]+\)[.,?!]?',t):
        t=re.sub(r'\s*\(\s*',' (',t)
        t=re.sub(r'\s*\)',')',t)
    t=WORD.sub(spell,t)
    if t[-1] in '.,' and len(t[:-1].replace(' ',''))>=2 and re.fullmatch(PLAIN,t[:-1]):
        t=t[:-1]
    return t

def sequence(raw):
    if isinstance(raw,str):raw=raw.split('|')
    tokens=tuple(unit(t) for t in raw)
    # Sentence-final standalone full stop is punctuation only. No external transcript is required.
    if len(tokens)>1 and tokens[-1]=='.' and any(c.isalnum() for c in tokens[-2]):
        tokens=tokens[:-1]
    return tokens

def transcript_group(text):
    # Coarse identity for duplicate blocking only. Never a target.
    return ' '.join(re.findall(r'\w+',WORD.sub(spell,base(text))))

def flags(raw,clean):
    tags=set()
    if len(clean)<len(raw):tags.add('detached_final_period')
    for t in raw[:len(clean)]:
        if not any(c.isalnum() for c in t):tags.add('terminal_symbol')
        if t.count('(')!=t.count(')'):tags.add('bracket_split')
        elif '(' in t:tags.add('parenthetical')
        if '\\' in t:tags.add('backslash')
        if 'qipecd' in t:tags.add('annotation_note')
        if t.count('"')%2 or t.count('“')!=t.count('”'):tags.add('broken_quote')
        if re.search(r'[.?!]\s*[^\W\d_]',t):tags.add('mixed_sentence')
        if re.search(r'\w,\s*[^\W\d_]',t):tags.add('internal_comma')
        if ' - ' in t:tags.add('hyphen_review')
        if re.search(r'[.,!?;:]{2,}',t):tags.add('repeated_punct')
        if t[0] in ',.:;!?' and len(t)>1:tags.add('leading_punct')
        if any(ud.category(ch).startswith('C') or ch in '�▁␠' for ch in t):tags.add('invalid_text')
    if any(a!=b and c==d for a,b,c,d in zip(raw,raw[1:],clean,clean[1:])):tags.add('new_repeat')
    return tags

def ctc_required(tokens):
    return len(tokens)+sum(a==b for a,b in zip(tokens,tokens[1:]))

def bpe_input(gloss):
    if '▁' in gloss or '␠' in gloss:raise ValueError('reserved boundary')
    return '▁'+gloss.replace(' ','␠')

def bpe_inverse(units):
    t=''.join(units)
    if not t:return []
    if not t.startswith('▁'):raise ValueError('invalid boundary')
    return t[1:].replace('␠',' ').split('▁')
