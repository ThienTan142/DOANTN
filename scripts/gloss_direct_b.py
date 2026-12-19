"""Private development overlay. Run from the repository with python -m scripts.gloss_direct_b."""
import argparse
import csv
import json
import math
import re
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from m4.data import check, dump, guard, identity, load_raw, np, sha

SOURCE = Path('.state/m4_v21_dedup/release/development')
ORIGIN = '403a2293cc1aa8582a12674b2156bee117e033693bffc3100c945d8e0d4c8f88'
OUT = Path('.state/gloss_direct_b')
PARTS = ('train', 'validation')
NAME = 'GLOSS_DIRECT_B_01'
FILES = ('train.jsonl', 'validation.jsonl', 'units.json')
FIELDS = ('key', 'sid', 'component', 'file', 'offset', 'frames', 'sha', 'fps', 'split')


def contexts(s):
    return [(s[i-1] if i else None, x, s[i+1] if i+1 < len(s) else None)
            for i, x in enumerate(s)]


def normalize(token):
    """One existing lexical gloss in, one out. Never split words or glosses."""
    s = ' '.join(unicodedata.normalize('NFC', token).replace('\u200b', '').lower().split())
    s = re.sub(r'\s+([!?.,;:])', r'\1', s)
    check(s and any(ch.isalnum() for ch in s) and not set('▁␠|\ufffd').intersection(s), 'invalid gloss')
    # Preserve internal questions, punctuation sequences, decimals, quoted notes and abbreviations.
    if (len(s) > 1 and s[-1] in '?!.,:;' and s[-2].isalnum()
            and not set('?!').intersection(s[:-1]) and not re.search(r'(?:\b[^\W\d_]\.){2,}$', s)):
        return s[:-1], s[-1]
    return s, ''


def lines(path):
    with path.open(encoding='utf8') as f:
        for i, line in enumerate(f):
            if i % 400 == 0:
                guard()
            yield json.loads(line)


def source(part):
    check(part in PARTS, 'development only')
    for r in lines(SOURCE / (part + '.jsonl')):
        check(r['split'] == part and r['state'] == 'eligible', 'unexpected source')
        ts = r['tokens']
        pairs = [normalize(g) for g in ts]
        check(all(g == w + mark and normalize(w) == (w, '') for g, (w, mark) in zip(ts, pairs)),
              'non-reversible transformation')
        yield r, tuple(w for w, mark in pairs), [mark for w, mark in pairs]


def source_lock():
    f = SOURCE / 'V21_MANIFEST.json'
    check(sha(f) == ORIGIN, 'source changed')
    meta = json.loads(f.read_bytes())
    check(meta['test_included'] is False, 'development only')
    for part in PARTS:
        name = part + '.jsonl'
        check(sha(SOURCE / name) == meta['files'][name], name)
    return meta


def required(seq):
    return len(seq) + sum(a == b for a, b in zip(seq, seq[1:]))


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow(["'" + s if isinstance(s, str) and s.startswith(('=', '+', '-', '@')) else s for s in row])


def write_line(f, obj):
    print(json.dumps(obj, ensure_ascii=False, separators=(',', ':')), file=f)


def generate(dest):
    meta = source_lock()
    audit = dest / 'audit'
    data = dest / 'development'
    audit.mkdir()
    data.mkdir()
    val_keys = {clean for _, clean, _ in source('validation')}
    # Use validation only to block exact sentence overlap. Never fit a label rule on it.
    blocked = {r['component'] for r, clean, _ in source('train') if clean in val_keys}
    del val_keys
    counts = Counter()
    triples = Counter()
    before = Counter()
    rules = Counter()
    with (audit / 'quarantine.jsonl').open('w', encoding='utf8') as held:
        for r, seq, marks in source('train'):
            before.update(r['tokens'])
            if r['component'] in blocked:
                write_line(held, dict(row=r, normalized=seq, reason='normalized_train_validation_overlap_component'))
                continue
            counts.update(seq)
            triples.update(contexts(seq))
            rules.update(zip(r['tokens'], seq, marks))
    table = {w: i for i, w in enumerate(sorted(counts), 1)}
    change = Counter()
    old_oov = Counter()
    new_oov = Counter()
    converted = Counter()
    validation_types = set()
    for part in PARTS:
        with (data / (part + '.jsonl')).open('w', encoding='utf8') as f, \
             (audit / (part + '_trace.jsonl')).open('w', encoding='utf8') as trace:
            for r, seq, marks in source(part):
                if part == 'train' and r['component'] in blocked:
                    continue
                raw = r['tokens']
                check(len(raw) == len(seq) and required(seq) <= r['frames'], 'CTC length')
                row = {k:r[k] for k in FIELDS}
                row['tokens'] = seq
                if part == 'train':
                    row['target_ids'] = [table[t] for t in seq]
                    row['weight'] = sum(round(1e9 * triples[c]**-.5) for c in contexts(seq)) / (1e9 * len(seq))
                else:
                    validation_types.update(seq)
                    a = [t for t in raw if t not in before]
                    b = [t for t in seq if t not in counts]
                    change['old_oov_clips'] += bool(a)
                    change['new_oov_clips'] += bool(b)
                    old_oov.update(a)
                    new_oov.update(b)
                    for x, y in zip(raw, seq):
                        if (x in before) != (y in counts):
                            converted[x, y, 'covered' if y in counts else 'lost'] += 1
                write_line(f, row)
                write_line(trace, dict(key=r['key'], raw_sign_sentence=r['raw_sign_sentence'],
                                      previous=raw, lexical=seq, punctuation=marks))
                change[part + '_clips'] += 1
                change[part + '_tokens'] += len(seq)
                change[part + '_changed'] += sum(bool(m) for m in marks)
                change[part + '_changed_clips'] += any(marks)
                change[part + '_new_repeats'] += required(seq) - required(raw)
    check(change['validation_clips'] == meta['validation'] and sum(before.values()) == 112870, 'source totals')
    dump(data / 'units.json', dict(blank_id=0, gloss_to_id=table, train_sha256=sha(data/'train.jsonl')))
    manifest = dict(name=NAME, source=ORIGIN, classes=len(table)+1, test_included=False,
                    train=change['train_clips'], validation=change['validation_clips'],
                    files={n:sha(data/n) for n in FILES})
    dump(data / 'DIRECT_MANIFEST.json', manifest)
    write_csv(audit / 'train_mapping.csv', ['Trước', 'Sau', 'Dấu tách riêng', 'Số lượt', 'ID mới'],
              ((x, y, m, n, table[y]) for (x, y, m), n in sorted(rules.items())))
    write_csv(audit / 'validation_coverage.csv', ['Trước','Sau','Trạng thái','Lượt'],
              ((*k, n) for k, n in converted.most_common()))
    write_csv(audit / 'remaining_oov.csv', ['Gloss OOV', 'Lượt validation'], new_oov.most_common())
    write_csv(audit / 'vocabulary.csv', ['ID', 'Gloss', 'Lượt train'],
              ((i, w, counts[w]) for w, i in table.items()))
    review = [(g, counts[g], g.split(' (')[0]) for g in sorted(counts)
              if ' (' in g or any(ch in g for ch in '!?')]
    write_csv(audit / 'review_only.csv', ['Giữ nguyên', 'Lượt train', 'Phần trước ngoặc để rà thủ công'], review)
    stats = dict(change, previous_types=len(before), previous_rare=sum(n < 5 for n in before.values()),
                 types=len(counts), rare=sum(n < 5 for n in counts.values()), validation_types=len(validation_types),
                 previous_oov=sum(old_oov.values()), previous_oov_types=len(old_oov),
                 oov=sum(new_oov.values()), oov_types=len(new_oov), review_types=len(review),
                 quarantine_components=len(blocked), quarantine_clips=meta['train']-change['train_clips'],
                 covered=sum(n for (_,_,k),n in converted.items() if k=='covered'),
                 lost=sum(n for (_,_,k),n in converted.items() if k=='lost'))
    check(stats['quarantine_clips'] == sum(1 for _ in lines(audit/'quarantine.jsonl')), 'quarantine coverage')
    check(stats['oov']==stats['previous_oov']-stats['covered']+stats['lost'],'OOV reconciliation')
    dump(audit / 'coverage.json', stats)
    return stats


def prepare(root, *, manifest_sha):
    """Return train, validation, vocab, stats for m4.engine.Run. No annotations enter the encoder."""
    guard()
    f = root / 'DIRECT_MANIFEST.json'
    check(sha(f) == manifest_sha, 'manifest digest')
    m = json.loads(f.read_bytes())
    check(m['name'] == NAME and m['source'] == ORIGIN and m['test_included'] is False
          and set(m['files']) == set(FILES), 'index schema')
    for n in FILES:
        check(sha(root/n) == m['files'][n], n)
    u = json.loads((root/'units.json').read_bytes())
    check(set(u) == {'blank_id','gloss_to_id','train_sha256'} and u['blank_id']==0
          and u['train_sha256']==m['files']['train.jsonl'], 'wrong vocabulary')
    table = u['gloss_to_id']
    vocab = sorted(table)
    check(m['classes']==len(vocab)+1 and list(range(1,len(vocab)+1))==[table[w] for w in vocab], 'IDs')
    seen = set()
    digests = set()
    keys = set()
    sets = []
    slack = None
    for part in PARTS:
        rows = []
        for r in lines(root/(part+'.jsonl')):
            check(r['split']==part and r['fps']==30 and r['offset']>=0 and
                  re.fullmatch(r'shard_[0-9]+-train\.float32\.npy', r['file']), 'bad location')
            check(r['key'] not in keys and r['sha'] not in digests, 'duplicate input')
            keys.add(r['key'])
            digests.add(r['sha'])
            seq = tuple(r['tokens'])
            check(seq and all(normalize(g)==(g,'') for g in seq), 'normalization')
            gap = r['frames'] - required(seq)
            check(gap >= 0, 'CTC length')
            slack = gap if slack is None else min(slack,gap)
            if part=='train':
                ids = r['target_ids']
                check(ids == [table[w] for w in seq] and tuple(vocab[i-1] for i in ids)==seq, 'round trip')
                check(0 < r['weight'] and math.isfinite(r['weight']), 'sampler')
                seen.update(seq)
            else:
                check('target_ids' not in r and 'weight' not in r, 'validation must be open text')
            r['tokens'] = seq
            rows.append(r)
        check(len(rows)==m[part], 'coverage')
        sets.append(rows)
    train,val = sets
    for field in ('sid','component','tokens'):
        check(not {r[field] for r in train}.intersection(r[field] for r in val), 'overlap '+field)
    check(seen == set(vocab), 'train vocabulary')
    stats = dict(train=len(train), validation=len(val), glosses=len(vocab), classes=len(vocab)+1,
                 blank=0, train_tokens=sum(len(r['tokens']) for r in train),
                 validation_tokens=sum(len(r['tokens']) for r in val), min_ctc_slack=slack,
                 oov=sum(t not in seen for r in val for t in r['tokens']),
                 oov_clips=sum(any(t not in seen for t in r['tokens']) for r in val),
                 index=manifest_sha, test_used=False, target='direct_gloss')
    stats['fingerprint'] = identity(stats)
    return train, val, vocab, stats


def build():
    guard()
    check(not OUT.exists(), 'use a fresh destination, existing release retained')
    with tempfile.TemporaryDirectory(dir=OUT.parent) as prefix:
        dest=Path(prefix)/'release'
        dest.mkdir()
        stats=generate(dest)
        root=dest/'development'
        h=sha(root/'DIRECT_MANIFEST.json')
        train,val,vocab,summary=prepare(root,manifest_sha=h)
        for k in ['oov','train_tokens','validation_tokens']:
            check(stats[k]==summary[k], k)
        check(stats['new_oov_clips']==summary['oov_clips'], 'OOV clips')
        dump(dest/'audit'/'qc.json',summary)
        source_lock()
        archive=dest/(NAME+'_PRIVATE.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for name in (*FILES,'DIRECT_MANIFEST.json'):
                z.write(root/name,name)
        with zipfile.ZipFile(archive) as z:
            check(z.testzip() is None and set(z.namelist())==set(FILES)|{'DIRECT_MANIFEST.json'},'archive')
        (dest/'SHA256.txt').write_text(f'{h}  DIRECT_MANIFEST.json\n{sha(archive)}  {archive.name}\n',encoding='utf8')
        dest.rename(OUT)
        print(stats,summary,h)


def verify_raw(shards):
    """Verify only the retained contiguous sample slices, using one read-only map at a time."""
    root=OUT/'development'
    train,val,_,_=prepare(root,manifest_sha=(OUT/'SHA256.txt').read_text().split()[0])
    rows=sorted(train+val,key=lambda r:(r['file'],r['offset']))
    total=0
    for i,r in enumerate(rows):
        if i%100==0:
            guard()
        x=load_raw(r,shards)
        check(np.isfinite(x).all(),'nonfinite tensor')
        total+=len(x)
        if (i+1)%5000==0:print('Verified',i+1,flush=True)
    report=dict(clips=len(rows),frames=total,raw137_sha256_shape_finite=True,
                manifest=sha(root/'DIRECT_MANIFEST.json'))
    dump(OUT/'audit'/'raw_qc.json', report)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify-raw',type=Path)
    args=p.parse_args()
    if args.verify_raw:
        verify_raw(args.verify_raw)
    else:
        build()
