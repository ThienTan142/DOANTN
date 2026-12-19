"""Normalize terminal marks per gloss, retaining all lexical boundaries and internal spaces."""
from collections import Counter
import json
from pathlib import Path
from scripts.direct25_package import SOURCE_ROOT
import re
import tempfile

from scripts import gloss_compact as prior
from scripts.gloss_loader import prepare_suffix
from scripts.gloss_resplit import DEV, ROLES, lines, check, guard, dump, sha, write_csv

DEST = (SOURCE_ROOT / 'DOANTN_GLOSS_SUFFIX_80_10_10')
NAME = 'DIRECT_SUFFIX_801010_R1'
PREVIOUS = 'dc0196791cbbbf1ff9c655ac7d0924ca273a73a9c023806b85d3469b76d43856'
ARCHIVE = 'SUFFIX_TRAIN_VAL_INDEX_PRIVATE.zip'
TAIL = re.compile(r'(?:[.,?!;:…]\s*)+\Z')


def clean(g):
    check('|' not in g, 'expected one gloss')
    out = TAIL.sub('', g.strip()).rstrip()
    check(out, 'punctuation-only label')
    return out


def transform(raw):
    # Preserve the established Unicode, casing and detached final stop handling.
    return tuple(clean(t) for t in prior.transform(raw))


def rows(part):
    check(part in ROLES, 'unexpected split')
    folder = 'sealed' if part == 'test' else 'development'
    return lines(prior.DEST / folder / (part + '.jsonl'))


def verify_previous():
    dev = prior.DEST/'development'
    sealed = prior.DEST/'sealed'
    check(sha(dev/'DIRECT_MANIFEST.json') == PREVIOUS, 'old dev digest')
    m = json.loads((dev/'DIRECT_MANIFEST.json').read_bytes())
    for name,digest in m['files'].items():
        check(sha(dev/name) == digest, 'previous references')
    check(sha(sealed/'HOLDOUT_MANIFEST.json')=='147554faaeb57d1fdcd072fbae061930426ae370f0fcada4a66bf19479fc82ed',
          'old holdout digest')
    check(sha(sealed/'test.jsonl')==json.loads((sealed/'HOLDOUT_MANIFEST.json').read_bytes())['index'],
          'previous holdout index')


def compare(paths):
    result=[]
    for label,root in paths:
        counts=Counter(g for row in lines(root/'train.jsonl') for g in row['tokens'])
        misses=Counter()
        clips=affected=total=0
        for row in lines(root/'validation.jsonl'):
            unknown=[g for g in row['tokens'] if g not in counts]
            misses.update(unknown)
            clips+=1
            affected+=bool(unknown)
            total+=len(row['tokens'])
        check((clips,total)==(2723,14223),'validation coverage')
        result.append(dict(policy=label,vocabulary=len(counts),rare_1_4=sum(n<5 for n in counts.values()),
                           tokens=total,oov=sum(misses.values()),oov_types=len(misses),oov_clips=affected,
                           oov_percent=100*sum(misses.values())/total))
    return result,misses


def build():
    guard()
    check(not DEST.exists(),'existing release retained')
    verify_previous()
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        stage=Path(tmp)/'release'
        stage.mkdir()
        prior.write_overlay(stage,transform=transform,version=NAME,loader=prepare_suffix,
                            source_rows=rows,archive_name=ARCHIVE,compared_to=PREVIOUS)
        for role in ROLES:
            folder='sealed' if role=='test' else 'development'
            for a,b,c in zip(prior.source_rows(role),rows(role),lines(stage/folder/(role+'.jsonl')),strict=True):
                check(a['key']==b['key']==c['key'] and len(a['tokens'])==len(b['tokens'])==len(c['tokens']),'alignment')
                check([clean(t) for t in b['tokens']]==c['tokens'],'unexpected label change')
        table,misses=compare([('direct',DEV),('end',prior.DEST/'development'),('suffix',stage/'development')])
        checks=json.loads((stage/'CHECKS.json').read_bytes())
        check(table[-1]['oov']==checks['stats']['validation']['new_oov'],'independent count')
        dump(stage/'OOV.json',table)
        write_csv(stage/'OOV.csv',list(table[0]),[list(row.values()) for row in table])
        write_csv(stage/'audit_private'/'remaining_oov.csv',['Gloss','Lượt validation'],misses.most_common())
        print(table)
        stage.rename(DEST)


if __name__=='__main__':
    build()
