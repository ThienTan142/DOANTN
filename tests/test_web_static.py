"""Static wiring checks only; these do not replace real-browser visual QA."""
from html.parser import HTMLParser
from pathlib import Path
import re

STATIC=Path(__file__).resolve().parents[1]/'app/static'


class Document(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.references=[];self.assets=[];self.stack=[];self.ancestors={}

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:
            self.ids.append(a['id']);self.ancestors[a['id']]=[value for _,value in self.stack if value]
        if tag=='label' and 'for' in a:self.references.append(a['for'])
        if tag=='use':self.references.append(a['href'][1:])
        if tag=='script':self.assets.append(a.get('src'))
        if tag=='link' and a.get('rel')=='stylesheet':self.assets.append(a['href'])
        if tag not in {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}:
            self.stack.append((tag,a.get('id')))

    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag:
                del self.stack[i:];break


def test_frontend_ids_labels_symbols_and_local_assets_are_connected():
    page=Document();page.feed((STATIC/'index.html').read_text(encoding='utf-8'))
    assert len(page.ids)==len(set(page.ids))
    script=(STATIC/'app.js').read_text(encoding='utf-8')
    references=re.findall(r"\$\('([^']+)'\)",script)+page.references
    assert set(references)<=set(page.ids)
    assert all(asset and asset.startswith('/static/') and (STATIC/asset.rsplit('/',1)[-1]).is_file() for asset in page.assets)
    assert 'innerHTML' not in script and 'eval(' not in script


def test_speech_controls_are_accessible_without_a_prediction_or_model():
    page=Document();page.feed((STATIC/'index.html').read_text(encoding='utf-8'))
    for identifier in ['speechText','speechVoice','speechRate','speechRead','speechPause','speechStop','speechStatus']:
        assert identifier in page.ids
        assert 'speechPanel' in page.ancestors[identifier]
        assert 'result' not in page.ancestors[identifier]
    assert {'speechText','speechVoice','speechRate'}<=set(page.references)


def test_sentence_conversion_is_available_without_recognition_and_has_review_status():
    page=Document();page.feed((STATIC/'index.html').read_text(encoding='utf-8'))
    for identifier in ['sentenceGloss','sentenceConvert','sentenceUse','sentenceText','sentenceOriginal','sentenceStatus']:
        assert identifier in page.ids
        assert 'speechPanel' in page.ancestors[identifier]
        assert 'result' not in page.ancestors[identifier]
    assert 'sentenceGloss' in page.references
    assert (STATIC/'sentence.mjs').is_file()
