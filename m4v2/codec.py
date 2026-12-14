"""Convert CTC-collapsed training unit IDs to complete glosses only."""
INVALID = '<INVALID_BPE>'


class GlossStream:
    def __init__(self, vocab):
        self.vocab = vocab
        self.pending = None
        self.closed = False

    def _flush(self, out):
        if self.pending is None:
            return
        text = self.pending.replace('␠', ' ')
        valid = text.startswith('▁') and text[1:] and text[1:] == ' '.join(text[1:].split())
        out.append(text[1:] if valid else INVALID)
        self.pending = None

    def push(self, ids, final=False):
        if self.closed:
            raise ValueError('stream closed')
        out = []
        for i in ids:
            if not 1 <= i <= len(self.vocab):
                raise ValueError('collapsed BPE id out of range')
            piece = self.vocab[i-1]
            if piece.startswith('▁'):
                self._flush(out)
            self.pending = (self.pending or '') + piece
        if final:
            self._flush(out)
            self.closed = True
        return out


def decode(ids, vocab):
    return GlossStream(vocab).push(ids, True)
