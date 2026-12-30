import re

_GROUP = re.compile(r'\[([^\[\]]{0,200})\]')
_ID = re.compile(r'S\d+')
# A bracket is treated as a citation group only when it contains nothing but ids and separators,
# so ordinary bracketed text and markdown links are passed through untouched.
_CITATION_GROUP = re.compile(r'\s*S\d+(?:\s*(?:,|;|/|and|&|\s)\s*S\d+)*\s*', re.I)


class CitationStream:
    """Hold split bracket markers until they can be validated against prompt IDs.

    Models often group markers ([S1, S2]) instead of repeating [S1][S2]. Groups are
    normalised, every id inside is validated, and a group containing any unknown id is
    replaced entirely so an invented citation can never reach the reader.
    """

    def __init__(self, valid):
        self.valid = set(valid)
        self.pending = ''

    def _sanitize(self, match):
        inner = match.group(1)
        ids = _ID.findall(inner)
        if not ids or not _CITATION_GROUP.fullmatch(inner):
            return match.group(0)
        if all(value in self.valid for value in ids):
            return '[' + ', '.join(dict.fromkeys(ids)) + ']'
        return '[unverified citation]'

    def feed(self, token, final=False):
        self.pending += token
        emit = self.pending
        keep = ''
        if not final:
            start = emit.rfind('[')
            if start >= 0 and ']' not in emit[start:] and len(emit) - start <= 200:
                emit, keep = emit[:start], emit[start:]
        self.pending = keep
        return _GROUP.sub(self._sanitize, emit)

    @staticmethod
    def used(text):
        """Ids actually cited in bracket groups, ignoring stray id-like source text."""
        return set(_ID.findall(' '.join(_GROUP.findall(text))))
