"""Bounded immutable dataset history, separate from raw acquisition files."""
import hashlib
import json
import zlib


def snapshot(records, holdout):
    data = json.dumps(dict(records=records, holdout=sorted(holdout)), ensure_ascii=False,
                      sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest(), zlib.compress(data)


class DatasetHistory:
    def __init__(self, limit=50, max_bytes=64 * 1024 * 1024):
        if type(limit) is not int or limit < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('撤销记录容量无效')
        self.limit, self.max_bytes = limit, max_bytes
        self.clear()

    def clear(self):
        self.entries = []; self.position = 0

    @property
    def undo_label(self):
        return self.entries[self.position - 1]['label'] if self.position else ''

    @property
    def redo_label(self):
        return self.entries[self.position]['label'] if self.position < len(self.entries) else ''

    def record(self, before_records, before_holdout, records, holdout, label):
        before_hash, before = snapshot(before_records, before_holdout)
        after_hash, after = snapshot(records, holdout)
        if before_hash == after_hash: return True
        # External replacement must not leave undo commands pointing at another dataset.
        expected = (self.entries[self.position - 1]['after_hash'] if self.position else
                    self.entries[0]['before_hash'] if self.entries else before_hash)
        if expected != before_hash: self.clear()
        self.entries = self.entries[:self.position]
        if len(before) + len(after) > self.max_bytes:
            self.clear(); return False
        self.entries.append(dict(label=label, before=before, after=after,
                                 before_hash=before_hash, after_hash=after_hash))
        while (len(self.entries) > self.limit or
               sum(len(item['before']) + len(item['after']) for item in self.entries) > self.max_bytes):
            self.entries.pop(0)
        self.position = len(self.entries)
        return True

    def restore(self, records, holdout, *, redo=False):
        if not (self.redo_label if redo else self.undo_label): return None
        entry = self.entries[self.position if redo else self.position - 1]
        expected = entry['before_hash'] if redo else entry['after_hash']
        actual, _ = snapshot(records, holdout)
        if actual != expected:
            self.clear()
            raise ValueError('数据集已由其他操作改变，旧撤销记录已清除。')
        value = json.loads(zlib.decompress(entry['after' if redo else 'before']))
        self.position += 1 if redo else -1
        return value['records'], set(value['holdout'])
