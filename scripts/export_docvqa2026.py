#!/usr/bin/env python3
"""Export official DocVQA-2026 parquet with labels outside the public inputs.

The public pass reads only document and question columns. The isolated target
pass is separate; inference must be given public/ alone, never the source
parquet or private/. Original PNG bytes and document page order are preserved.
"""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = 'a0df5dc6d1d7b464f958c5d41977804959094a24'
SOURCE = 'VLR-CVC/DocVQA-2026'
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump_line(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n')


def public_rows(doc, save_page):
    """Convert a label-free document to per-question input rows."""
    doc_id, category = doc['doc_id'], doc['doc_category']
    pages = doc['document']
    if not doc_id or not category or not pages:
        raise ValueError('document id, category and at least one page are required')
    paths = [save_page(page) for page in pages]
    questions = doc['questions']
    ids, texts = questions['question_id'], questions['question']
    if not ids or len(ids) != len(texts) or any(not x for x in ids + texts):
        raise ValueError(f'invalid questions for {doc_id}')
    return [{'id': qid, 'dataset': 'docvqa2026', 'question': question,
             'image_paths': paths, 'choices': [], 'doc_id': doc_id,
             'doc_category': category, 'page_count': len(paths)}
            for qid, question in zip(ids, texts)]


def target_rows(doc):
    answers = doc['answers']
    ids, values = answers['question_id'], answers['answer']
    if not ids or len(ids) != len(values) or any(not x for x in ids) or any(x is None for x in values):
        raise ValueError(f'invalid answers for {doc["doc_id"]}')
    return [{'id': qid, 'answers': [answer]} for qid, answer in zip(ids, values)]


def export(parquet_path, output_dir, expected_sha):
    import pyarrow.parquet as pq

    actual_sha = sha256_file(parquet_path)
    if actual_sha != expected_sha:
        raise ValueError(f'source SHA-256 mismatch: {actual_sha}')
    output_dir.mkdir(parents=True, exist_ok=False)
    public, private = output_dir / 'public', output_dir / 'private'
    images = public / 'images'
    images.mkdir(parents=True)
    private.mkdir(mode=0o700)
    source = pq.ParquetFile(parquet_path)
    ids, doc_ids, page_hashes = set(), set(), set()
    document_questions = {}
    counts = {'documents': 0, 'questions': 0, 'pages': 0}

    def save_page(value):
        data = value.get('bytes') if isinstance(value, dict) else None
        if not data or not data.startswith(PNG_MAGIC):
            raise ValueError('expected embedded PNG bytes; refusing to alter or drop page')
        digest = hashlib.sha256(data).hexdigest()
        path = images / f'{digest}.png'
        if not path.exists():
            path.write_bytes(data)
        page_hashes.add(digest)
        return f'images/{digest}.png'

    with (public / 'inference.jsonl').open('w', encoding='utf-8') as f:
        for batch in source.iter_batches(batch_size=1, columns=['doc_id', 'doc_category', 'document', 'questions']):
            doc = batch.to_pylist()[0]
            if doc['doc_id'] in doc_ids:
                raise ValueError('duplicate document id')
            doc_ids.add(doc['doc_id'])
            rows = public_rows(doc, save_page)
            document_questions[doc['doc_id']] = {row['id'] for row in rows}
            for row in rows:
                if row['id'] in ids:
                    raise ValueError('duplicate question id')
                ids.add(row['id'])
                dump_line(f, row)
            counts['documents'] += 1
            counts['questions'] += len(rows)
            counts['pages'] += len(doc['document'])

    seen_targets = set()
    with (private / 'targets.jsonl').open('w', encoding='utf-8') as f:
        for batch in source.iter_batches(batch_size=1, columns=['doc_id', 'answers']):
            doc = batch.to_pylist()[0]
            target_batch = target_rows(doc)
            if {row['id'] for row in target_batch} != document_questions.get(doc['doc_id']):
                raise ValueError('target question IDs do not match their document')
            for row in target_batch:
                if row['id'] in seen_targets or row['id'] not in ids:
                    raise ValueError('duplicate or unknown target question id')
                seen_targets.add(row['id'])
                dump_line(f, row)
    if seen_targets != ids:
        raise ValueError('target IDs do not match input IDs')
    manifest = {'source': SOURCE, 'revision': REVISION, 'split': 'val',
                'source_sha256': actual_sha, **counts, 'unique_pngs': len(page_hashes),
                'inference_sha256': sha256_file(public / 'inference.jsonl'),
                'targets_sha256': sha256_file(private / 'targets.jsonl'),
                'png_sha256_list_sha256': hashlib.sha256(('\n'.join(sorted(page_hashes)) + '\n').encode()).hexdigest()}
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parquet', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True, help='must not already exist')
    p.add_argument('--expected-sha256', required=True)
    args = p.parse_args()
    print(json.dumps(export(args.parquet, args.output_dir, args.expected_sha256), indent=2))


if __name__ == '__main__':
    main()
