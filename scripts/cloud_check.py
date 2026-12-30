"""Read-only check of the live model servers and the vector table.

Makes one embedding request and one D3-Mini scoring request with synthetic text, then compares the
embedding size with the live PGVector table. Writes nothing and prints no credentials. The name
dates from when these services were in the cloud; everything it contacts is now local.

    docker compose exec -T chatbot python - < scripts/cloud_check.py
"""
import asyncio
import json
import sys

import psycopg
from langchain_core.documents import Document

from app.config import Config
from app.providers import Providers, _safe_table_name

QUERY = 'What time does the Atlas library open on weekdays?'
RELEVANT = 'The Atlas library opens at 9 AM on weekdays.'
UNRELATED = 'Mercury is a metal that is liquid at room temperature.'


def table_report(cfg):
    if not cfg.pgvector_dsn:
        return {'ok': False, 'detail': 'PGVECTOR_DSN is not configured.'}
    table = _safe_table_name(cfg.collection)
    try:
        with psycopg.connect(cfg.pgvector_dsn, connect_timeout=5) as connection:
            connection.read_only = True
            column = connection.execute(
                'SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a '
                'JOIN pg_class c ON a.attrelid = c.oid JOIN pg_namespace n ON c.relnamespace = n.oid '
                "WHERE n.nspname='public' AND c.relname=%s AND a.attname='embedding' AND NOT a.attisdropped",
                (table,)).fetchone()
            if not column:
                return {'ok': True, 'table': table, 'exists': False,
                        'detail': 'Created when the first source is indexed.'}
            rows = connection.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
            return {'ok': True, 'table': table, 'exists': True, 'column': column[0], 'rows': rows}
    except psycopg.Error as error:
        # The class name only: a driver message can repeat connection details.
        return {'ok': False, 'detail': f'Postgres check failed ({type(error).__name__}).'}


async def main():
    cfg = Config()
    providers = Providers(cfg)
    report = {'pgvector': table_report(cfg)}
    try:
        vector = (await providers.embed([QUERY]))[0]
        report['embeddings'] = {'ok': True, 'model': cfg.embedding_model, 'dimensions': len(vector)}
        column = report['pgvector'].get('column')
        if column and column != f'vector({len(vector)})':
            report['pgvector'].update(ok=False, detail='The table was built for a different embedding size.')
    except Exception as error:
        report['embeddings'] = {'ok': False, 'detail': type(error).__name__}
    if cfg.llama_decision_url:
        documents = [(Document(page_content=text, metadata={}), .9) for text in (RELEVANT, UNRELATED)]
        # Remove the floor so both scores are visible, then compare them with it.
        floor, cfg.jev_thresholds['relevance_min'] = cfg.jev_thresholds['relevance_min'], 0.0
        try:
            scores = {d.page_content: score for d, _cosine, score in await providers.rerank(QUERY, documents)}
            relevant, unrelated = scores[RELEVANT], scores[UNRELATED]
            report['d3_mini'] = {'ok': relevant >= floor > unrelated, 'model': cfg.decision_model,
                                 'relevance_min': floor, 'relevant_passage': round(relevant, 4),
                                 'unrelated_passage': round(unrelated, 4)}
        except Exception as error:
            report['d3_mini'] = {'ok': False, 'detail': str(error)[:200]}
    else:
        report['d3_mini'] = {'ok': False, 'detail': 'LLAMA_DECISION_URL is not configured.'}
    passed = all(part['ok'] for part in report.values())
    print(json.dumps({'result': 'PASS' if passed else 'FAIL', **report}, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
