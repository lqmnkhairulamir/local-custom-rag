"""Full-stack acceptance with D3-Mini reranking on: ingest, answer in two languages, refuse, delete.

Uses the real embedding, chat and D3-Mini servers and the real Postgres, in a private copy of the
app with its own table (see _private_app.py). Synthetic content only. Proves that deleting a source
physically removes its vectors. The name dates from when these services were in the cloud.

    docker compose run --rm -T -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/cloud_live_smoke.py
"""
import json
import time

import psycopg

from _private_app import ask, create_library, private_app, upload, wait_ready
from app.providers import _safe_table_name

DOCUMENT = """# Waktu Operasi Perpustakaan Atlas

The Atlas Reading Room opens at 9:00 AM on weekdays and closes at 6:00 PM.

Bilik Bacaan Atlas dibuka pada pukul 9:00 pagi pada hari bekerja dan ditutup pada pukul 6:00 petang.

The Atlas Reading Room is closed on Sundays and on Malaysian public holidays.

Bilik Bacaan Atlas ditutup pada hari Ahad dan pada cuti umum Malaysia.
"""


def vector_count(cfg, source_id):
    with psycopg.connect(cfg.pgvector_dsn) as connection:
        return connection.execute(f'SELECT count(*) FROM "{_safe_table_name(cfg.collection)}" '
                                  "WHERE metadata->>'source_id' = %s", (source_id,)).fetchone()[0]


def main():
    with private_app('cloud_live') as (client, _app, cfg):
        assert cfg.pgvector_dsn and cfg.llama_decision_url, 'PGVECTOR_DSN and LLAMA_DECISION_URL are required'
        report = {'decision_model': cfg.decision_model}
        kb = create_library(client, 'Live acceptance')
        source_id = upload(client, kb, 'atlas-operating-hours.md', DOCUMENT.encode())
        source = wait_ready(client, source_id)
        report['ingested'] = {'chunks': source['chunk_count'], 'vectors': vector_count(cfg, source_id)}
        assert report['ingested']['vectors'] == source['chunk_count'] > 0, report

        def answer(question):
            message = ask(client, question, [kb], rerank=True)[2]
            return {'question': question, 'answer': message['content'],
                    'citations': [c['id'] for c in message['citations']]}

        english = answer('What time does the Atlas Reading Room open on weekdays?')
        malay = answer('Bilakah Bilik Bacaan Atlas dibuka pada hari bekerja?')
        unsupported = answer('What is the boiling point of mercury in Kelvin?')
        report['answers'] = [english, malay, unsupported]
        assert '9' in english['answer'] and english['citations'], english
        assert '9' in malay['answer'] and malay['citations'], malay
        # D3-Mini drops every passage, so the app abstains without asking the chat model.
        assert not unsupported['citations'], unsupported
        assert 'not have sufficient' in unsupported['answer'].lower(), unsupported

        assert client.delete('/api/sources/' + source_id).status_code == 200
        assert client.get(f'/api/sources/{source_id}/preview').status_code == 404
        deadline = time.monotonic() + 120
        while vector_count(cfg, source_id) and time.monotonic() < deadline:
            time.sleep(1)
        report['vectors_after_delete'] = vector_count(cfg, source_id)
        assert report['vectors_after_delete'] == 0, report
    print(json.dumps({'result': 'PASS', **report}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
