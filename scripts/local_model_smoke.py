"""Embedding, PGVector and chat interoperability, without the HTTP app or D3-Mini.

Calls the real embedding and chat servers through the app's own provider code and stores two
synthetic passages in a temporary Postgres table that is dropped afterwards.

    docker compose run --rm -T -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/local_model_smoke.py
"""
import asyncio
import json

from langchain_core.messages import HumanMessage, SystemMessage

from _private_app import private_config
from app.providers import Providers

PASSAGES = ['The Atlas test library opens at 9:00 AM on weekdays.',
            'Perpustakaan ujian Atlas ditutup pada hari Ahad.']
# (question, marker of the passage that answers it)
QUESTIONS = [('What time does the Atlas test library open on weekdays?', 'S1'),
             ('Adakah perpustakaan ujian Atlas dibuka pada hari Ahad?', 'S2')]


async def check(cfg):
    providers = Providers(cfg)
    vectors = await providers.embed(PASSAGES)
    # Dimensions are measured from the configured model rather than hardcoded.
    assert len(vectors) == 2 and len(vectors[0]) == len(vectors[1]) > 0
    await providers.upsert([
        {'id': f'passage-{index}', 'vector': vector,
         'payload': {'page_content': text, 'metadata': {'source_id': 'smoke', 'revision': 1, 'user_id': 'smoke',
                                                        'marker': f'S{index}'}}}
        for index, (text, vector) in enumerate(zip(PASSAGES, vectors), 1)])
    active = [{'id': 'smoke', 'active_revision': 1}]
    assert await providers.retrieve(PASSAGES[0], active, 2, 'someone-else') == [], 'Another user could read vectors'
    answers = []
    for question, expected in QUESTIONS:
        hits = await providers.retrieve(question, active, 2, 'smoke')
        assert len(hits) == 2 and hits[0][0].metadata['marker'] == expected, ('Wrong passage ranked first', hits)
        evidence = '\n'.join(f'[{document.metadata["marker"]}] {document.page_content}' for document, _score in hits)
        async with providers.scheduler.slot(chat=True):
            result = await providers.chat.ainvoke([
                SystemMessage(content='Answer in the language of the question using ONLY the supplied test evidence. '
                                      'Cite [S1] or [S2]. Do not add outside facts.'),
                HumanMessage(content=f'Question: {question}\nEvidence:\n{evidence}')])
        assert f'[{expected}]' in str(result.content), ('Missing evidence citation', result.content)
        answers.append({'question': question, 'top_cosine': round(hits[0][1], 3), 'answer': str(result.content)})
    await providers.delete_points('smoke')
    assert await providers.retrieve(PASSAGES[0], active, 2, 'smoke') == [], 'Deleted vectors were still found'
    return {'result': 'PASS', 'embedding_model': cfg.embedding_model, 'embedding_dimensions': len(vectors[0]),
            'chat_model': cfg.chat_model, 'answers': answers}


def main():
    with private_config('local_model') as cfg:
        report = asyncio.run(check(cfg))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
