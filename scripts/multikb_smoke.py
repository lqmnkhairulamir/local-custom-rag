"""Cross-library retrieval acceptance: complementary and conflicting facts across libraries.

Proves that one question can cite several libraries at once, that the selection is respected, and
that conflicts are surfaced. Uses the real embedding and chat servers with D3-Mini reranking off,
in a private copy of the app (see _private_app.py).

    docker compose run --rm -T -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/multikb_smoke.py
"""
import json

from _private_app import ask, create_library, private_app, upload, wait_ready

LIBRARIES = {
    'Opening hours': '# Atlas Reading Room\n\nThe Atlas Reading Room opens at 9:00 AM on weekdays.',
    'Closing hours': '# Atlas Reading Room\n\nThe Atlas Reading Room closes at 6:00 PM on weekdays.',
    'Sunday closure': '# Atlas Reading Room\n\nThe Atlas Reading Room is closed on Sundays.',
    'Conflicting notice': '# Atlas Reading Room\n\nA notice states the Atlas Reading Room opens at 8:00 AM on weekdays.',
}


def main():
    results = {}
    with private_app('multikb') as (client, _app, _cfg):
        libraries, sources = {}, {}
        for name, document in LIBRARIES.items():
            libraries[name] = create_library(client, name)
            sources[name] = upload(client, libraries[name], name.lower().replace(' ', '-') + '.md', document.encode())
            wait_ready(client, sources[name])
        names = {source_id: name for name, source_id in sources.items()}

        def answer(question, selected):
            message = ask(client, question, [libraries[name] for name in selected], rerank=False)[2]
            # Every library holds one source, so the cited sources show which libraries were used.
            return {'question': question, 'answer': message['content'],
                    'libraries_cited': sorted({names[c['source_id']] for c in message['citations']})}

        hours = results['combined'] = answer(
            'What are the Atlas Reading Room weekday opening and closing hours?', LIBRARIES)
        assert len(hours['libraries_cited']) >= 2, ('Expected citations from multiple libraries', hours)
        assert '9' in hours['answer'] and ('6' in hours['answer'] or '18' in hours['answer']), hours

        sunday = results['sunday'] = answer('Is the Atlas Reading Room open on Sundays?', LIBRARIES)
        assert 'closed' in sunday['answer'].lower() and 'Sunday closure' in sunday['libraries_cited'], sunday

        conflict = results['conflict'] = answer('What time does the Atlas Reading Room open on weekdays?',
                                                ['Opening hours', 'Conflicting notice'])
        assert len(conflict['libraries_cited']) == 2, ('Conflict was not cross-checked', conflict)
        assert '9' in conflict['answer'] and '8' in conflict['answer'], ('Both values should appear', conflict)

        scoped = results['single_library'] = answer('What are the Atlas Reading Room weekday hours?',
                                                    ['Closing hours'])
        assert scoped['libraries_cited'] == ['Closing hours'], ('Selection ignored', scoped)
    print(json.dumps({'result': 'PASS', 'reranking': 'off', 'results': results}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
