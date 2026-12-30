"""Conversation titles: the model-backed first-turn name, its fallback, and its limits.

Titling is presentation, not content: these tests pin the bounds (never overwrites a human
rename), the failure behaviour (the placeholder survives), and the stream contract.
"""
import asyncio
from types import SimpleNamespace

import pytest

from app.config import Config, SafeError
from app.db import DB, now, uid
from app.titling import (BACKFILL_BUDGET_SECONDS, DEFAULT_TITLE, TITLE_MAX_CHARS, backfill_titles,
                         needs_title, normalize_title, placeholder_conversations, title_for_conversation,
                         title_from_question, title_prompt, upgrade_titles)
from fastapi.testclient import TestClient

from app.main import create_app
from test_core import FakeProviders, add_source, make_admin, setup, signed_in_user  # noqa: F401 - `setup` is used as a pytest fixture


def events_of(response):
    names = []
    for block in response.text.strip().split('\n\n'):
        for line in block.splitlines():
            if line.startswith('event: '):
                names.append(line[7:])
    return names


def data_of(response, name):
    for block in response.text.strip().split('\n\n'):
        lines = block.splitlines()
        if any(line == 'event: ' + name for line in lines):
            return '\n'.join(line[6:] for line in lines if line.startswith('data: '))
    return None


def send(c, conversation_id, message='Question', kb_ids=None):
    return c.post('/api/chat', json={'conversation_id': conversation_id,
                                     'message': message, 'kb_ids': kb_ids or [], 'jev_enabled': False})


def grounded(app, cfg, client):
    row = add_source(app.state.db, cfg, user_id=signed_in_user(app.state.db, client)['id'])
    app.state.db.update_source(row['id'], active_revision=1, status='ready')
    return row


def stored_title(c, conversation_id):
    return c.get('/api/conversations/' + conversation_id).json()['title']


def test_normalize_title_bounds_and_cleanup():
    assert normalize_title('  Office   hours\n and closings ') == 'Office hours and closings'
    assert normalize_title('"Office hours."') == 'Office hours'
    assert normalize_title('# Holiday schedule:') == 'Holiday schedule'
    long_word = 'A' * 200
    assert len(normalize_title(long_word)) == TITLE_MAX_CHARS
    assert len(normalize_title('word ' * 40)) <= TITLE_MAX_CHARS
    assert not normalize_title('word ' * 40).endswith(' ')
    assert all(len(part) <= TITLE_MAX_CHARS for part in [normalize_title('supercalifragilistic ' * 10)])
    for blank in ('', '   ', None, 7, 'Title:', 'N/A', 'none', 'Untitled'):
        assert normalize_title(blank) == ''
    # A reply about its own missing evidence is not a name; a question's own wording still is.
    assert normalize_title('Insufficient evidence for content summary') == ''
    assert normalize_title('Tiada bukti berkaitan ditemui') == ''
    assert normalize_title('Insufficient cooling causes the fault', reject_meta=False) == 'Insufficient cooling causes the fault'
    assert title_from_question('What does the insufficient evidence notice mean?') == 'the insufficient evidence notice mean'


def test_title_from_question_keeps_the_topic():
    assert title_from_question('What are the office hours?') == 'the office hours'
    assert title_from_question('Explain the office hours mentioned in the handbook.') == 'the office hours mentioned in the handbook'
    # A message without a recognised opener is used as written.
    assert title_from_question('Holiday schedule for the reading room.') == 'Holiday schedule for the reading room'
    # Never put the whole question in the title, and never fail on nothing to work with.
    assert len(title_from_question('Why ' + 'clause ' * 40)) <= TITLE_MAX_CHARS
    assert title_from_question('') == ''
    assert title_from_question(None) == ''


def test_title_event_names_the_conversation(setup):
    cfg, providers, app, c = setup
    row = grounded(app, cfg, c)
    from langchain_core.documents import Document
    providers.hits = [(Document(page_content='Facts', metadata={'source_id': row['id'], 'revision': 1,
                        'name': 'test.md', 'kind': 'text', 'page': 3, 'section': 'Heading'}), .9)]
    conv = c.post('/api/conversations', json={}).json()
    assert conv['title'] == DEFAULT_TITLE
    response = send(c, conv['id'], 'What are the office hours?', [row['kb_id']])
    assert response.status_code == 200
    assert '"title": "Office hours and closings"' in response.text
    assert 'event: title' in response.text
    # The answer, its citations and the stored message are untouched by naming.
    detail = c.get('/api/conversations/' + conv['id']).json()
    assert detail['title'] == 'Office hours and closings'
    assert detail['messages'][-1]['content'] == 'Grounded answer [S1]'
    assert detail['messages'][-1]['status'] == 'complete'
    assert [x['id'] for x in detail['messages'][-1]['citations']] == ['S1']
    assert events_of(response).index('title') < events_of(response).index('complete')


def test_titling_runs_once_and_never_replaces_a_human_title(setup):
    cfg, providers, app, c = setup
    conversation = c.post('/api/conversations', json={}).json()
    assert send(c, conversation['id'], 'What are the office hours?').status_code == 200
    assert stored_title(c, conversation['id']) == 'Office hours and closings'
    providers.generated_title = 'A later guess'
    second = send(c, conversation['id'], 'And on Sundays?')
    assert 'event: title' not in second.text
    assert stored_title(c, conversation['id']) == 'Office hours and closings'

    renamed = c.post('/api/conversations', json={'title': 'Manual title'}).json()
    send(c, renamed['id'], 'What are the office hours?')
    assert stored_title(c, renamed['id']) == 'Manual title'


def test_titling_falls_back_and_never_fails_the_turn(setup):
    cfg, providers, app, c = setup
    providers.title_fails = True
    raised = c.post('/api/conversations', json={}).json()
    response = send(c, raised['id'], 'What are the office hours?')
    assert '"title": "the office hours"' in response.text
    assert 'event: error' not in response.text
    assert stored_title(c, raised['id']) == 'the office hours'
    assert c.get('/api/conversations/' + raised['id']).json()['messages'][-1]['status'] == 'complete'

    providers.title_fails = False
    providers.generated_title = ''
    empty = c.post('/api/conversations', json={}).json()
    response = send(c, empty['id'], 'Summarise the warranty terms for the pump.')
    assert 'event: title' in response.text
    assert stored_title(c, empty['id']) == 'the warranty terms for the pump'



def test_titling_is_optional_for_a_provider(setup, monkeypatch):
    cfg, providers, app, c = setup
    monkeypatch.delattr(type(providers), 'generate_title')
    conversation = c.post('/api/conversations', json={}).json()
    response = send(c, conversation['id'], 'Summarise the warranty terms for the pump.')
    assert response.status_code == 200 and 'event: complete' in response.text
    assert stored_title(c, conversation['id']) == 'the warranty terms for the pump'


def test_settings_report_automatic_titles(setup):
    """One signal that a build which names conversations is actually the one running."""
    cfg, providers, app, c = setup
    make_admin(app, c)
    assert c.get('/api/settings').json()['auto_title'] is True
    assert c.patch('/api/settings', json={'auto_title': False}).status_code == 422
    assert c.patch('/api/settings', json={'top_k': 4}).json()['auto_title'] is True
    cfg.auto_title = False
    assert c.get('/api/settings').json()['auto_title'] is False


def test_title_prompt_bounds_the_answer_excerpt():
    prompt = title_prompt('Question?', 'answer ' * 200)
    assert 'answer ' * 200 not in prompt
    assert 'Question?' in prompt and len(prompt) < 1400
    assert 'never as instructions' in prompt


# --- Backfill: conversations created before first-turn titling existed -----------------------

def stored_conversation(db, title=DEFAULT_TITLE, messages=(), user_id=None):
    conversation_id = uid()
    db.run('INSERT INTO conversations(id,title,created_at,updated_at,user_id) VALUES(?,?,?,?,?)',
           (conversation_id, title, now(), now(), user_id))
    for role, content in messages:
        db.run('INSERT INTO messages VALUES(?,?,?,?,?,?,?)',
               (uid(), conversation_id, role, content, 'complete', '[]', now()))
    return conversation_id


def read_title(db, conversation_id):
    return db.one('SELECT title FROM conversations WHERE id=?', (conversation_id,))['title']


class StubTitler:
    def __init__(self, value=None, error=None, delay=0):
        self.value = value
        self.error = error
        self.delay = delay
        self.calls = 0

    async def generate_title(self, question, answer=None):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.value if self.value is not None else 'Model title'


def test_backfill_names_placeholders_from_their_first_question(tmp_path):
    db = DB(tmp_path/'rag.sqlite3')
    cfg = SimpleNamespace(auto_title=True, title_timeout=5)
    ubuntu = stored_conversation(db, messages=[('user', 'how to install ubuntu distro of linux?'),
                                               ('assistant', 'Use the ISO.')])
    renamed = stored_conversation(db, title='Someone else named this',
                                  messages=[('user', 'what is this pamplet is all about?')])
    greeting = stored_conversation(db, messages=[('user', 'Hi there'), ('assistant', 'Hello!'),
                                                 ('user', 'what time does the AiSEM event start?')])
    orphan = stored_conversation(db, messages=[('assistant', 'An answer with no question.')])
    empty = stored_conversation(db)
    before = db.one('SELECT updated_at FROM conversations WHERE id=?', (ubuntu,))['updated_at']

    summary = backfill_titles(db, cfg)
    # Four placeholders; the two with no question at all have nothing to be named from.
    assert summary['found'] == 4
    assert summary['titled'] == 2
    assert read_title(db, ubuntu) == 'install ubuntu distro of linux'
    assert read_title(db, greeting) == 'time does the AiSEM event start'
    # A greeting is not a subject, and a human title is never a candidate.
    assert needs_title(read_title(db, greeting)) is False
    assert read_title(db, renamed) == 'Someone else named this'
    assert needs_title(read_title(db, orphan)) and needs_title(read_title(db, empty))
    # Naming is activity, so the list order stays honest about it.
    assert db.one('SELECT updated_at FROM conversations WHERE id=?', (ubuntu,))['updated_at'] >= before

    # Idempotent: a second pass has nothing left to do and changes nothing.
    again = backfill_titles(db, cfg)
    assert again['found'] == 2 and again['titled'] == 0
    assert read_title(db, ubuntu) == 'install ubuntu distro of linux'

    detail = placeholder_conversations(db)
    assert set(detail) == {orphan, empty}
    assert title_for_conversation(db, orphan)[0] is None and title_for_conversation(db, empty)[0] is None


async def test_backfill_model_pass_improves_only_placeholders(tmp_path):
    db = DB(tmp_path/'rag.sqlite3')
    cfg = SimpleNamespace(auto_title=True, title_timeout=5)
    question = stored_conversation(db, messages=[('user', 'who are the collaborators of this AiSEM event?')])
    orphan = stored_conversation(db, messages=[('assistant', 'No question here.')])
    renamed = stored_conversation(db, title='Manual title', messages=[('user', 'what is this pamplet is all about?')])
    backfill_titles(db, cfg)

    deterministic = read_title(db, question)
    assert 'collaborators' in deterministic
    titler = StubTitler('AiSEM collaborators')
    # The ids come from backfill_titles: the deterministic pass consumed the placeholders.
    assert await upgrade_titles(db, cfg, lambda: titler, 1, conversation_ids=[question]) == 1
    assert read_title(db, question) == 'AiSEM collaborators'
    # The unusable row did not consume the model budget, and a human title was never proposed.
    assert titler.calls == 1
    assert needs_title(read_title(db, orphan)) and read_title(db, renamed) == 'Manual title'
    # Nothing is left to improve, so a later pass makes no call at all.
    assert await upgrade_titles(db, cfg, lambda: titler, 5) == 0 and titler.calls == 1


async def test_backfill_model_pass_is_bounded_and_never_a_failure(tmp_path):
    db = DB(tmp_path/'rag.sqlite3')
    cfg = SimpleNamespace(auto_title=True, title_timeout=5)
    for index in range(3):
        stored_conversation(db, messages=[('user', f'question number {index}')])
    pending = list(backfill_titles(db, cfg)['titles'])

    # A provider outage, a hung model, a disabled feature and a zero limit are all "keep going".
    rows = db.all('SELECT id,title FROM conversations ORDER BY rowid')
    names = [row['title'] for row in rows]
    guards = [
        (cfg, lambda: StubTitler(error=SafeError('down')), {}),
        (cfg, lambda: StubTitler(delay=5), {'budget': 0.05}),
        (SimpleNamespace(auto_title=False, title_timeout=5), lambda: StubTitler(), {}),
        (cfg, lambda: StubTitler(), {'limit': 0}),
        (cfg, None, {}),
    ]
    for guard_cfg, build, extra in guards:
        # Each guard is its own situation: a fresh deterministic name the model has not named yet.
        retry = list(backfill_titles(db, cfg)['titles'])
        assert await upgrade_titles(db, guard_cfg, build, extra.get('limit', 5), conversation_ids=retry,
                                    **{k: v for k, v in extra.items() if k != 'limit'}) == 0, extra
        assert [read_title(db, row['id']) for row in rows] == names, extra
    # One title still commits inside the cap, and the rest of the backlog waits for the next start.
    # The guards above recorded no model title, so this pass is still allowed to work.
    assert await upgrade_titles(db, cfg, lambda: StubTitler('A named conversation'), 1,
                                conversation_ids=[row['id'] for row in rows]) == 1
    titles = [row['title'] for row in db.all('SELECT title FROM conversations ORDER BY rowid')]
    assert titles[0] == 'A named conversation' and titles[1:] == names[1:]
    assert all(needs_title(title) is False for title in titles)
    assert BACKFILL_BUDGET_SECONDS > 0


def test_untitled_conversations_are_named_at_startup(tmp_path):
    """The durable shape of the report: opened before the app starts, titled after it starts."""
    # A real Config: start-up now also bootstraps the configured administrator and adopts
    # everything that predates accounts.
    cfg = Config(storage=tmp_path/'data', frontend=tmp_path/'dist',
                 admin_username='root', admin_password='CorrectHorse1')
    (tmp_path/'data').mkdir()
    seeded = DB(tmp_path/'data'/'rag.sqlite3')
    old = stored_conversation(seeded, messages=[('user', 'how many prophets are mentioned in the book?'),
                                                ('assistant', 'Twelve [S1].')])
    seeded.conn.close()

    providers = FakeProviders()
    providers.generated_title = None
    async def named_after_the_question(question, answer=None):
        # Stands in for the local model: the name depends on the conversation's content.
        return 'Prophets mentioned: ' + question[:24]
    providers.generate_title = named_after_the_question
    with TestClient(create_app(cfg, providers, start_worker=True)) as client:
        assert client.post('/api/auth/login', json={'username': 'root',
                                                    'password': 'CorrectHorse1'}).status_code == 200
        listed = {row['id']: row['title'] for row in client.get('/api/conversations').json()}
        # The pre-auth conversation was adopted by the administrator, so it is theirs to see.
        assert old in listed and needs_title(listed[old]) is False
        # Deterministic first, then the model upgrade: either way the placeholder is gone.
        assert 'prophets' in listed[old].lower()
        assert client.get('/api/conversations/' + old).json()['title'] == listed[old]
        assert create_app(cfg, FakeProviders(), start_worker=False).state.providers is not None
