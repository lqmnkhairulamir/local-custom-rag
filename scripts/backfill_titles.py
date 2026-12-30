"""Name conversations that predate first-turn titling, without waiting for a restart.

Stop the app while this runs. Opening the database resets jobs and answers that are in progress,
exactly as an app restart does. The model servers and Postgres can stay up:

    docker compose stop chatbot
    docker compose run --rm -T --no-deps -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/backfill_titles.py
    docker compose start chatbot

Options: [--no-model] [--limit 25] [--storage /app/data] [--llama-url http://llama-chat:8080]

The deterministic pass always runs: it derives a title from each conversation's first question
and needs no model and no network. The model pass then replaces those names with model titles,
bounded by --limit and a 120 s budget. A title a person set is never touched, and running this
twice changes nothing the second time.
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend'))

from app.config import Config  # noqa: E402
from app.db import DB  # noqa: E402
from app.titling import (backfill_titles, needs_title, normalize_title, title_for_conversation,  # noqa: E402
                         title_from_question, upgrade_titles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--storage', default=os.getenv('STORAGE_DIR', '/app/data'))
    parser.add_argument('--llama-url', default=os.getenv('LLAMA_CHAT_URL', 'http://llama-chat:8080'))
    parser.add_argument('--no-model', action='store_true', help='deterministic titles only; no model call')
    parser.add_argument('--limit', type=int, default=None, help='at most this many model titles (0 skips the model)')
    args = parser.parse_args()

    cfg = Config(storage=Path(args.storage), llama_chat_url=args.llama_url)
    db = DB(cfg.storage / 'rag.sqlite3')
    # The model pass runs while the placeholders are still placeholders, so it can see them.
    # A crashed earlier start may have stamped the deterministic title already; those rows are
    # recognised by reproducing that title from the same question and are retried too.
    rows = db.all('SELECT id,title FROM conversations')
    pending = [row['id'] for row in rows if needs_title(row['title'])]
    retry = []
    for row in rows:
        if needs_title(row['title']):
            continue
        question, _answer = title_for_conversation(db, row['id'])
        if question and title_from_question(question) == normalize_title(row['title']):
            retry.append(row['id'])
    candidates = pending + retry
    if args.no_model or args.limit == 0:
        print(json.dumps({'model': 'skipped'}, ensure_ascii=False))
    else:
        # Imported late so --no-model needs neither LangChain nor a reachable chat server.
        from app.providers import Providers
        providers = Providers(cfg)
        upgraded = asyncio.run(upgrade_titles(db, cfg, lambda: providers, args.limit,
                                              conversation_ids=candidates))
        print(json.dumps({'model': {'upgraded': upgraded, 'candidates': len(candidates)}},
                         ensure_ascii=False))
    summary = backfill_titles(db, cfg)
    print(json.dumps({'deterministic': {'found': summary['found'], 'titled': summary['titled']}}, ensure_ascii=False))
    remaining = [row['id'] for row in db.all('SELECT id,title FROM conversations') if needs_title(row['title'])]
    titles = db.all('SELECT title FROM conversations ORDER BY updated_at DESC LIMIT 10')
    print(json.dumps({'latest_titles': [row['title'] for row in titles],
                      'placeholders_remaining': len(remaining)}, ensure_ascii=False))
    db.conn.close()


if __name__ == '__main__':
    main()
