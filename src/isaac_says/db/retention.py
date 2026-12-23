"""Deletes old conversations.

Conversations are saved so they can continue after a restart. A visitor can delete their own
(DELETE /chat/{thread_id}), and conversations that sit idle are removed after thread_retention_days:
the API does this once a day while it runs, and `isaac-says purge-threads` does it on demand.
"""

import asyncio
import logging
from datetime import datetime, timedelta

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from isaac_says.config import Settings
from isaac_says.db.models import utcnow

log = logging.getLogger(__name__)

ONE_DAY_SECONDS = 24 * 60 * 60


async def stale_thread_ids(saver: AsyncSqliteSaver, last_active_before: datetime) -> list[str]:
    """Conversations whose newest saved step is older than the given time (UTC).

    This reads the conversation store itself, not the query log. The log only gets a row when a
    reply is finished, but the visitor's message is saved as soon as a turn starts, so a turn that
    failed or was cut off must still be found here.
    """
    newest: dict[str, datetime] = {}
    async for saved in saver.alist(None):
        thread_id = saved.config["configurable"]["thread_id"]
        saved_at = datetime.fromisoformat(saved.checkpoint["ts"])
        newest[thread_id] = max(saved_at, newest.get(thread_id, saved_at))
    return sorted(thread_id for thread_id, at in newest.items() if at < last_active_before)


async def delete_stale_threads(saver: AsyncSqliteSaver, days: int) -> int:
    """Delete conversations with no activity for the given number of days. Returns how many."""
    stale = await stale_thread_ids(saver, utcnow() - timedelta(days=days))
    for thread_id in stale:
        await saver.adelete_thread(thread_id)
    log.info("Purged %d conversation(s) idle for more than %d days", len(stale), days)
    return len(stale)


async def purge_stale_threads(settings: Settings, days: int | None = None) -> int:
    """The `purge-threads` command. The question queue, feedback and logs are kept."""
    days = days if days is not None else settings.thread_retention_days
    if not settings.checkpoint_path.exists():
        return 0  # no conversation has been saved yet
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path)) as saver:
        return await delete_stale_threads(saver, days)


async def purge_every_day(saver: AsyncSqliteSaver, days: int) -> None:
    """Run by the API in the background, so the retention period holds without a cron job."""
    while True:
        try:
            await delete_stale_threads(saver, days)
        except Exception:
            log.exception("Could not delete idle conversations")
        await asyncio.sleep(ONE_DAY_SECONDS)
