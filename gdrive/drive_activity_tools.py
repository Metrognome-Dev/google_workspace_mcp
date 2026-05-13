"""
Google Drive Activity API MCP Tools

Wraps the Drive Activity v2 ``activity:query`` endpoint so callers can ask
"what happened to this file/folder, and when?" Activity covers moves,
renames, shares/permission changes, comments, edits, deletions, and
restorations — things ``revisions.list`` cannot see.

Docs: https://developers.google.com/workspace/drive/activity/v2/reference/rest/v2/activity/query
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from mcp.types import ToolAnnotations

from auth.service_decorator import require_google_service
from core.server import server
from core.utils import handle_http_errors

logger = logging.getLogger(__name__)


def _to_item_resource(value: Optional[str]) -> Optional[str]:
    """Normalize a bare Drive file/folder ID into ``items/{id}`` form.

    Accepts either a raw Drive ID or an already-qualified ``items/...`` name.
    """
    if not value:
        return None
    return value if value.startswith("items/") else f"items/{value}"


def _format_actor(actor: Dict[str, Any]) -> str:
    if "user" in actor:
        user = actor["user"]
        if "knownUser" in user:
            return f"user:{user['knownUser'].get('personName', 'unknown')}"
        if "deletedUser" in user:
            return "user:<deleted>"
        if "unknownUser" in user:
            return "user:<unknown>"
        return "user"
    if "anonymous" in actor:
        return "anonymous"
    if "impersonation" in actor:
        impersonated = actor["impersonation"].get("impersonatedUser", {})
        return f"impersonation:{impersonated.get('knownUser', {}).get('personName', 'unknown')}"
    if "system" in actor:
        return f"system:{actor['system'].get('type', 'unknown')}"
    if "administrator" in actor:
        return "administrator"
    return "unknown"


def _format_action_detail(detail: Dict[str, Any]) -> str:
    if not detail:
        return "unknown"
    # Exactly one of these keys is populated per Drive Activity v2 schema.
    for key in (
        "create",
        "edit",
        "move",
        "rename",
        "delete",
        "restore",
        "permissionChange",
        "comment",
        "dlpChange",
        "reference",
        "settingsChange",
        "appliedLabelChange",
    ):
        if key in detail:
            sub = detail[key]
            if key == "rename" and isinstance(sub, dict):
                return f"rename({sub.get('oldTitle', '?')} → {sub.get('newTitle', '?')})"
            if key == "comment" and isinstance(sub, dict):
                # comment has post/assignment/suggestion sub-fields
                for c_key in ("post", "assignment", "suggestion"):
                    if c_key in sub:
                        return f"comment:{c_key}"
                return "comment"
            return key
    return "unknown"


def _format_target(target: Dict[str, Any]) -> str:
    if "driveItem" in target:
        item = target["driveItem"]
        title = item.get("title", "<no title>")
        name = item.get("name", "")
        mime = item.get("mimeType", "")
        return f'"{title}" ({name}, {mime})'
    if "drive" in target:
        drv = target["drive"]
        return f"drive:{drv.get('title', drv.get('name', 'unknown'))}"
    if "fileComment" in target:
        fc = target["fileComment"]
        parent = fc.get("parent", {})
        return f"comment on {parent.get('title', parent.get('name', 'unknown'))}"
    return "unknown target"


def _format_timestamp(activity: Dict[str, Any]) -> str:
    if "timestamp" in activity:
        return activity["timestamp"]
    time_range = activity.get("timeRange") or {}
    start = time_range.get("startTime", "?")
    end = time_range.get("endTime", "?")
    return f"{start}..{end}"


@server.tool(
    title="Query Drive Activity",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
@handle_http_errors(
    "query_drive_activity", is_read_only=True, service_type="drive"
)
@require_google_service("driveactivity", "drive_activity_read")
async def query_drive_activity(
    service,
    user_google_email: str,
    item_id: Optional[str] = None,
    ancestor_id: Optional[str] = None,
    filter: Optional[str] = None,
    consolidation_strategy: str = "legacy",
    page_size: int = 50,
    page_token: Optional[str] = None,
) -> str:
    """
    Query Drive activity for a single item or for everything inside a folder
    (ancestor). Returns a chronological summary of who did what, when.

    Exactly one of ``item_id`` or ``ancestor_id`` should be provided. When
    neither is provided, the API returns activity across the user's whole
    Drive — usually too broad to be useful, so pass a scope.

    Args:
        user_google_email (str): The user's Google email address. Required.
        item_id (Optional[str]): Single Drive file/folder ID to scope to.
            Accepts a bare ID or an "items/{id}" resource name.
        ancestor_id (Optional[str]): Folder ID whose descendants to include.
            Accepts a bare ID or an "items/{id}" resource name.
        filter (Optional[str]): Drive Activity filter expression. Examples:
            ``time >= "2026-01-01T00:00:00Z"``,
            ``detail.action_detail_case:(MOVE PERMISSION_CHANGE)``.
        consolidation_strategy (str): "legacy" (default) or "none". "legacy"
            groups related actions; "none" returns a flat per-action stream.
        page_size (int): 1-100. Defaults to 50.
        page_token (Optional[str]): Token from a previous response.

    Returns:
        str: Formatted activity entries plus a nextPageToken line when more
             remain.
    """
    if item_id and ancestor_id:
        return (
            "Error: provide either item_id or ancestor_id, not both. "
            "Use item_id to scope to a single file/folder; use ancestor_id "
            "to scope to everything inside a folder."
        )

    logger.info(
        f"[query_drive_activity] user={user_google_email} item={item_id} "
        f"ancestor={ancestor_id} filter={filter!r} "
        f"strategy={consolidation_strategy} page_size={page_size}"
    )

    body: Dict[str, Any] = {
        "pageSize": max(1, min(page_size, 100)),
    }
    if item_id:
        body["itemName"] = _to_item_resource(item_id)
    if ancestor_id:
        body["ancestorName"] = _to_item_resource(ancestor_id)
    if filter:
        body["filter"] = filter
    if page_token:
        body["pageToken"] = page_token
    if consolidation_strategy == "none":
        body["consolidationStrategy"] = {"none": {}}
    else:
        body["consolidationStrategy"] = {"legacy": {}}

    response = await asyncio.to_thread(service.activity().query(body=body).execute)
    activities: List[Dict[str, Any]] = response.get("activities", [])
    if not activities:
        return "No activity found for the requested scope/filter."

    scope_label = (
        f"item={item_id}"
        if item_id
        else (f"ancestor={ancestor_id}" if ancestor_id else "all of Drive")
    )
    lines = [f"Found {len(activities)} activity entries ({scope_label}):"]
    for entry in activities:
        ts = _format_timestamp(entry)
        primary = entry.get("primaryActionDetail", {})
        action_label = _format_action_detail(primary)

        actors = entry.get("actors", []) or []
        actor_str = ", ".join(_format_actor(a) for a in actors) if actors else "?"

        targets = entry.get("targets", []) or []
        target_str = (
            "; ".join(_format_target(t) for t in targets) if targets else "?"
        )

        lines.append(f"- {ts}  [{action_label}]  by {actor_str}  on {target_str}")

    next_token = response.get("nextPageToken")
    if next_token:
        lines.append(f"nextPageToken: {next_token}")
    return "\n".join(lines)
