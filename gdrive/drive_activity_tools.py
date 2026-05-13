"""
Google Drive Activity API MCP Tools

Wraps the Drive Activity v2 ``activity:query`` endpoint so callers can ask
"what happened to this file/folder, and when?" Activity covers moves,
renames, shares/permission changes, comments, edits, deletions, and
restorations — things ``revisions.list`` cannot see.

Actor resource names returned by the API (e.g. ``people/1234567890``) are
resolved to email addresses + display names via a single batched People API
call using the Workspace ``directory.readonly`` scope, so audit output is
human-readable.

Docs: https://developers.google.com/workspace/drive/activity/v2/reference/rest/v2/activity/query
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Set

from googleapiclient.errors import HttpError
from mcp.types import ToolAnnotations

from auth.service_decorator import require_multiple_services
from core.server import server
from core.utils import handle_http_errors

logger = logging.getLogger(__name__)

# People API getBatchGet caps resourceNames at 50 per request.
PEOPLE_BATCH_GET_LIMIT = 50


def _to_item_resource(value: Optional[str]) -> Optional[str]:
    """Normalize a bare Drive file/folder ID into ``items/{id}`` form.

    Accepts either a raw Drive ID or an already-qualified ``items/...`` name.
    """
    if not value:
        return None
    return value if value.startswith("items/") else f"items/{value}"


def _collect_actor_person_names(activities: List[Dict[str, Any]]) -> Set[str]:
    """Walk activities + nested actions and collect every people/{id} encountered."""
    found: Set[str] = set()

    def _maybe_add(actor_list: Optional[List[Dict[str, Any]]]) -> None:
        for actor in actor_list or []:
            user = actor.get("user") or {}
            known = user.get("knownUser") or {}
            name = known.get("personName")
            if name:
                found.add(name)
            impersonation = actor.get("impersonation") or {}
            impersonated = (impersonation.get("impersonatedUser") or {}).get(
                "knownUser", {}
            )
            if impersonated.get("personName"):
                found.add(impersonated["personName"])

    for entry in activities:
        _maybe_add(entry.get("actors"))
        for action in entry.get("actions") or []:
            _maybe_add([action.get("actor")] if action.get("actor") else None)
    return found


async def _resolve_person_directory(
    people_service, person_names: Set[str]
) -> Dict[str, str]:
    """Return ``{ 'people/{id}': 'email (Display Name)' }``.

    Failures (missing scope, deleted user, API error) are swallowed per-batch —
    activity audit shouldn't fail just because one actor is unresolvable.
    """
    out: Dict[str, str] = {}
    if not person_names:
        logger.info("[resolve_actors] no actor IDs to resolve")
        return out

    names = list(person_names)
    logger.info(f"[resolve_actors] resolving {len(names)} actor IDs")
    for offset in range(0, len(names), PEOPLE_BATCH_GET_LIMIT):
        batch = names[offset : offset + PEOPLE_BATCH_GET_LIMIT]
        try:
            response = await asyncio.to_thread(
                people_service.people()
                .getBatchGet(
                    resourceNames=batch,
                    personFields="names,emailAddresses",
                    sources=[
                        "READ_SOURCE_TYPE_DOMAIN_CONTACT",
                        "READ_SOURCE_TYPE_PROFILE",
                        "READ_SOURCE_TYPE_CONTACT",
                    ],
                )
                .execute
            )
        except HttpError as exc:
            logger.warning(
                f"[resolve_actors] People batchGet HttpError for {len(batch)} actors: "
                f"status={exc.resp.status if hasattr(exc, 'resp') else '?'} "
                f"reason={exc._get_reason() if hasattr(exc, '_get_reason') else exc}"
            )
            continue
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"[resolve_actors] People batchGet failed ({type(exc).__name__}) "
                f"for {len(batch)} actors: {exc}"
            )
            continue

        records = response.get("responses", [])
        logger.info(
            f"[resolve_actors] batch returned {len(records)} records "
            f"for {len(batch)} requested"
        )
        for record in records:
            rn = record.get("requestedResourceName")
            status = record.get("httpStatusCode")
            person = record.get("person") or {}
            emails = person.get("emailAddresses") or []
            names_arr = person.get("names") or []
            email = emails[0].get("value") if emails else None
            display = names_arr[0].get("displayName") if names_arr else None
            if not (email or display):
                logger.info(
                    f"[resolve_actors] {rn} unresolved: status={status} "
                    f"keys={list(record.keys())} "
                    f"person_keys={list(person.keys())}"
                )
            if rn and email and display:
                out[rn] = f"{email} ({display})"
            elif rn and email:
                out[rn] = email
            elif rn and display:
                out[rn] = display
    logger.info(f"[resolve_actors] resolved {len(out)}/{len(names)} actors")
    return out


def _format_actor(actor: Dict[str, Any], directory: Dict[str, str]) -> str:
    if "user" in actor:
        user = actor["user"]
        if "knownUser" in user:
            known = user["knownUser"]
            person_name = known.get("personName", "unknown")
            resolved = directory.get(person_name)
            label = resolved or person_name
            return f"{label}{' (you)' if known.get('isCurrentUser') else ''}"
        if "deletedUser" in user:
            return "<deleted user>"
        if "unknownUser" in user:
            return "<unknown user>"
        return "user"
    if "anonymous" in actor:
        return "anonymous"
    if "impersonation" in actor:
        impersonated = (actor["impersonation"] or {}).get(
            "impersonatedUser", {}
        ).get("knownUser", {})
        person_name = impersonated.get("personName", "unknown")
        resolved = directory.get(person_name, person_name)
        return f"impersonation:{resolved}"
    if "system" in actor:
        return f"system:{actor['system'].get('type', 'unknown')}"
    if "administrator" in actor:
        return "administrator"
    return "unknown"


def _format_action_detail(detail: Dict[str, Any]) -> str:
    if not detail:
        return "unknown"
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
            sub = detail[key] or {}
            if key == "rename" and isinstance(sub, dict):
                return f"rename({sub.get('oldTitle', '?')} → {sub.get('newTitle', '?')})"
            if key == "move" and isinstance(sub, dict):
                added = sub.get("addedParents") or []
                removed = sub.get("removedParents") or []

                def _parent_label(p: Dict[str, Any]) -> str:
                    item = p.get("driveItem") or {}
                    return item.get("title") or item.get("name") or "?"

                from_str = ",".join(_parent_label(p) for p in removed) or "?"
                to_str = ",".join(_parent_label(p) for p in added) or "?"
                return f"move({from_str} → {to_str})"
            if key == "permissionChange" and isinstance(sub, dict):
                added = len(sub.get("addedPermissions") or [])
                removed = len(sub.get("removedPermissions") or [])
                return f"permissionChange(+{added}/-{removed})"
            if key == "comment" and isinstance(sub, dict):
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


def _format_timestamp(obj: Dict[str, Any]) -> str:
    if "timestamp" in obj:
        return obj["timestamp"]
    time_range = obj.get("timeRange") or {}
    start = time_range.get("startTime", "?")
    end = time_range.get("endTime", "?")
    return f"{start}..{end}"


def _format_activity_lines(
    entry: Dict[str, Any], directory: Dict[str, str]
) -> List[str]:
    """Render one activity entry as one or more audit-log lines.

    Each entry in ``actions[]`` becomes its own line so that consolidated
    activities (e.g. move + rename in a single session) surface every action.
    Actors and targets fall back to the parent activity's values when an
    individual action doesn't override them.
    """
    parent_actors = entry.get("actors") or []
    parent_targets = entry.get("targets") or []
    parent_ts = _format_timestamp(entry)

    actions = entry.get("actions") or []
    if not actions:
        # Shouldn't happen per the API contract, but degrade gracefully.
        action_label = _format_action_detail(entry.get("primaryActionDetail", {}))
        actor_str = (
            ", ".join(_format_actor(a, directory) for a in parent_actors)
            if parent_actors
            else "?"
        )
        target_str = (
            "; ".join(_format_target(t) for t in parent_targets)
            if parent_targets
            else "?"
        )
        return [f"- {parent_ts}  [{action_label}]  by {actor_str}  on {target_str}"]

    lines: List[str] = []
    for action in actions:
        ts = _format_timestamp(action) if (
            action.get("timestamp") or action.get("timeRange")
        ) else parent_ts
        action_label = _format_action_detail(action.get("detail", {}))

        actor = action.get("actor")
        actors_to_render = [actor] if actor else parent_actors
        actor_str = (
            ", ".join(_format_actor(a, directory) for a in actors_to_render)
            if actors_to_render
            else "?"
        )

        target = action.get("target")
        targets_to_render = [target] if target else parent_targets
        target_str = (
            "; ".join(_format_target(t) for t in targets_to_render)
            if targets_to_render
            else "?"
        )

        lines.append(
            f"- {ts}  [{action_label}]  by {actor_str}  on {target_str}"
        )
    return lines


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
@require_multiple_services(
    [
        {
            "service_type": "driveactivity",
            "scopes": "drive_activity_read",
            "param_name": "activity_service",
        },
        {
            "service_type": "people",
            "scopes": "directory_read",
            "param_name": "people_service",
        },
    ]
)
async def query_drive_activity(
    activity_service,
    people_service,
    user_google_email: str,
    item_id: Optional[str] = None,
    ancestor_id: Optional[str] = None,
    filter: Optional[str] = None,
    consolidation_strategy: str = "none",
    page_size: int = 50,
    page_token: Optional[str] = None,
) -> str:
    """
    Query Drive activity for a single item or for everything inside a folder
    (ancestor). Returns a chronological audit log of who did what, when.

    Each action in the response surfaces on its own line, so a consolidated
    activity (e.g. move + rename in one session) shows both. Actor IDs are
    resolved to ``email (Display Name)`` via the Workspace directory.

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
        consolidation_strategy (str): "none" (default, per-action stream —
            recommended for audit logs) or "legacy" (groups related actions).
        page_size (int): 1-100. Defaults to 50.
        page_token (Optional[str]): Token from a previous response.

    Returns:
        str: Audit-log entries (one per action) plus a nextPageToken line
             when more results remain.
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
    if consolidation_strategy == "legacy":
        body["consolidationStrategy"] = {"legacy": {}}
    else:
        body["consolidationStrategy"] = {"none": {}}

    response = await asyncio.to_thread(
        activity_service.activity().query(body=body).execute
    )
    activities: List[Dict[str, Any]] = response.get("activities", [])
    if not activities:
        return "No activity found for the requested scope/filter."

    directory = await _resolve_person_directory(
        people_service, _collect_actor_person_names(activities)
    )

    scope_label = (
        f"item={item_id}"
        if item_id
        else (f"ancestor={ancestor_id}" if ancestor_id else "all of Drive")
    )
    lines = [f"Found {len(activities)} activity entries ({scope_label}):"]
    for entry in activities:
        lines.extend(_format_activity_lines(entry, directory))

    next_token = response.get("nextPageToken")
    if next_token:
        lines.append(f"nextPageToken: {next_token}")
    return "\n".join(lines)
