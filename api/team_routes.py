"""
api/team_routes.py

Routes for the users page, notifications and system health. server.py supplies who is calling; these never trust the request body for that.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.config import cfg
from src.health import analyst, checks, monitor, store
from src.storage import notification_store, user_store

CLIENT_REPORTS_PER_10_MIN = 30
_client_reports: Dict[str, deque] = defaultdict(deque)


class EmailIn(BaseModel):
    email: str = Field(..., max_length=254)


class RoleIn(EmailIn):
    role: Literal["admin", "user"]


class NotificationIn(BaseModel):
    id: Optional[int] = None


class IssueStatusIn(BaseModel):
    id: int
    status: Literal["open", "resolved"]


class IdIn(BaseModel):
    id: int


class ClientReportIn(BaseModel):
    kind: Literal["web_crash", "web_error", "request_failed", "web_slow"]
    message: str = Field(..., max_length=600)
    detail: str = Field(default="", max_length=4000)
    page: str = Field(default="", max_length=200)
    clicks: List[str] = Field(default_factory=list, max_length=20)


def _changing(work: Callable[[], Any]) -> Any:
    try:
        return work()
    except user_store.UserError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def merged_users(rows: List[Dict[str, Any]], directory: List[Dict[str, Any]], seed: frozenset, me: str) -> List[Dict[str, Any]]:
    """Everyone recorded by the app, plus accounts that have signed in before (from the sign-in directory) but not since roles were added."""
    people = {r["email"]: dict(r) for r in rows}
    for account in directory:
        email = account["email"]
        if email in people:
            people[email]["name"] = people[email]["name"] or account.get("name", "")
            people[email]["last_seen"] = people[email]["last_seen"] or account.get("last_seen", "")
        else:
            people[email] = {"email": email, "name": account.get("name", ""), "role": "admin" if email in seed else "user", "status": "active",
                             "last_seen": account.get("last_seen", ""), "first_seen": ""}
    for email in seed:
        people.setdefault(email, {"email": email, "name": "", "role": "admin", "status": "active", "last_seen": "", "first_seen": ""})
    out = [{"email": p["email"], "name": p.get("name", ""), "role": p["role"], "status": p["status"], "last_seen": p.get("last_seen", ""),
            "is_you": p["email"] == me} for p in people.values()]
    return sorted(out, key=lambda u: (u["status"] != "active", u["role"] != "admin", u["email"]))


def build_router(*, current_uid, admin_uid, email_of: Callable[[str], str], directory: Callable[[], List[Dict[str, Any]]],
                 on_user_change: Callable[[str], None]) -> APIRouter:
    router = APIRouter()

    # ── Notifications: only ever the caller's own ──

    @router.get("/api/notifications")
    def list_notifications(all: bool = False, uid: str = Depends(current_uid)):
        checks.run_if_due()
        return notification_store.list_for(email_of(uid), include_cleared=all, limit=500 if all else 50)

    @router.post("/api/notifications/read")
    def read_notifications(req: NotificationIn, uid: str = Depends(current_uid)):
        return {"changed": notification_store.mark_read(email_of(uid), req.id)}

    @router.post("/api/notifications/clear")
    def clear_notifications(req: NotificationIn, uid: str = Depends(current_uid)):
        return {"changed": notification_store.clear(email_of(uid), req.id)}

    @router.delete("/api/notifications")
    def delete_notifications(id: Optional[int] = Query(None), uid: str = Depends(current_uid)):
        return {"changed": notification_store.delete(email_of(uid), id)}

    # ── Users (administrators) ──

    @router.get("/api/admin/users")
    def list_users(admin: str = Depends(admin_uid)):
        users = merged_users(user_store.list_all(), directory(), cfg.ADMIN_EMAILS, email_of(admin))
        return {"users": users, "allowed_domains": sorted(cfg.ALLOWED_EMAIL_DOMAINS)}

    def _allowed(email: str) -> str:
        email = _changing(lambda: user_store.clean_email(email))
        domains = cfg.ALLOWED_EMAIL_DOMAINS
        if domains and email.rsplit("@", 1)[1] not in domains:
            raise HTTPException(status_code=400, detail=f"Only {' and '.join('@' + d for d in sorted(domains))} accounts can sign in.")
        return email

    def _tell(email: str, title: str, body: str) -> None:
        notification_store.create([email], "role", title, body)

    @router.post("/api/admin/users")
    def add_user(req: RoleIn, admin: str = Depends(admin_uid)):
        email = _allowed(req.email)
        record = _changing(lambda: user_store.add(email, req.role, email_of(admin), cfg.ADMIN_EMAILS))
        on_user_change(email)
        _tell(email, "You are now an administrator" if req.role == "admin" else "You have been given access", f"Changed by {email_of(admin)}.")
        return {"email": record["email"], "role": record["role"], "status": record["status"]}

    @router.post("/api/admin/users/role")
    def change_role(req: RoleIn, admin: str = Depends(admin_uid)):
        record = _changing(lambda: user_store.set_role(req.email, req.role, email_of(admin), cfg.ADMIN_EMAILS))
        on_user_change(record["email"])
        _tell(record["email"], "You are now an administrator" if req.role == "admin" else "You are no longer an administrator",
              f"Changed by {email_of(admin)}. Reload the page to see it.")
        return {"email": record["email"], "role": record["role"], "status": record["status"]}

    @router.post("/api/admin/users/delete")
    def delete_user(req: EmailIn, admin: str = Depends(admin_uid)):
        record = _changing(lambda: user_store.delete(req.email, email_of(admin), cfg.ADMIN_EMAILS))
        on_user_change(record["email"])
        return {"email": record["email"], "role": record["role"], "status": record["status"]}

    @router.post("/api/admin/users/restore")
    def restore_user(req: EmailIn, admin: str = Depends(admin_uid)):
        record = _changing(lambda: user_store.restore(req.email, email_of(admin)))
        on_user_change(record["email"])
        _tell(record["email"], "Your access has been restored", f"Changed by {email_of(admin)}.")
        return {"email": record["email"], "role": record["role"], "status": record["status"]}

    # ── System health (administrators) ──

    @router.get("/api/admin/health")
    def health(admin: str = Depends(admin_uid)):
        monitor.drain()
        issues = store.list_issues()
        counts = store.question_counts(24)
        order = {name: n for n, (name, _, _, _) in enumerate(checks.CHECKS)}
        results = sorted(store.list_checks(), key=lambda c: order.get(c["name"], 99))
        open_issues = [i for i in issues if i["status"] == "open"]
        return {
            "enabled": checks.enabled(),
            "summary": {"open": len(open_issues), "serious": sum(1 for i in open_issues if i["severity"] in store.SERIOUS),
                        "weak_24h": counts["weak"], "questions_24h": counts["questions"]},
            "last_run": store.get_meta("last_run"), "checks": results, "issues": issues, "questions": store.weak_questions(),
            "ai_used": analyst.used_today(), "ai_limit": analyst.DAILY_LIMIT,
        }

    @router.post("/api/admin/health/run")
    def run_checks(admin: str = Depends(admin_uid)):
        results = checks.run_all(force=True)
        return {"ran": len(results), "failing": sum(1 for r in results if not r["ok"])}

    @router.post("/api/admin/health/issue")
    def issue_status(req: IssueStatusIn, admin: str = Depends(admin_uid)):
        if not store.set_issue_status(req.id, req.status, email_of(admin)):
            raise HTTPException(status_code=404, detail="That issue was not found.")
        return {"id": req.id, "status": req.status}

    @router.post("/api/admin/health/explain")
    def explain(req: IdIn, admin: str = Depends(admin_uid)):
        issue = store.get_issue(req.id)
        if issue is None:
            raise HTTPException(status_code=404, detail="That issue was not found.")
        result = analyst.explain(issue)
        if result is None:
            raise HTTPException(status_code=502, detail="No explanation could be written just now. Please try again.")
        return result

    @router.post("/api/admin/health/question")
    def question_reviewed(req: IdIn, admin: str = Depends(admin_uid)):
        if not store.review_question(req.id):
            raise HTTPException(status_code=404, detail="That question was not found.")
        return {"id": req.id, "reviewed": True}

    # ── The web app's own problems ──

    @router.post("/api/health/client")
    def client_report(req: ClientReportIn, uid: str = Depends(current_uid)):
        recent = _client_reports[uid]
        now = time.time()
        while recent and recent[0] < now - 600:
            recent.popleft()
        if len(recent) >= CLIENT_REPORTS_PER_10_MIN:
            return {"recorded": False}
        recent.append(now)
        words = {"web_crash": "Page crash", "web_error": "Error in the web app", "request_failed": "Failed request", "web_slow": "Slow request"}
        monitor.record("web", req.kind, f"{words[req.kind]}: {req.message}", f"page: {req.page}\n{req.detail}", user=email_of(uid), clicks=req.clicks)
        return {"recorded": True}

    return router
