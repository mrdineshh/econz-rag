"""
src/output/email_builder.py

Builds an HTML email from a GenerationResult dict.

- HTML email: clean formatted version returned as a string for preview
- .eml string: RFC 2822 format returned as a string (not saved to disk)
- Flagged ([unverified]) claims are highlighted in amber in the HTML version
  and stripped from the plain text version

Per product decision: .eml files are template-based generation only.
No GCS upload or download endpoint for emails.

Rep info (name, title, email) read from .env environment variables:
  REP_NAME, REP_TITLE, REP_EMAIL
"""

import os
import re
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from datetime import datetime

# ── HTML email template (inline styles for email client compatibility) ─────────
HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{subject}</title>
</head>
<body style="margin:0;padding:0;background:#f5f5f0;font-family:Inter,Arial,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0">
  <tr><td align="center" style="padding:32px 16px;">
    <table width="600" cellpadding="0" cellspacing="0"
           style="background:#fff;border-radius:12px;border:1px solid #e5e5e0;overflow:hidden;">

      <!-- Header bar -->
      <tr><td style="background:#1a1a1a;height:4px;"></td></tr>

      <!-- Body -->
      <tr><td style="padding:36px 40px;">
        <p style="margin:0 0 24px;font-size:15px;line-height:1.7;color:#1a1a1a;">
          {body_html}
        </p>
      </td></tr>

      <!-- Signature -->
      <tr><td style="padding:0 40px 32px;">
        <hr style="border:none;border-top:1px solid #e5e5e0;margin-bottom:24px;"/>
        <p style="margin:0;font-size:13px;color:#888;line-height:1.6;">
          <strong style="color:#1a1a1a;">{rep_name}</strong><br/>
          {rep_title}<br/>
          <a href="mailto:{rep_email}" style="color:#555;text-decoration:none;">{rep_email}</a><br/>
          Econz Wireless
        </p>
      </td></tr>

      <!-- Citation footer -->
      <tr><td style="background:#f5f5f0;padding:16px 40px;border-top:1px solid #e5e5e0;">
        <p style="margin:0;font-size:11px;color:#aaa;">
          {citation_line}
        </p>
      </td></tr>

    </table>
  </td></tr>
</table>
</body>
</html>
"""


def _process_body_html(body: str) -> str:
    """
    Convert body text to HTML:
    - [unverified] → amber highlight span
    - [citation-id] → small gray superscript badge
    - newlines → <br/>
    """
    # Highlight [unverified] in amber
    body = re.sub(
        r"\[unverified\]",
        '<span style="background:#fef3c7;color:#b45309;padding:1px 4px;'
        'border-radius:3px;font-size:11px;font-weight:600;">[unverified]</span>',
        body,
    )
    # Style other citation tags
    body = re.sub(
        r"\[([^\]]+)\]",
        r'<span style="font-size:11px;color:#888;background:#f0f0ea;'
        r'padding:1px 5px;border-radius:3px;">[\1]</span>',
        body,
    )
    # Newlines → <br>
    body = body.replace("\n", "<br/>")
    return body


def _process_body_plain(body: str) -> str:
    """Strip all [tag] markers for clean plain-text email."""
    return re.sub(r"\[[\w\-]+\]", "", body).strip()


def build_email_html(generation_result: dict) -> str:
    """
    Returns the HTML string for the email body. Useful for previewing in browser.
    """
    email_draft = generation_result.get("email_draft", {})
    subject     = email_draft.get("subject", "")
    body        = email_draft.get("body", "")
    citation    = email_draft.get("citation")

    rep_name  = os.environ.get("REP_NAME", "")
    rep_title = os.environ.get("REP_TITLE", "")
    rep_email = os.environ.get("REP_EMAIL", "")

    citation_line = f"Source: {citation}" if citation else ""

    return HTML_TEMPLATE.format(
        subject=subject,
        body_html=_process_body_html(body),
        rep_name=rep_name,
        rep_title=rep_title,
        rep_email=rep_email,
        citation_line=citation_line,
    )


def build_eml(
    generation_result: dict,
    to_email: str = "",
) -> str:
    """
    Build a .eml string from a GenerationResult output dict.
    Returns the RFC 2822 email as a string (not saved to disk).

    Args:
        generation_result: The .output dict from GenerationResult.
        to_email:          Optional recipient email address.

    Returns:
        The .eml content as a string.
    """
    email_draft = generation_result.get("email_draft", {})
    subject     = email_draft.get("subject", "")
    body_raw    = email_draft.get("body", "")

    rep_name  = os.environ.get("REP_NAME",  "Econz Sales Team")
    rep_title = os.environ.get("REP_TITLE", "")
    rep_email = os.environ.get("REP_EMAIL", "")

    plain_body = _process_body_plain(body_raw)
    plain_body += f"\n\n--\n{rep_name}\n{rep_title}\n{rep_email}\nEconz Wireless"

    html_body = build_email_html(generation_result)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = f"{rep_name} <{rep_email}>"
    msg["To"]      = to_email or ""
    msg["Date"]    = datetime.now().strftime("%a, %d %b %Y %H:%M:%S +0000")
    msg["X-Generator"] = "RepositoryAI/1.0"

    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body,  "html",  "utf-8"))

    print(f"[email]    Built email: {subject}")
    return msg.as_string()
