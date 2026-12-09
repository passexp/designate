"""MkDocs hook: rewrite and check the links in the example notebooks.

MkDocs resolves links to ``.md`` and ``.ipynb`` sources in Markdown pages, and
warns about the ones that point nowhere. mkdocs-jupyter renders notebooks to
HTML itself, so their links skip that step and reach the site unchanged. This
hook does the same job for notebook pages: a relative link is read as a path to
a file under ``docs/``, exactly as in a Markdown page, and is replaced by the
URL of the page built from it. A link whose target is not a documentation file,
or whose anchor is not on the target page, logs a warning, which fails
``mkdocs build --strict``.
"""

import html
import logging
import posixpath
import re
from urllib.parse import unquote, urlsplit

from mkdocs.structure.files import File

log = logging.getLogger("mkdocs.hooks.notebook_links")

_HREF = re.compile(r'(<a\s[^>]*?\bhref=")([^"]*)(")')

# (source page, link as written, target file, anchor) for links with an anchor,
# checked once every page has been rendered.
_anchors: list[tuple[str, str, File, str]] = []


def on_pre_build(config):
    _anchors.clear()


def on_page_content(html_content, page, config, files):
    source = page.file.src_uri
    if not source.endswith(".ipynb"):
        return None

    def rewrite(match):
        link = html.unescape(match.group(2))
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path:
            return match.group(0)  # external link, or an anchor on this page

        path = posixpath.normpath(posixpath.join(posixpath.dirname(source), unquote(url.path)))
        target = files.get_file_from_path(path)
        if target is None:
            log.warning(
                "Doc file '%s' contains a link '%s', but the target '%s' is not found among "
                "documentation files. Link to the source file (.md or .ipynb), not its site URL.",
                source,
                link,
                path,
            )
            return match.group(0)

        if url.fragment:
            _anchors.append((source, link, target, url.fragment))
        rewritten = url._replace(path=target.url_relative_to(page.file)).geturl()
        return match.group(1) + html.escape(rewritten) + match.group(3)

    return _HREF.sub(rewrite, html_content)


def on_env(env, config, files):
    for source, link, target, anchor in _anchors:
        page = target.page
        if page is None or page.content is None:
            continue
        if not re.search(rf'\bid="{re.escape(html.escape(anchor))}"', page.content):
            log.warning(
                "Doc file '%s' contains a link '%s', but the doc '%s' does not contain an "
                "anchor '#%s'.",
                source,
                link,
                target.src_uri,
                anchor,
            )
    return env
