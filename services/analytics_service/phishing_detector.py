"""Offline review of email headers and links. Never retrieves external resources."""
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
from html.parser import HTMLParser
from urllib.parse import urlsplit
import ipaddress
import re


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.href = None
        self.label = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.href = dict(attrs).get('href') or ''
            self.label = []

    def handle_data(self, data):
        if self.href is not None:
            self.label.append(data)

    def handle_endtag(self, tag):
        if tag == 'a' and self.href is not None:
            self.links.append((self.href, ''.join(self.label).strip()))
            self.href = None


def domain(address):
    return parseaddr(str(address or ''))[1].rpartition('@')[2].lower()


def inspect_message(raw):
    if not raw or len(raw) > 5_000_000:
        raise ValueError("Supply a nonempty EML file up to 5 MB")
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    reasons = set()
    sender = domain(msg.get('From'))
    reply = domain(msg.get('Reply-To'))
    if not sender or len(msg.get_all('From', [])) != 1:
        reasons.add('Missing or ambiguous sender')
    if sender and reply and sender != reply:
        reasons.add('Reply address uses a different domain')
    links = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_filename():
            if part.get_filename().lower().endswith(('.exe', '.scr', '.js', '.vbs', '.cmd', '.bat')):
                reasons.add('Executable attachment')
            continue
        if part.get_content_type() == 'text/html':
            parser = Links()
            parser.feed(part.get_content())
            links.extend(parser.links)
        elif part.get_content_type() == 'text/plain':
            links.extend((u, '') for u in re.findall(r'https?://[^\s<>]+', part.get_content(), re.I))
    for target, label in links:
        try:
            url = urlsplit(target)
            if url.scheme not in ('http', 'https'):
                continue
            if url.username is not None:
                reasons.add('Link contains user information')
            if label.lower().startswith(('http://', 'https://')) and urlsplit(label).hostname != url.hostname:
                reasons.add('Displayed link and destination differ')
            if not url.hostname:
                reasons.add('Malformed link')
                continue
            try:
                ipaddress.ip_address(url.hostname)
            except ValueError:
                continue
            reasons.add('Link points directly to an IP address')
        except ValueError:
            reasons.add('Malformed link')
    return {'review': bool(reasons), 'indicators': sorted(reasons), 'links_inspected': len(links)}
