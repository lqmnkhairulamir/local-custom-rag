"""Public-only fetching with DNS pinning at the socket resolver, including redirects."""
import asyncio
import ipaddress
import re
import socket
from urllib.parse import urlsplit, urljoin
import aiohttp
from aiohttp.abc import AbstractResolver
from .config import SafeError


def safe_filename(name: str) -> str:
    name = name.replace('\\', '/').split('/')[-1]
    name = re.sub(r'[^A-Za-z0-9._ -]', '_', name).strip(' .')[:150]
    return name or 'upload'


def public_ip(value: str) -> bool:
    ip = ipaddress.ip_address(value.split('%')[0])
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def resolve_public(url: str) -> tuple[str, int, list[str]]:
    try:
        p = urlsplit(url)
        if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.fragment:
            raise ValueError()
        port = p.port or (443 if p.scheme == 'https' else 80)
        if port not in (80, 443):
            raise ValueError()
        host = p.hostname.encode('idna').decode('ascii')
        records = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
        addresses = sorted({r[4][0] for r in records})
        if not addresses or not all(public_ip(x) for x in addresses):
            raise ValueError()
        return host, port, addresses
    except (ValueError, OSError, UnicodeError):
        raise SafeError('URL must resolve exclusively to public HTTP(S) addresses on port 80 or 443.') from None


class PinnedResolver(AbstractResolver):
    def __init__(self, host: str, addresses: list[str]):
        self.host, self.addresses = host, addresses

    async def resolve(self, host, port=0, family=socket.AF_INET):
        if host != self.host:
            raise OSError('Unapproved host')
        return [dict(hostname=host, host=ip, port=port,
                     family=socket.AF_INET6 if ':' in ip else socket.AF_INET,
                     proto=0, flags=socket.AI_NUMERICHOST) for ip in self.addresses]

    async def close(self):
        pass


async def fetch_public(url: str, limit: int) -> tuple[bytes, str, str]:
    for _ in range(6):
        host, _, ips = await resolve_public(url)
        connector = aiohttp.TCPConnector(resolver=PinnedResolver(host, ips), use_dns_cache=False)
        try:
            async with aiohttp.ClientSession(connector=connector, trust_env=False,
                                            timeout=aiohttp.ClientTimeout(total=45)) as session:
                async with session.get(url, allow_redirects=False, headers={'Accept': 'text/html,text/plain,text/markdown'}) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        location = response.headers.get('Location')
                        if not location:
                            raise SafeError('Invalid redirect.')
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        raise SafeError('Public page could not be downloaded.')
                    mime = response.headers.get('Content-Type', '').split(';')[0].lower()
                    if mime not in ('text/html', 'text/plain', 'text/markdown', 'application/xhtml+xml'):
                        raise SafeError('URL must return a single HTML or text page.')
                    if response.content_length and response.content_length > limit:
                        raise SafeError('Page exceeds download limit.')
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        data.extend(chunk)
                        if len(data) > limit:
                            raise SafeError('Page exceeds download limit.')
                    return bytes(data), mime, url
        except SafeError:
            raise
        except Exception:
            raise SafeError('Public page download failed.') from None
    raise SafeError('Too many redirects.')
