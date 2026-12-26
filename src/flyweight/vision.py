"""Images on their way from an API request to the vision tower.

The HTTP layer turns an image part into an ``ImageInput`` (the encoded
bytes, however they arrived) and puts the model's placeholder text where
the picture sat in the message. The tokenizer facade then asks an
``ImagePreprocessor`` for the token count each picture occupies, expands
the placeholder to that many pad tokens, and hands the resized, normalized
pixels to the runtime beside the prompt.

Pillow does the decoding and resizing; it is an optional dependency
(``pip install flyweight-llm[vision]``) so a text-only install carries nothing
extra.
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import dataclasses
import hashlib
import http.client
import io
import ipaddress
import socket
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Any, Mapping, Sequence

# What the Qwen chat template emits for one picture. Rendering the text
# directly rather than passing structured content keeps the template path
# identical for text-only requests; the tokenizer splits the control tokens
# back out, and the pad is expanded to the picture's token count afterwards.
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PAD_TOKEN = "<|image_pad|>"

MAX_IMAGE_BYTES = 32 * 1024 * 1024
# A small file can decode to a very large picture. This is 192 MiB of RGB.
MAX_IMAGE_PIXELS = 64 * 1024 * 1024
FETCH_TIMEOUT_SECONDS = 20.0

# Which http(s) image URLs the server fetches: those on public addresses, any,
# or none.
IMAGE_URL_POLICIES = ("public", "allow", "deny")


class ImageError(ValueError):
    """An image the request carried cannot be used; the message is client-facing."""


@dataclasses.dataclass(frozen=True)
class ImageInput:
    """An image as the request delivered it: encoded bytes plus their digest."""

    data: bytes
    digest: str

    @staticmethod
    def of(data: bytes) -> "ImageInput":
        return ImageInput(data, hashlib.blake2b(data, digest_size=16).hexdigest())


def _decode_data_url(url: str) -> bytes:
    header, _, payload = url.partition(",")
    if not payload:
        raise ImageError("data URL carries no payload")
    if ";base64" not in header:
        raise ImageError("data URL images must be base64 encoded")
    try:
        return base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as error:
        raise ImageError(f"data URL is not valid base64: {error}") from None


def _public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.partition("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        # Forms that carry an IPv4 address, and lead to it.
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is None and ip in ipaddress.ip_network("64:ff9b::/96"):
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            return _public_address(str(inner))
    return ip.is_global and not ip.is_multicast


def _public_addresses(host: str, port: int) -> list[str]:
    found = [str(info[4][0]) for info in
             socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    if not found or not all(_public_address(address) for address in found):
        raise ImageError(
            f"image URLs on private addresses are not fetched ({host}); send the image "
            "as a data URL, or start the server with --image-urls allow"
        )
    return found


def _connect_public(address: tuple[str, int], timeout: Any = None,
                    source_address: Any = None) -> socket.socket:
    """``socket.create_connection`` to an address that was itself checked, so
    a second DNS answer cannot replace the first."""
    host, port = address
    error: OSError | None = None
    for candidate in _public_addresses(host, port):
        try:
            return socket.create_connection((candidate, port), timeout, source_address)
        except OSError as failed:
            error = failed
    raise error if error is not None else OSError(f"cannot connect to {host}")


class _PublicHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_public


class _PublicHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_public


def _through_proxy(request: Any) -> bool:
    """Whether a proxy makes the connection. Its own address is the
    administrator's choice, so the target's is checked instead."""
    if not (request.has_proxy() or getattr(request, "_tunnel_host", None)):
        return False
    target = urllib.parse.urlsplit(request.full_url)
    # Behind a proxy, outside names may not resolve here at all.
    with contextlib.suppress(socket.gaierror):
        _public_addresses(target.hostname or "", target.port or 443)
    return True


class _PublicHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: Any) -> Any:
        connection: Any = (http.client.HTTPConnection if _through_proxy(req)
                           else _PublicHTTPConnection)
        return self.do_open(connection, req)


class _PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: Any) -> Any:
        connection: Any = (http.client.HTTPSConnection if _through_proxy(req)
                           else _PublicHTTPSConnection)
        return self.do_open(connection, req)


def _image_opener(policy: str) -> urllib.request.OpenerDirector:
    # Redirects go back through the opener, so every hop is checked.
    handlers: tuple[Any, ...] = (
        () if policy == "allow" else (_PublicHTTPHandler, _PublicHTTPSHandler))
    opener = urllib.request.build_opener(*handlers)
    # build_opener also handles ftp:, which a redirect may name.
    opener.handle_open.pop("ftp", None)  # type: ignore[attr-defined]
    return opener


def check_image_size(picture: Any) -> None:
    """Refuse an opened picture that would take too much memory to decode."""
    if picture.width * picture.height > MAX_IMAGE_PIXELS:
        raise ImageError(
            f"image is {picture.width}x{picture.height} pixels; the limit is "
            f"{MAX_IMAGE_PIXELS // 10**6} megapixels"
        )


def fetch_image_url(url: str, *, remote: str) -> ImageInput:
    """Bytes behind an ``image_url``: a data URL, or http(s) as `remote` (one of
    ``IMAGE_URL_POLICIES``) allows."""
    if not isinstance(url, str) or not url:
        raise ImageError("image_url must be a non-empty string")
    if url.startswith("data:"):
        return ImageInput.of(_decode_data_url(url))
    if url.startswith(("http://", "https://")):
        if remote not in ("public", "allow"):
            raise ImageError(
                "remote image URLs are disabled on this server; send the image as a data URL"
            )
        request = urllib.request.Request(url, headers={"User-Agent": "flyweight"})
        try:
            with _image_opener(remote).open(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
                data = response.read(MAX_IMAGE_BYTES + 1)
        except ImageError:
            raise
        except Exception as error:  # noqa: BLE001 - reported to the client
            raise ImageError(f"could not fetch image URL: {error}") from None
        if len(data) > MAX_IMAGE_BYTES:
            raise ImageError(f"image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
        return ImageInput.of(data)
    raise ImageError("image_url must be a data: URL or an http(s) URL")


def image_from_openai_part(part: Mapping[str, Any], *, remote: str) -> ImageInput:
    """An OpenAI ``image_url`` part (or Responses ``input_image``)."""
    value = part.get("image_url")
    url = value.get("url") if isinstance(value, Mapping) else value
    if not isinstance(url, str):
        raise ImageError("image_url must name a URL")
    return fetch_image_url(url, remote=remote)


def image_from_anthropic_block(block: Mapping[str, Any], *, remote: str) -> ImageInput:
    """An Anthropic ``image`` block: base64 source or URL source."""
    source = block.get("source")
    if not isinstance(source, Mapping):
        raise ImageError("image blocks need a source")
    kind = source.get("type")
    if kind == "base64":
        data = source.get("data")
        if not isinstance(data, str) or not data:
            raise ImageError("base64 image source carries no data")
        try:
            return ImageInput.of(base64.b64decode(data, validate=False))
        except (binascii.Error, ValueError) as error:
            raise ImageError(f"image source is not valid base64: {error}") from None
    if kind == "url":
        url = source.get("url")
        if not isinstance(url, str):
            raise ImageError("image URL source must name a URL")
        return fetch_image_url(url, remote=remote)
    raise ImageError(f"unsupported image source type {kind!r}")


@dataclasses.dataclass(frozen=True)
class PreparedImage:
    """Pixels as the tower wants them, plus the tokens they will occupy."""

    pixels: bytes          # width * height * 3 little-endian f32, HWC, normalized
    width: int
    height: int
    tokens: int
    grid_h: int
    grid_w: int
    hash: int              # 64-bit identity of the pixels, for prefix reuse


class ImagePreprocessor:
    """Decode, resize and normalize images for one model's tower.

    Results are cached by content digest and budget: a conversation replays
    its pictures on every turn, and the decode is the only part of the path
    that would otherwise repeat.
    """

    def __init__(self, model: Any, *, max_tokens: int = 1024, min_tokens: int = 4,
                 capacity: int = 32):
        self.model = model
        self.vision = model.vision
        self.max_tokens = int(max_tokens)
        self.min_tokens = int(min_tokens)
        self._cache: OrderedDict[tuple[str, int], PreparedImage] = OrderedDict()
        self._capacity = capacity

    @property
    def available(self) -> bool:
        return self.vision is not None

    def prepare(self, image: ImageInput) -> PreparedImage:
        if self.vision is None:
            raise ImageError(
                "this model has no vision tower attached; start the server with --mmproj"
            )
        key = (image.digest, self.max_tokens)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        try:
            from PIL import Image
        except ImportError:
            raise ImageError(
                "image input needs Pillow: pip install 'flyweight-llm[vision]'"
            ) from None
        try:
            with Image.open(io.BytesIO(image.data)) as opened:
                check_image_size(opened)
                picture = opened.convert("RGB")
        except ImageError:
            raise
        except Exception:  # noqa: BLE001 - reported to the client
            raise ImageError(
                "could not decode image: not a supported image format"
            ) from None
        resize = self.model.vision_resize(
            picture.width, picture.height,
            min_tokens=self.min_tokens, max_tokens=self.max_tokens,
        )
        resized = picture.resize(
            (resize["width"], resize["height"]), Image.Resampling.BICUBIC)
        mean = self.vision["image_mean"]
        std = self.vision["image_std"]
        pixels = _normalize(resized.tobytes(), resize["width"], resize["height"], mean, std)
        prepared = PreparedImage(
            pixels=pixels,
            width=resize["width"],
            height=resize["height"],
            tokens=resize["tokens"],
            grid_h=resize["grid_h"],
            grid_w=resize["grid_w"],
            hash=int.from_bytes(
                hashlib.blake2b(pixels, digest_size=8).digest(), "little"
            ),
        )
        self._cache[key] = prepared
        while len(self._cache) > self._capacity:
            self._cache.popitem(last=False)
        return prepared


def _normalize(rgb: bytes, width: int, height: int,
               mean: Sequence[float], std: Sequence[float]) -> bytes:
    """(x / 255 - mean) / std per channel, as little-endian f32 HWC."""
    try:
        import numpy as np
    except ImportError:
        return _normalize_pure(rgb, width, mean, std)
    raw = np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3).astype(np.float32)
    scaled = (raw / 255.0 - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return bytes(scaled.astype("<f4").tobytes())


def _normalize_pure(rgb: bytes, width: int,
                    mean: Sequence[float], std: Sequence[float]) -> bytes:
    import array
    scale = [1.0 / (255.0 * std[c]) for c in range(3)]
    offset = [-mean[c] / std[c] for c in range(3)]
    out = array.array("f", [0.0]) * len(rgb)
    for index, byte in enumerate(rgb):
        channel = index % 3
        out[index] = byte * scale[channel] + offset[channel]
    return out.tobytes()


def expand_image_pads(tokens: Sequence[int], pad_id: int,
                      counts: Sequence[int]) -> list[int]:
    """Replace each pad token, in order, with ``counts[i]`` copies of it.

    The number of pads must equal the number of images: a stray placeholder
    typed into a message would otherwise take an image's tokens.
    """
    pads = [index for index, token in enumerate(tokens) if token == pad_id]
    if len(pads) != len(counts):
        raise ImageError(
            f"prompt has {len(pads)} image placeholder(s) but {len(counts)} image(s)"
        )
    out: list[int] = []
    cursor = 0
    for position, count in zip(pads, counts):
        out.extend(tokens[cursor:position])
        out.extend([pad_id] * int(count))
        cursor = position + 1
    out.extend(tokens[cursor:])
    return out


def image_token_offsets(tokens: Sequence[int], pad_id: int,
                        counts: Sequence[int]) -> list[int]:
    """Where each image's run of pad tokens starts in an expanded prompt."""
    offsets: list[int] = []
    index = 0
    for count in counts:
        while index < len(tokens) and tokens[index] != pad_id:
            index += 1
        if index >= len(tokens):
            raise ImageError("expanded prompt lost an image placeholder")
        run = 0
        while index + run < len(tokens) and tokens[index + run] == pad_id and run < count:
            run += 1
        if run != count:
            raise ImageError("image placeholder run does not match its token count")
        offsets.append(index)
        index += run
    return offsets


# Mistral 5 (Pixtral-style tower). mistral_common's ImageEncoder is the
# reference: scale down to fit `max_image` px, round each side up to whole
# merged tokens of 28 px, resize with OpenCV's float bicubic and normalize
# with CLIP's mean/std. Its prompt layout is a row of [IMG] per token row,
# each row closed by [IMG_BREAK] and the last by [IMG_END].
MISTRAL5_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
MISTRAL5_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
MISTRAL5_IMAGE_TOKENS = ("[IMG]", "[IMG_BREAK]", "[IMG_END]")


def mistral5_image_grid(width: int, height: int, *, max_image: int = 1540,
                        token_px: int = 28, max_tokens: int = 0) -> tuple[int, int]:
    """(columns, rows) of merged tokens a ``width`` x ``height`` picture takes.

    mistral_common's rule, then, when that is over ``max_tokens``, the same
    rule on a picture scaled down until it fits: the tower's workspace is
    sized for that many tokens at load.
    """
    def grid(scale: float) -> tuple[int, int]:
        w, h = float(width), float(height)
        if scale > 1:
            w, h = round(w / scale), round(h / scale)
        return (max(1, (int(w) - 1) // token_px + 1),
                max(1, (int(h) - 1) // token_px + 1))

    scale = max(width / max_image, height / max_image)
    columns, rows = grid(scale)
    if max_tokens <= 0 or columns * rows <= max_tokens:
        return columns, rows
    scale = max(scale, 1.0)
    while columns * rows > max_tokens:
        if columns == 1 and rows == 1:
            break
        # The ratio overshoots by the rounding up of each side; step until it fits.
        scale *= max(1.01, (columns * rows / max_tokens) ** 0.5)
        columns, rows = grid(scale)
    return columns, rows


def mistral5_image_tokens(columns: int, rows: int, ids: Sequence[int]) -> list[int]:
    """The prompt tokens of one picture: ``ids`` is ([IMG], [IMG_BREAK], [IMG_END])."""
    image, line_break, end = ids
    out = ([image] * columns + [line_break]) * rows
    out[-1] = end
    return out


def _cubic_taps(source: int, target: int) -> tuple[Any, Any]:
    """OpenCV's INTER_CUBIC taps along one axis: indices [target][4], weights [target][4].

    Centers map as (d + 0.5) * scale - 0.5, A = -0.75, edges replicate, and
    nothing widens when shrinking (OpenCV does not antialias).
    """
    import numpy as np

    scale = source / target
    position = (np.arange(target, dtype=np.float64) + 0.5) * scale - 0.5
    base = np.floor(position)
    fraction = (position - base).astype(np.float32)
    a = np.float32(-0.75)
    x = fraction
    weights = np.stack([
        ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a,
        ((a + 2) * x - (a + 3)) * x * x + 1,
        ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1,
        np.zeros_like(x),
    ], axis=1).astype(np.float32)
    weights[:, 3] = 1 - weights[:, 0] - weights[:, 1] - weights[:, 2]
    index = base.astype(np.int64)[:, None] + np.arange(-1, 3)[None, :]
    return np.clip(index, 0, source - 1), weights


def resize_bicubic_like_opencv(rgb: Any, width: int, height: int) -> Any:
    """``cv2.resize(float32 HWC, (width, height), INTER_CUBIC)`` in numpy."""
    import numpy as np

    image = np.asarray(rgb, dtype=np.float32)
    if image.shape[1] == width and image.shape[0] == height:
        return image.copy()
    columns, column_weights = _cubic_taps(image.shape[1], width)
    rows, row_weights = _cubic_taps(image.shape[0], height)
    # Horizontal first, as OpenCV does, then vertical; both in float32.
    across = np.zeros((image.shape[0], width, image.shape[2]), dtype=np.float32)
    for k in range(4):
        across += image[:, columns[:, k], :] * column_weights[:, k, None]
    out = np.zeros((height, width, image.shape[2]), dtype=np.float32)
    for k in range(4):
        out += across[rows[:, k], :, :] * row_weights[:, k, None, None]
    return out


class Mistral5ImagePreprocessor:
    """Decode, resize and normalize images for Mistral 5's tower, cached by
    content digest as ImagePreprocessor is. ``tokens`` of a result counts
    the tower's rows (the [IMG] positions), ``grid_w`` x ``grid_h``."""

    def __init__(self, *, max_tokens: int, max_image: int = 1540, token_px: int = 28,
                 capacity: int = 32):
        self.max_tokens = int(max_tokens)
        self.max_image = int(max_image)
        self.token_px = int(token_px)
        self._cache: OrderedDict[str, PreparedImage] = OrderedDict()
        self._capacity = capacity

    available = True

    def prepare(self, image: ImageInput) -> PreparedImage:
        cached = self._cache.get(image.digest)
        if cached is not None:
            self._cache.move_to_end(image.digest)
            return cached
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            raise ImageError(
                "image input needs Pillow and numpy: pip install 'flyweight-llm[vision]'"
            ) from None
        try:
            with Image.open(io.BytesIO(image.data)) as opened:
                check_image_size(opened)
                opened.load()
                if opened.mode == "RGB":
                    picture = opened.copy()
                else:
                    # As mistral_common does: transparency over white.
                    rgba = opened.convert("RGBA")
                    picture = Image.new("RGBA", rgba.size, "WHITE")
                    picture.paste(rgba, (0, 0), rgba)
                    picture = picture.convert("RGB")
        except ImageError:
            raise
        except Exception:  # noqa: BLE001 - reported to the client
            raise ImageError(
                "could not decode image: not a supported image format"
            ) from None
        columns, rows = mistral5_image_grid(
            picture.width, picture.height, max_image=self.max_image,
            token_px=self.token_px, max_tokens=self.max_tokens)
        width, height = columns * self.token_px, rows * self.token_px
        resized = resize_bicubic_like_opencv(
            np.asarray(picture, dtype=np.float32), width, height)
        mean = np.asarray(MISTRAL5_IMAGE_MEAN, dtype=np.float32)
        std = np.asarray(MISTRAL5_IMAGE_STD, dtype=np.float32)
        pixels = ((resized / np.float32(255.0) - mean) / std).astype("<f4").tobytes()
        prepared = PreparedImage(
            pixels=pixels, width=width, height=height, tokens=columns * rows,
            grid_h=rows, grid_w=columns,
            hash=int.from_bytes(hashlib.blake2b(pixels, digest_size=8).digest(), "little"),
        )
        self._cache[image.digest] = prepared
        while len(self._cache) > self._capacity:
            self._cache.popitem(last=False)
        return prepared
