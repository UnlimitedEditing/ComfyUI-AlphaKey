"""Title graphics on a flat backdrop -> straight-alpha RGBA frames for an NLE.

AlphaKeyTitlePlan   writes the prompt, picks the backdrop and builds the first/last frame plates.
AlphaKeyTitleFinish keys the rendered clip, scales it to the delivery size and makes a checkerboard preview.

Two keys: colour difference against a green/blue/magenta plate (solid graphics), and un-multiply from
black (light: neon, fire, sparks). Both return the graphic's own colour with the backdrop removed.
"""
import re

import numpy as np
import torch
import torch.nn.functional as F

PLATES = {1: ("green", (0.0, 1.0, 0.0)), 2: ("blue", (0.0, 0.0, 1.0)), 3: ("magenta", (1.0, 0.0, 1.0)), 4: ("black", (0.0, 0.0, 0.0))}
_words = lambda s: re.compile(r"\b(" + s + r")\b", re.I)
GLOW = _words(r"neon|glow\w*|fire|fiery|flames?|flaming|sparks?|lightning|electric\w*|holograms?|holographic|lasers?|plasma|embers?|light streaks?")
SOLID = _words(r"bars?|box|panel|banner|ribbon|badge|black|dark|shadows?|metal\w*|chrome|gold\w*|stone|wood\w*|paper|plastic")
GREENISH = _words(r"green\w*|lime|emerald|mint|olive|teal|turquoise|grass|leaf|leaves|forest|jungle")
BLUISH = _words(r"blue\w*|navy|cyan|azure|teal|turquoise|indigo|violet|purple|ocean|water|ice|icy")
LOWER = _words(r"lower[- ]?thirds?|name ?(tag|strap|bar)|chyron|strapline")


def pick_plate(text, logo=None):
    if logo is not None:  # the plate furthest from the logo's own colours
        rgb, a = logo
        px = rgb[a > 0.5]
        if len(px):
            def clash(i):
                key = torch.tensor(PLATES[i][1])
                return float(_screen_amount(px, key).clamp(0, 1).mean())
            return min((1, 2, 3), key=clash)
        return 1
    text = re.sub(r'["\u201c][^"\u201d]*["\u201d]', " ", text)  # the words on screen say nothing about its colours
    if GLOW.search(text) and not SOLID.search(text):
        return 4
    if not GREENISH.search(text):
        return 1
    return 3 if BLUISH.search(text) else 2


def _screen_amount(x, key):
    """How much of the plate colour is in x, 1 = pure plate (colour-difference key)."""
    hi = [i for i in range(3) if key[i] > 0.5 * key.max()]
    lo = [i for i in range(3) if i not in hi]
    diff = lambda c: torch.stack([c[..., i] for i in hi]).amin(0) - torch.stack([c[..., i] for i in lo]).amax(0)
    return diff(x) / diff(key).clamp_min(1e-3)


def _box(v, r):
    return F.avg_pool2d(v, r * 2 + 1, 1, r, count_include_pad=False)


def _spread(rgb, weight, radii):
    """Average colour of the weighted pixels nearby, widening until some are found. NCHW."""
    pack = torch.cat((rgb * weight, weight), 1)
    est = _box(pack, radii[0])
    for r in radii[1:]:
        est = torch.where(est[:, 3:] < 1e-3, _box(pack, r), est)
    return est[:, :3] / est[:, 3:].clamp_min(1e-6), est[:, 3:] > 1e-5


def key_plate(x, key, clean):
    """x NCHW, key (3,) -> straight rgb, alpha."""
    k = key.view(1, 3, 1, 1)
    a = 1 - ((_screen_amount(x.movedim(1, -1), key) - clean) / (0.94 - clean)).clamp(0, 1)[:, None]
    # A saturated colour mixed with the plate (red on green = yellow) looks opaque to the difference key, so edge
    # pixels are solved against the solid colour just inside the edge: C = a*F + (1-a)*B.
    amount = _screen_amount(x.movedim(1, -1), key)[:, None]
    solid = (a > 0.98).float()
    core = -F.max_pool2d(-solid, 7, 1, 3)
    fg, found = _spread(x, core, (4, 8))
    near_plate = F.max_pool2d((a < 0.05).float(), 25, 1, 12) > 0
    # second guess for wide motion blur: the least plate-like colour nearby (the red of a blurred red letter)
    _, idx = F.max_pool2d(-amount, 25, 1, 12, return_indices=True)
    fg2 = x.flatten(2).gather(2, idx.flatten(2).expand(-1, 3, -1)).view_as(x)

    def solve(f, ok, tolerance):
        d = f - k
        t = (((x - k) * d).sum(1, keepdim=True) / (d * d).sum(1, keepdim=True).clamp_min(1e-3)).clamp(0, 1)
        off = (x - (k + t * d)).norm(dim=1, keepdim=True)
        return t, ok & near_plate & (off < tolerance)

    p1, e1 = solve(fg, found & (core < 0.5), 0.35)
    p2, e2 = solve(fg2, amount - amount.flatten(2).gather(2, idx.flatten(2)).view_as(amount) > 0.05, 0.22)
    e2 = e2 & (p2 < p1) & (p2 < 0.8)  # only clear mixtures: solid brand colours must not shift
    edge = e1 | e2
    fg = torch.where(e2, fg2, fg)
    a = torch.where(edge, torch.minimum(a, torch.where(e2, p2, p1)), a)
    a = torch.where(a < 0.02, 0.0, torch.where(a > 0.98, 1.0, a))
    rgb = ((x - (1 - a) * k) / a.clamp_min(0.05)).clamp(0, 1)
    rgb = torch.where(edge, torch.lerp(fg, rgb, a * a), rgb)
    # no plate colour may survive outside solid areas that really contain it
    hi = [i for i in range(3) if key[i] > 0.5 * key.max()]
    lo = [i for i in range(3) if i not in hi]
    limit = rgb[:, lo].amax(1, keepdim=True)
    spill = (rgb[:, hi].amin(1, keepdim=True) - limit).clamp_min(0) * ((core < 0.5) | edge)
    rgb[:, hi] = rgb[:, hi] - spill
    return rgb, a


def key_black(x, clean):
    peak = x.amax(1, keepdim=True)
    lo = clean * 0.25
    a = ((peak - lo) / (1 - lo)).clamp(0, 1)
    # ProRes stores alpha losslessly, so noise in a faint halo doubles the file: calm it, leave bright detail alone
    a = torch.lerp(_box(_box(a, 2), 2), a, (_box(a, 2) / 0.3).clamp(0, 1))
    return (x / peak.clamp_min(1e-3)).clamp(0, 1), torch.where(a < 0.012, 0.0, a)


class AlphaKeyTitlePlan:
    @classmethod
    def INPUT_TYPES(cls):
        i = lambda d, lo, hi: ("INT", {"default": d, "min": lo, "max": hi})
        f = lambda d, lo, hi: ("FLOAT", {"default": d, "min": lo, "max": hi, "step": 0.01})
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "kind": i(0, 0, 4), "backdrop": i(0, 0, 4),
            "width": i(0, 0, 4096), "height": i(0, 0, 4096),
            "megapixels": f(0.9, 0.2, 2.1), "logo_size": f(0.5, 0.1, 0.95),
        }, "optional": {"logo": ("STRING", {"default": ""}), "logo_alt": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING", "IMAGE", "IMAGE", "INT", "INT", "ALPHAKEY_TITLE")
    RETURN_NAMES = ("prompt", "first_frame", "last_frame", "width", "height", "plan")
    FUNCTION = "plan"
    CATEGORY = "AlphaKey"

    def plan(self, prompt, kind, backdrop, width, height, megapixels, logo_size, logo="", logo_alt=""):
        if width <= 0 and height <= 0:
            width, height = 1920, 1080
        width = width or round(height * 16 / 9)
        height = height or round(width * 9 / 16)
        width, height = width // 2 * 2, height // 2 * 2
        s = (megapixels * 1e6 / (width * height)) ** 0.5
        gw, gh = (max(256, min(2048, round(v * s / 32) * 32)) for v in (width, height))

        name = next((n.strip() for n in (logo, logo_alt) if n and n.strip()), "")
        art = self.load_logo(name) if name else None
        if kind == 0:
            kind = 3 if art else 1 if LOWER.search(prompt) else 2
        plate = backdrop or pick_plate(prompt, art)
        colour, rgb = PLATES[plate]
        first = torch.tensor(rgb).view(1, 1, 1, 3).repeat(1, gh, gw, 1)
        last = self.place_logo(first, art, logo_size) if art else None
        text = prompt.strip() if "integrated_multimodal_description" in prompt else self.write(prompt.strip(), kind, plate, colour, art is not None)
        print(f"[AlphaKeyTitle] kind={kind} backdrop={colour} render={gw}x{gh} deliver={width}x{height} logo={bool(art)}")
        return (text, first, last, gw, gh, {"plate": plate, "width": width, "height": height})

    @staticmethod
    def write(prompt, kind, plate, colour, has_logo):
        screen = "a perfectly pure black screen" if plate == 4 else f"an empty, perfectly flat, uniform chroma {colour} screen"
        lead = {1: "Motion graphics, broadcast lower third.", 2: "Motion graphics, title sting.",
                3: "Motion graphics, logo reveal.", 4: "Motion graphics."}[kind]
        where = {1: "The whole graphic sits in the lower left of the frame, clear of the bottom edge, and the rest of the frame stays empty.",
                 2: "The title is centred, fully inside the frame with clear space all around it.",
                 3: "The logo is centred, fully inside the frame with clear space all around it.", 4: ""}[kind]
        end = "The clip ends exactly as <Picture 2>, with the finished logo unchanged. " if has_logo else ""
        edges = "" if plate == 4 else "Crisp clean edges, no shadow on the background. "
        body = prompt if prompt[-1:] in ".!?" else prompt + "."
        return (f"integrated_multimodal_description: [Shot 1] {lead} The scene opens exactly as <Picture 1>: {screen}, which stays exactly "
                f"the same flat {colour} for the whole clip. {body} {where} {end}The graphic finishes animating in the first half of the clip, then "
                f"holds perfectly still. {edges}No other objects, no other text, no floor, no scenery. The camera is completely locked and does "
                "not move.\n\noverall_soundscape: Short, clean motion graphics sound effects that match each movement, then silence. No voice.\n\n"
                "non_diegetic_music: N/A")

    @staticmethod
    def load_logo(name):
        from PIL import Image, ImageOps
        import folder_paths
        im = ImageOps.exif_transpose(Image.open(folder_paths.get_annotated_filepath(name))).convert("RGBA")
        im.thumbnail((2048, 2048), Image.LANCZOS)
        t = torch.from_numpy(np.array(im)).float() / 255
        rgb, a = t[..., :3], t[..., 3]
        if a.min() > 0.99:  # no transparency: cut away a flat border colour, but only where it touches the border
            from scipy import ndimage as ndi
            bg = torch.cat((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])).median(0).values
            dist = (rgb - bg).norm(dim=-1)
            lab, _ = ndi.label((dist < 0.12).numpy())
            rim = np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1])))
            out = torch.from_numpy(np.isin(lab, rim[rim > 0]))
            if out.float().mean() > 0.05:
                soft = F.max_pool2d(out[None, None].float(), 3, 1, 1)[0, 0] > 0
                a = torch.where(out, 0.0, torch.where(soft, (dist / 0.5).clamp(0, 1), 1.0))
                rgb = torch.where((soft & ~out)[..., None], ((rgb - (1 - a[..., None]) * bg) / a[..., None].clamp_min(0.1)).clamp(0, 1), rgb)
        ys, xs = torch.nonzero(a > 0.03, as_tuple=True)
        if not len(ys):
            raise RuntimeError("AlphaKeyTitlePlan: the logo image is empty (fully transparent)")
        box = slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1)
        return rgb[box], a[box]

    @staticmethod
    def place_logo(plate, art, size):
        rgb, a = art
        H, W = plate.shape[1:3]
        h, w = a.shape
        s = min(W * size / w, H * min(0.85, size * 1.3) / h)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        pm = torch.cat((rgb * a[..., None], a[..., None]), -1).permute(2, 0, 1)[None]
        pm = F.interpolate(pm, (nh, nw), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)[0].permute(1, 2, 0)
        out = plate.clone()
        y, x = (H - nh) // 2, (W - nw) // 2
        out[0, y:y + nh, x:x + nw] = out[0, y:y + nh, x:x + nw] * (1 - pm[..., 3:]) + pm[..., :3]
        return out.clamp(0, 1)


class AlphaKeyTitleFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "plan": ("ALPHAKEY_TITLE",),
            "clean": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 0.6, "step": 0.01}),
            "outro": ("INT", {"default": 0, "min": 0, "max": 1}),
        }, "optional": {"audio": ("AUDIO",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO")
    RETURN_NAMES = ("rgba", "preview", "audio")
    FUNCTION = "finish"
    CATEGORY = "AlphaKey"

    @torch.inference_mode()
    def finish(self, images, plan, clean, outro, audio=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        W, H, plate = plan["width"], plan["height"], plan["plate"]
        n, h, w = images.shape[:3]
        edge = images[:, ::8, ::8, :3]
        rim = torch.cat((edge[:, 0], edge[:, -1], edge[:, :, 0], edge[:, :, -1]), 1)
        s = max(W / w, H / h)  # cover: a sliver of the sides is cropped so nothing is cut short of the frame edge
        sw, sh = max(W, round(w * s)), max(H, round(h * s))
        x0, y0 = (sw - W) // 2, (sh - H) // 2
        pw = 960 if W >= H else 540
        ph = round(pw * H / W / 2) * 2
        yy, xx = torch.meshgrid(torch.arange(ph, device=device) // 24, torch.arange(pw, device=device) // 24, indexing="ij")
        checker = torch.where((yy + xx) % 2 == 0, 0.42, 0.30)[None, None]
        total = n * 2 if outro else n
        rgba = torch.empty((total, H, W, 4))
        preview = torch.empty((total, ph, pw, 3))
        smooth_key = rim.reshape(-1, 3).median(0).values.to(device)
        for i in range(n):
            x = images[i:i + 1, ..., :3].to(device).float().movedim(-1, 1)
            if plate == 4:
                rgb, a = key_black(x, clean)
            else:
                key = rim[i].median(0).values.to(device)  # a graphic touching the rim must not become the key
                rgb, a = key_plate(x, key if (key - smooth_key).norm() < 0.15 else smooth_key, clean)
            # Colour under faint alpha is noise the eye never sees but ProRes pays for: ease it into a smooth fill that
            # also carries colour past the edge, so nothing black bleeds in.
            near, found = _spread(rgb, a, (6, 24))
            mean = (rgb * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True).clamp_min(1e-3)
            fill = _box(_box(torch.where(found, near, mean.expand_as(rgb)), 12), 12)
            rgb = torch.lerp(fill, rgb, (a / (0.35 if plate == 4 else 0.1)).clamp(0, 1))
            pm = torch.cat((rgb * a, a), 1)
            pm = F.interpolate(pm, (sh, sw), mode="bicubic", antialias=True, align_corners=False)[..., y0:y0 + H, x0:x0 + W].clamp(0, 1)
            a2 = pm[:, 3:]
            wide = F.interpolate(rgb, (sh, sw), mode="bilinear", align_corners=False)[..., y0:y0 + H, x0:x0 + W]
            rgb2 = torch.where(a2 > 0.02, (pm[:, :3] / a2.clamp_min(1e-3)), wide).clamp(0, 1)
            rgba[i] = torch.cat((rgb2, a2), 1)[0].movedim(0, -1).cpu()
            small = F.interpolate(pm, (ph, pw), mode="bilinear", antialias=True, align_corners=False)
            preview[i] = (small[:, :3] + checker * (1 - small[:, 3:])).clamp(0, 1)[0].movedim(0, -1).cpu()
        if outro:
            rgba[n:] = rgba[:n].flip(0)
            preview[n:] = preview[:n].flip(0)
            if audio is not None:
                wav = audio["waveform"]
                audio = {**audio, "waveform": torch.cat((wav, wav.flip(-1)), -1)}
        cover = float((rgba[n - 1, ..., 3] > 0.5).float().mean())
        print(f"[AlphaKeyTitle] {total} frames {W}x{H}, last frame {cover * 100:.1f}% opaque")
        return (rgba, preview, audio)


NODE_CLASS_MAPPINGS = {"AlphaKeyTitlePlan": AlphaKeyTitlePlan, "AlphaKeyTitleFinish": AlphaKeyTitleFinish}
NODE_DISPLAY_NAME_MAPPINGS = {"AlphaKeyTitlePlan": "Alpha Key Title Plan (prompt + plates)", "AlphaKeyTitleFinish": "Alpha Key Title Finish (RGBA + preview)"}
