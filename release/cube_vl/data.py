"""Cube-VL inputs: a CT / MRI volume -> (volume, g2w, layout), and the Qwen3.5 chat with its image block."""
from __future__ import annotations

from typing import Any

import torch

from .model import MERGE, plan_layout

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"


def plan_layout_kw(grid_merge: int = MERGE, thumbnail: bool = True, keep_all_cells: bool = False,
                   tile_rule: str = "round", raster: str = "sra") -> dict:
    """plan_layout kwargs (merge / thumbnail / keep_all_cells; tile_rule / raster only when not round / sra)."""
    kw = dict(merge=int(grid_merge), thumbnail=bool(thumbnail), keep_all_cells=bool(keep_all_cells))
    if (tile_rule, raster) != ("round", "sra"):
        kw.update(tile_rule=str(tile_rule), raster=str(raster))
    return kw


LAYOUT_ARGS = (("grid_merge", MERGE), ("no_thumbnail", False), ("keep_all_cells", False), ("max_tiles", 4),
               ("tile_rule", "round"), ("raster", "sra"))


def vision_kw(a) -> dict:
    """build_qwen35_3d keyword arguments from a release's args (cube_vl_args.json; {} at the defaults)."""
    a, d = (a if isinstance(a, dict) else vars(a)), dict(LAYOUT_ARGS)
    merge, thumb = int(a.get("grid_merge", d["grid_merge"])), not bool(a.get("no_thumbnail", d["no_thumbnail"]))
    kw = {} if (merge, thumb) == (MERGE, True) else dict(grid_merge=merge, thumbnail=thumb)
    if thumb and bool(a.get("thumb_from_tile", False)):
        kw["thumb_from_tile"] = True
    return kw


def layout_options(a) -> dict:
    """Layout kwargs (grid_merge / thumbnail / keep_all_cells / tile_rule / raster) from a release's args."""
    a, d = (a if isinstance(a, dict) else vars(a)), dict(LAYOUT_ARGS)
    return dict(grid_merge=int(a.get("grid_merge", d["grid_merge"])),
                thumbnail=not bool(a.get("no_thumbnail", d["no_thumbnail"])),
                keep_all_cells=bool(a.get("keep_all_cells", d["keep_all_cells"])),
                tile_rule=str(a.get("tile_rule") or d["tile_rule"]), raster=str(a.get("raster") or d["raster"]))


def layout_of(cargs: dict) -> tuple[int, dict]:
    """(max_tiles, plan_layout kwargs) from a release's args (cube_vl_args.json)."""
    return int(cargs.get("max_tiles", 4)), plan_layout_kw(**layout_options(cargs))


def load_volume(path: str, max_tiles: int, layout_kw: dict):
    """A NIfTI as the model sees it -> (volume [1, D, H, W] bf16, g2w [4, 4], VolumeLayout)."""
    from cube.preprocess import cube_vl_input
    vol, g2w = cube_vl_input(path)
    vol = vol.float().squeeze()
    if vol.ndim != 3:
        raise ValueError(f"expected a 3D volume from {path}, got {tuple(vol.shape)}")
    layout = plan_layout(vol, g2w, max_tiles=max_tiles, **layout_kw)
    return vol.to(torch.bfloat16).unsqueeze(0), g2w, layout


STUDY_INSTRUCTION = ("Write the radiology report for this brain MRI study, then list the abnormalities you found between "
                     "<answer> and </answer>.")
SEQ_LABEL = {"t1w": "T1-weighted", "t2w": "T2-weighted", "flair": "FLAIR", "swi": "SWI"}
PLANE_LABEL = {"axi": "axial", "sag": "sagittal", "cor": "coronal", "obl": "oblique"}


def study_prompt(vols: list[dict], patient: str, clinical: str, with_meta: bool) -> str:
    """User text of an MR study prompt for the series shown."""
    lines = [STUDY_INSTRUCTION]
    if with_meta:
        if patient:
            lines.append(f"Patient: {patient}")
        for v in vols:
            if v.get("acq"):
                lines.append(f"Acquisition ({SEQ_LABEL[v['seq']]}): {v['acq']}")
        if clinical:
            lines.append(f"Clinical information: {clinical}")
    return "\n".join(lines)


def study_image_label(v: dict) -> str:
    plane = PLANE_LABEL.get(v.get("plane", ""), "")
    return f"{SEQ_LABEL[v['seq']]} ({plane})" if plane else SEQ_LABEL[v["seq"]]


class ChatCollator:
    """Batch -> model inputs: chat text with layout.num_tokens image placeholders, labels on the assistant turn only."""

    IMAGE_TOKEN, ANSWER_START = "<|image_pad|>", "<|im_start|>assistant\n"
    CHAT_KW: dict = {}
    STRIP_ANSWER = False

    def __init__(self, processor, *, max_length: int = 6144, train: bool = True):
        self.proc = processor
        self.tok = processor.tokenizer
        self.max_length = int(max_length)
        self.train = bool(train)
        self.image_id = self.tok.convert_tokens_to_ids(self.IMAGE_TOKEN)
        self.astart = self.tok.encode(self.ANSWER_START, add_special_tokens=False)

    def render(self, conversations, n_image: int, with_answer: bool = True) -> str:
        return self.render_chat(conversations, [n_image], with_answer=with_answer)

    def render_multi(self, conversations, labels: list[str], counts: list[int], with_answer: bool = True) -> str:
        """Several images in one user turn, each after its sequence label ("T1-weighted (axial): <image>")."""
        return self.render_chat(conversations, counts, labels, with_answer)

    def render_chat(self, conversations, counts: list[int], labels: list[str] | None = None,
                    with_answer: bool = True) -> str:
        """One sample's chat text: its images, the user text, then the answer or the generation prompt."""
        user = conversations[0]["content"].replace(IMAGE_PLACEHOLDER, "").strip()
        images = ([{"type": "image"}] if labels is None
                  else [x for lab in labels for x in ({"type": "text", "text": f"{lab}:"}, {"type": "image"})])
        msgs = [{"role": "user", "content": images + [{"type": "text", "text": user}]}]
        if with_answer:
            ans = conversations[1]["content"] if len(conversations) > 1 else ""
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans.strip() if self.STRIP_ANSWER else ans}]})
            text = self.proc.apply_chat_template(msgs, tokenize=False, **self.CHAT_KW)
        else:
            text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.CHAT_KW)
        return self.expand(text, counts, labels is not None)

    def expand(self, text: str, counts: list[int], labelled: bool) -> str:
        """Qwen: the template's one <|image_pad|> per image -> counts[i] of them."""
        parts = text.split(self.IMAGE_TOKEN)
        if len(parts) != len(counts) + 1:
            raise ValueError(f"expected {len(counts)} image placeholders in the rendered chat, got {len(parts) - 1}"
                             if labelled else "expected one image placeholder in the rendered chat")
        return parts[0] + "".join(self.IMAGE_TOKEN * c + p for c, p in zip(counts, parts[1:]))

    def __call__(self, batch: list[dict]) -> dict[str, Any]:
        rows = []
        multi = any(isinstance(b["layout"], (list, tuple)) for b in batch)
        for b in batch:
            lay = b["layout"]
            if isinstance(lay, (list, tuple)):
                counts = [x.num_tokens for x in lay]
                text = self.render_multi(b["conversations"], b["image_labels"], counts, with_answer=self.train)
            else:
                counts = [lay.num_tokens]
                text = self.render(b["conversations"], lay.num_tokens, with_answer=self.train)
            ids = self.tok(text, add_special_tokens=False).input_ids
            n_img = sum(1 for t in ids if t == self.image_id)
            if n_img != sum(counts):
                raise ValueError(f"{n_img} image tokens written, layout(s) have {sum(counts)}")
            lab = [IGNORE_INDEX] * len(ids)
            if self.train:
                for i in range(len(ids) - len(self.astart), -1, -1):
                    if ids[i:i + len(self.astart)] == self.astart:
                        start = i + len(self.astart)
                        lab[start:] = ids[start:]
                        break
                if len(ids) > self.max_length:
                    last_img = max(i for i, t in enumerate(ids) if t == self.image_id)
                    if last_img >= self.max_length:
                        raise ValueError(f"image block ends at {last_img}, beyond max_length {self.max_length}")
                    ids, lab = ids[:self.max_length], lab[:self.max_length]
            rows.append((ids, lab))
        width = max(len(i) for i, _ in rows)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        B = len(batch)
        ids = torch.full((B, width), pad, dtype=torch.long)
        lbl = torch.full((B, width), IGNORE_INDEX, dtype=torch.long)
        att = torch.zeros((B, width), dtype=torch.long)
        left = not self.train
        for i, (a, l_) in enumerate(rows):
            sl = slice(width - len(a), width) if left else slice(0, len(a))
            ids[i, sl] = torch.tensor(a)
            lbl[i, sl] = torch.tensor(l_)
            att[i, sl] = 1
        n_images = sum(len(b["layout"]) if isinstance(b["layout"], (list, tuple)) else 1 for b in batch)
        return {"input_ids": ids, "attention_mask": att, "labels": lbl,
                "mm_token_type_ids": (ids == self.image_id).int(),
                "image_grid_thw": torch.ones(n_images, 3, dtype=torch.long),
                "pixel_values": torch.zeros(n_images, 1),
                **(self._flat_vision(batch) if multi else
                   {"volumes": torch.stack([b["volume"] for b in batch]),
                    "g2w": [b["g2w"] for b in batch], "layouts": [b["layout"] for b in batch]})}

    @staticmethod
    def _flat_vision(batch: list[dict]) -> dict[str, Any]:
        """Volumes / g2w / layouts of every image in (sample, image) order, the order of the image blocks."""
        vols, g2w, lays = [], [], []
        for b in batch:
            if isinstance(b["layout"], (list, tuple)):
                vols.append(b["volume"])
                g2w += list(b["g2w"])
                lays += list(b["layout"])
            else:
                vols.append(b["volume"].unsqueeze(0))
                g2w.append(b["g2w"])
                lays.append(b["layout"])
        return {"volumes": torch.cat(vols), "g2w": g2w, "layouts": lays}


class Qwen35Collator(ChatCollator):
    """ChatCollator for Qwen3.5-4B: a non-thinking chat, labels after the empty think block."""

    ANSWER_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    CHAT_KW = {"enable_thinking": False}
    STRIP_ANSWER = True


__all__ = ["IGNORE_INDEX", "IMAGE_PLACEHOLDER", "plan_layout_kw", "vision_kw", "layout_options", "layout_of",
           "load_volume", "study_prompt", "study_image_label", "ChatCollator", "Qwen35Collator"]
