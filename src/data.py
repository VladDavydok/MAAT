"""Streaming text dataset loading and batch collation for MATT and NTP."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Iterable, Iterator, Optional

import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizerBase

from .segmentation import AlignedExample, align_text

logger = logging.getLogger(__name__)


class BackgroundPrefetcher:
    """Prefetch collated batches on a background thread so GPU never stalls on CPU/HTTP I/O."""

    def __init__(self, iterable: Iterable[Any], max_prefetch: int = 16) -> None:
        self._iterable = iterable
        self._max_prefetch = max_prefetch

    def __iter__(self) -> Iterator[Any]:
        q: queue.Queue[Any] = queue.Queue(maxsize=self._max_prefetch)
        sentinel = object()
        err_holder: list[BaseException] = []
        stop_event = threading.Event()

        def _producer() -> None:
            try:
                for item in self._iterable:
                    if stop_event.is_set():
                        break
                    while not stop_event.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                while True:
                    try:
                        q.put(sentinel, timeout=0.5)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            break

        t = threading.Thread(target=_producer, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                yield item
            if err_holder:
                raise err_holder[0]
        finally:
            stop_event.set()


def stream_text_corpus(
    dataset_id: str,
    split: str = "train",
    subset: Optional[str] = None,
    text_column: str = "text",
    skip_docs: int = 0,
    hf_token: Optional[str] = None,
) -> Iterator[str]:
    """Stream raw text documents from a Hugging Face dataset without downloading all shards."""
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token

    if subset:
        ds = load_dataset(dataset_id, subset, **kwargs)
    else:
        ds = load_dataset(dataset_id, **kwargs)

    if skip_docs > 0:
        ds = ds.skip(skip_docs)

    for row in ds:
        text = row.get(text_column)
        if isinstance(text, str) and len(text.strip()) >= 40:
            yield text


class MATTStreamingDataset(IterableDataset):
    """Yields segment-aligned teacher/student examples on the fly."""

    def __init__(
        self,
        dataset_id: str,
        tok_teacher: PreTrainedTokenizerBase,
        tok_student: PreTrainedTokenizerBase,
        split: str = "train",
        subset: Optional[str] = None,
        text_column: str = "text",
        max_seq_len: int = 256,
        min_segments: int = 8,
        skip_docs: int = 0,
        hf_token: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.dataset_id = dataset_id
        self.tok_teacher = tok_teacher
        self.tok_student = tok_student
        self.split = split
        self.subset = subset
        self.text_column = text_column
        self.max_seq_len = max_seq_len
        self.min_segments = min_segments
        self.skip_docs = skip_docs
        self.hf_token = hf_token

    def __iter__(self) -> Iterator[AlignedExample]:
        texts = stream_text_corpus(
            dataset_id=self.dataset_id,
            split=self.split,
            subset=self.subset,
            text_column=self.text_column,
            skip_docs=self.skip_docs,
            hf_token=self.hf_token,
        )
        for text in texts:
            aligned = align_text(
                text=text,
                tok_teacher=self.tok_teacher,
                tok_student=self.tok_student,
                max_seq_len=self.max_seq_len,
                add_bos=True,
                min_segments=self.min_segments,
            )
            if aligned is not None:
                yield aligned


def make_matt_collate_fn(pad_id_teacher: int, pad_id_student: int):
    """Build a collate function that right-pads teacher and student sequences separately."""

    def collate(examples: list[AlignedExample]) -> dict[str, Any]:
        batch_size = len(examples)
        max_t = max(len(ex.teacher_input_ids) for ex in examples)
        max_s = max(len(ex.student_input_ids) for ex in examples)

        teacher_ids = torch.full((batch_size, max_t), pad_id_teacher, dtype=torch.long)
        teacher_mask = torch.zeros((batch_size, max_t), dtype=torch.long)

        student_ids = torch.full((batch_size, max_s), pad_id_student, dtype=torch.long)
        student_mask = torch.zeros((batch_size, max_s), dtype=torch.long)

        teacher_seg_ids: list[torch.Tensor] = []
        student_seg_ids: list[torch.Tensor] = []
        teacher_last_tokens: list[torch.Tensor] = []
        student_last_tokens: list[torch.Tensor] = []
        num_segments: list[int] = []
        student_token_count = 0

        for i, ex in enumerate(examples):
            lt = len(ex.teacher_input_ids)
            ls = len(ex.student_input_ids)
            teacher_ids[i, :lt] = torch.tensor(ex.teacher_input_ids, dtype=torch.long)
            teacher_mask[i, :lt] = 1
            student_ids[i, :ls] = torch.tensor(ex.student_input_ids, dtype=torch.long)
            student_mask[i, :ls] = 1

            teacher_seg_ids.append(torch.tensor(ex.teacher_seg_ids, dtype=torch.long))
            student_seg_ids.append(torch.tensor(ex.student_seg_ids, dtype=torch.long))
            teacher_last_tokens.append(torch.tensor(ex.teacher_last_tokens, dtype=torch.long))
            student_last_tokens.append(torch.tensor(ex.student_last_tokens, dtype=torch.long))
            num_segments.append(ex.num_segments)
            student_token_count += ls

        return {
            "teacher_input_ids": teacher_ids,
            "teacher_attention_mask": teacher_mask,
            "student_input_ids": student_ids,
            "student_attention_mask": student_mask,
            "teacher_seg_ids": teacher_seg_ids,
            "student_seg_ids": student_seg_ids,
            "teacher_last_tokens": teacher_last_tokens,
            "student_last_tokens": student_last_tokens,
            "num_segments": num_segments,
            "student_token_count": student_token_count,
        }

    return collate


class NTPStreamingDataset(IterableDataset):
    """Packed fixed-length token chunks for the Frozen-Body NTP baseline."""

    def __init__(
        self,
        dataset_id: str,
        tokenizer: PreTrainedTokenizerBase,
        split: str = "train",
        subset: Optional[str] = None,
        text_column: str = "text",
        max_seq_len: int = 256,
        skip_docs: int = 0,
        hf_token: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.dataset_id = dataset_id
        self.tokenizer = tokenizer
        self.split = split
        self.subset = subset
        self.text_column = text_column
        self.max_seq_len = max_seq_len
        self.skip_docs = skip_docs
        self.hf_token = hf_token

    def __iter__(self) -> Iterator[torch.Tensor]:
        texts = stream_text_corpus(
            dataset_id=self.dataset_id,
            split=self.split,
            subset=self.subset,
            text_column=self.text_column,
            skip_docs=self.skip_docs,
            hf_token=self.hf_token,
        )
        bos = [self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else []
        eos = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []
        buf: list[int] = []

        for text in texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 16:
                continue
            buf.extend(bos + ids + eos)
            while len(buf) >= self.max_seq_len:
                chunk = buf[: self.max_seq_len]
                buf = buf[self.max_seq_len :]
                yield torch.tensor(chunk, dtype=torch.long)
