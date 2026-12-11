"""Local, resumable Qwen generation for the D100 comparisons."""

import hashlib
import json
import time
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


class Generator:
    def __init__(self, model_path, cache, batch_size):
        self.model_path = model_path
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.model = None
        self.tokenizer = None
        self.backend_load_seconds = 0
        self.batch_times = {}
        self.cached = {}

    def generate_all(self, prompts, task, limit, batch_size=None):
        # The course wrappers and Session 2 use different tokenizer settings.
        course = task != 'session2_ranker'
        paths = [self.cache / (digest([task, limit, p]) + '.json')
                 for p in prompts]
        pending = {}
        for path, prompt in zip(paths, prompts, strict=True):
            if not path.exists():
                pending[path] = prompt
        started = time.perf_counter()
        self.cached[task] = self.cached.get(task, 0) + len(prompts) - len(pending)
        size = batch_size or self.batch_size
        work = list(pending.items())
        if work and self.model is None:
            from mlx_lm import load
            from mlx.utils import tree_flatten

            load_started = time.perf_counter()
            self.model, self.tokenizer = load(self.model_path, tokenizer_config={'trust_remote_code': False})
            if {str(tensor.dtype) for _, tensor in tree_flatten(self.model.parameters())} != {'mlx.core.bfloat16'}:
                raise ValueError('Expected the original unquantized bfloat16 checkpoint')
            config = json.loads((self.model_path / 'generation_config.json').read_text())
            self.tokenizer.eos_token_ids = config['eos_token_id']
            self.backend_load_seconds = time.perf_counter() - load_started
        for offset in range(0, len(work), size):
            batch = work[offset:offset + size]
            rows, elapsed = self._generate([prompt for _, prompt in batch], limit, course)
            batch_id = digest([path.stem for path, _ in batch])
            for (path, _), row in zip(batch, rows, strict=True):
                write_json(path, dict(row, batch_id=batch_id, batch_seconds=elapsed))
            processed = offset + len(batch)
            if offset == 0 or processed == len(work) or offset // size % 4 == 3:
                print(f'{task}: {processed}/{len(work)} new outputs, '
                      f'{time.perf_counter() - started:.1f} s', flush=True)
        results = [json.loads(path.read_text()) for path in paths]
        batches = self.batch_times.setdefault(task, {})
        batches.update((record['batch_id'], record['batch_seconds']) for record in results)
        return results

    @property
    def generation_seconds(self):
        return {task: sum(batches.values()) for task, batches in self.batch_times.items()}

    def _generate(self, prompts, limit, course):
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler

        tok = self.tokenizer
        rendered = [
            tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
            for prompt in prompts
        ]
        sequences = [tok.encode(text, add_special_tokens=course) for text in rendered]
        lengths = [len(sequence) for sequence in sequences]
        results = [{'error': 'prompt exceeds the 8192-token budget', 'text': '',
                    'input_tokens': length} for length in lengths]
        valid = [i for i, length in enumerate(lengths) if length + limit <= 8192]
        if not valid:
            return results, 0
        started = time.perf_counter()
        response = batch_generate(
            self.model, tok, [sequences[i] for i in valid], max_tokens=limit,
            sampler=make_sampler(temp=0.0), prefill_batch_size=min(8, len(valid)),
            completion_batch_size=len(valid), return_token_ids=True)
        elapsed = time.perf_counter() - started
        for index, tokens in zip(valid, response.token_ids, strict=True):
            results[index] = {'error': None, 'input_tokens': lengths[index],
                              'text': tok.decode(tokens, skip_special_tokens=True)}
        return results, elapsed
