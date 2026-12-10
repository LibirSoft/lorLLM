"""Unit tests for Phase 3 natural-language episode builders, QA metrics, and KD gating."""

from __future__ import annotations

import random
import unittest

from dcm.data.multi_chunk import CITY_POOLS, PROJECT_POOLS, apply_raw_query_header, generate_multi_chunk_episode
from dcm.data.natural_episodes import (
    SPLIT_TECH_POOLS,
    answer_contains_gold,
    compute_dialogue_fact_score,
    compute_em,
    compute_token_f1,
    generate_natural_dialogue_episode,
    generate_natural_dialogue_episodes,
    max_metric_over_golds,
    normalize_squad_answer,
    window_paragraph_around_span,
)
from dcm.data.synthetic import SPLIT_POOLS, format_chat_prompt

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class _FallbackTokenizer:
    chat_template = None


class _MockTemplateTokenizer:
    chat_template = "mock"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        return "|".join(f"{m['role']}:{m['content']}" for m in messages)


class TestNaturalEpisodesAndMetrics(unittest.TestCase):
    def test_format_chat_prompt_with_and_without_system_prompt(self) -> None:
        fb = _FallbackTokenizer()
        self.assertEqual(format_chat_prompt(fb, "Where is Deniz?"), "User: Where is Deniz?\nAssistant:")
        self.assertEqual(
            format_chat_prompt(fb, "Where is Deniz?", system_prompt="Be concise."),
            "System: Be concise.\nUser: Where is Deniz?\nAssistant:",
        )
        mt = _MockTemplateTokenizer()
        self.assertEqual(
            format_chat_prompt(mt, "Hello", system_prompt="Short only."),
            "system:Short only.|user:Hello",
        )
        self.assertEqual(format_chat_prompt(mt, "Hello"), "user:Hello")

    def test_squad_normalization_metrics_and_contains_gold(self) -> None:
        self.assertEqual(normalize_squad_answer("The Quick, Brown Fox!"), "quick brown fox")
        self.assertAlmostEqual(compute_em("A New York", "new york"), 1.0)
        self.assertAlmostEqual(compute_token_f1("Deniz lives in Izmir", "Izmir"), 0.4)
        self.assertAlmostEqual(
            max_metric_over_golds(compute_token_f1, "Izmir.", ["Izmir", "Deniz lives in Izmir."]),
            1.0,
        )
        self.assertTrue(answer_contains_gold("Deniz lives in Izmir right now.", "Izmir"))
        self.assertFalse(answer_contains_gold("Ban the old code.", "an"))
        self.assertTrue(answer_contains_gold("New code is NW-8841B.", "NW-8841B"))

    def test_window_paragraph_around_span_preserves_targets_everywhere(self) -> None:
        filler_sents = [
            f"Background sentence number {i} discusses archival engineering topics in general detail."
            for i in range(45)
        ]
        # Target at start, middle, and end of >450 word paragraph
        for pos in (0, 22, 44):
            sents = list(filler_sents)
            sents[pos] = "Keystone fact: UniqueEntityXYZ relocated to Valparaiso on October 14."
            para = " ".join(sents)
            self.assertGreater(len(para.split()), 400)
            ans = "Valparaiso"
            ans_start = para.index(ans)
            windowed = window_paragraph_around_span(
                para,
                target_char_spans=[(ans_start, ans_start + len(ans))],
                max_words=160,
                prefix="Title: ",
            )
            self.assertLessEqual(len(windowed.split()), 160)
            self.assertIn("Valparaiso", windowed)
            self.assertTrue(windowed.startswith("Title: "))

    def test_dialogue_episode_disjointness_additive_updates_and_chitchat(self) -> None:
        for split in ("train", "val", "test"):
            other_splits = [s for s in ("train", "val", "test") if s != split]
            firsts = set(SPLIT_POOLS[split]["first_names"])
            lasts = set(SPLIT_POOLS[split]["last_names"])
            cities = set(CITY_POOLS[split])
            projs = set(PROJECT_POOLS[split])
            for osplit in other_splits:
                self.assertEqual(firsts & set(SPLIT_POOLS[osplit]["first_names"]), set())
                self.assertEqual(lasts & set(SPLIT_POOLS[osplit]["last_names"]), set())
                self.assertEqual(cities & set(CITY_POOLS[osplit]), set())
                self.assertEqual(projs & set(PROJECT_POOLS[osplit]), set())
                for cat, vals in SPLIT_TECH_POOLS[split].items():
                    self.assertEqual(set(vals) & set(SPLIT_TECH_POOLS[osplit][cat]), set())

        eps = generate_natural_dialogue_episodes(split="test", num_episodes=40, num_chunks=6, seed=123)
        self.assertEqual(len(eps), 40)
        saw_first_person = False
        saw_no_proper_noun = False
        for ep in eps:
            self.assertEqual(ep.source, "dialogue")
            self.assertEqual(len(ep.chunks), 6)
            self.assertEqual(len(ep.final_qas), 4)
            self.assertGreaterEqual(len(ep.pure_distractor_chunks), 1)
            if "User: Hi! I am " in ep.chunks[0] or "my name is " in ep.chunks[0]:
                saw_first_person = True
            tasks = {qa.task_type for qa in ep.final_qas}
            self.assertEqual(
                tasks, {"dialogue_early", "dialogue_mid", "dialogue_recent", "dialogue_update"}
            )
            for qa in ep.final_qas:
                self.assertFalse(qa.use_qa_header)
                self.assertIsNotNone(qa.gold_span)
                if "What is my name?" in qa.question or "the " in qa.question.lower():
                    saw_no_proper_noun = True
                if qa.task_type == "dialogue_update":
                    self.assertIsNotNone(qa.old_answer)
                    self.assertNotEqual(qa.old_answer, qa.gold_span)
        self.assertTrue(saw_first_person)
        self.assertTrue(saw_no_proper_noun)
        # Verify N=2 support for Stage 3a curriculum
        ep_n2 = generate_natural_dialogue_episode(split="train", num_chunks=2, seed=99)
        self.assertEqual(len(ep_n2.chunks), 2)
        self.assertEqual(len(ep_n2.final_qas), 4)

    def test_dialogue_fact_score_anti_echo_and_stale_penalty(self) -> None:
        # Echoing question boilerplate with WRONG answer scores low (only F1 vs gold_span)
        self.assertLess(compute_dialogue_fact_score("Clara Novak is building Quartz in Go.", "Rust"), 0.2)
        # Concise gold hit scores 1.0
        self.assertEqual(compute_dialogue_fact_score("She currently uses Rust.", "Rust"), 1.0)
        # Stale old value without new value scores 0.0
        self.assertEqual(compute_dialogue_fact_score("They still live in Ankara.", "Izmir", old_answer="Ankara"), 0.0)
        # Both present containing new gold scores > 0 (not flagged as pure stale)
        self.assertEqual(compute_dialogue_fact_score("Moved from Ankara to Izmir.", "Izmir", old_answer="Ankara"), 1.0)

    def test_apply_raw_query_header_preserves_counts(self) -> None:
        ep = generate_multi_chunk_episode(split="train", num_chunks=4, seed=77, benchmark_version="v3")
        raw_ep = apply_raw_query_header(ep, raw_query_ratio=1.0, rng=random.Random(1))
        self.assertTrue(all(not qa.use_qa_header for qa in raw_ep.final_qas))
        self.assertTrue(all(not qa.use_qa_header for qa in raw_ep.intermediate_qas))


@unittest.skipIf(torch is None, "PyTorch is not installed locally")
class TestPhase3Losses(unittest.TestCase):
    def test_smooth_gold_prob_kd_gate_and_early_span_weights(self) -> None:
        from dcm.losses import compute_distillation_loss_from_topk

        # 1 sequence with 1 prompt token (-100) + 15 answer tokens (including EOS at last)
        seq_len = 17
        vocab = 32
        eos_id = 31
        student_logits = torch.randn(1, seq_len, vocab, requires_grad=True)
        ans_ids = list(range(1, 15)) + [eos_id]
        student_labels = torch.tensor([[-100, -100] + ans_ids], dtype=torch.long)

        target_ids = torch.tensor(ans_ids, dtype=torch.long)
        n_tok = len(ans_ids)
        # Put gold at rank-2 for all tokens with exact controlled p_gold:
        # Case A: log_p(top0)=log(0.70), log_p(gold)=log(0.20) -> p_gold >= 0.15 -> keep=1.0
        top_idx = torch.zeros((n_tok, 4), dtype=torch.long)
        top_vals = torch.full((n_tok, 4), -30.0, dtype=torch.float32)
        for i, gid in enumerate(ans_ids):
            alt0 = (gid + 1) % (vocab - 1)
            alt1 = (gid + 2) % (vocab - 1)
            alt2 = (gid + 3) % (vocab - 1)
            top_idx[i] = torch.tensor([alt0, gid, alt1, alt2])
            if i < 5:
                # p_gold = 0.25 >= 0.15 -> mask = 1.0
                top_vals[i] = torch.log(torch.tensor([0.70, 0.25, 0.03, 0.02]))
            elif i < 10:
                # p_gold = 0.075 == 0.5 * 0.15 -> mask = 0.5
                top_vals[i] = torch.log(torch.tensor([0.90, 0.075, 0.015, 0.01]))
            else:
                # gold replaced out of top-k -> p_gold = 0.0 -> mask = 0.0
                top_idx[i, 1] = alt0
                top_vals[i] = torch.log(torch.tensor([0.90, 0.05, 0.03, 0.02]))

        loss, stats = compute_distillation_loss_from_topk(
            student_logits=student_logits,
            student_labels=student_labels,
            teacher_top_vals=top_vals,
            teacher_top_idx=top_idx,
            teacher_targets=target_ids,
            confidence_gated_kd=True,
            kd_gold_prob_threshold=0.15,
            early_span_weighting=True,
            eos_token_id=eos_id,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(student_logits.grad).all().item())
        # Expected mean mask: (5*1.0 + 5*0.5 + 5*0.0) / 15 = 0.5
        self.assertAlmostEqual(stats["kd_keep_ratio"], 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
